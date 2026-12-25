package loop

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync/atomic"
	"time"

	"github.com/Samuelk0nrad/gai/ai"
	"github.com/Samuelk0nrad/gai/modelinput"
)

// prepareContinuation restores consumed limits and the original logical deadline.
func (r *runExecution) prepareContinuation() error {
	// A reused Loop must not continue a previous run's durable state.
	r.owner.durable = nil
	control := r.owner.Continuation
	if control == nil {
		return nil
	}
	if control.Commit == nil || control.RunID == "" || control.ExecutionID == "" || control.StageID == "" {
		return ErrContinuation
	}
	d := &durableLoop{control: control, events: r.events, started: time.Now()}
	r.owner.durable = d
	if control.Initial != nil {
		d.state = control.Initial.Clone()
		if err := d.state.Validate(); err != nil {
			return err
		}
		d.validated = len(d.state.Generations)
		d.promptValidated = true
		d.baseElapsed = d.state.Elapsed
		if err := d.state.ResolveRecovery(nil); err != nil {
			return err
		}
		if err := d.state.LimitError(r.owner); err != nil {
			return err
		}
		builder, err := modelinput.Restore(*d.state.Prompt)
		if err != nil {
			return err
		}
		r.owner.PromptBuilder = builder
		r.owner.Iterations = d.state.Iterations()
		// The run's output spans the iterations accepted before it resumed.
		r.state.recordOutput(r.owner.Iterations...)
		r.state.retryCount = d.state.RetryCount
		if d.state.Phase == PhaseGenerating {
			for _, usage := range d.state.Usage {
				if !usage.Reported {
					d.state.UsageIncomplete = true
				}
			}
			// A worker was lost during this attempt. Its outcome and cost are
			// unknown, so it consumes retry budget; LimitError checked that some
			// remains. Canceled and failed attempts are saved as settled instead.
			r.state.retryCount++
			d.state.RetryCount = r.state.retryCount
			d.state.Phase = PhaseReady
		}
		r.providerRetries = r.state.retryCount
	} else {
		d.state = Continuation{Version: ContinuationVersion, Phase: PhaseReady, NextIteration: 1, NextAttempt: 1, InputPending: true, RequiredToolSatisfied: r.owner.ToolChoice.Mode != ai.ToolChoiceRequired}
	}
	// TotalTimeout limits active execution time. Each handle gets the budget
	// that earlier executions left, so time spent paused does not count.
	if policy := r.owner.RetryPolicy; policy != nil && policy.TotalTimeout > 0 {
		if remaining := policy.TotalTimeout - d.state.Elapsed; remaining > 0 {
			var cancel context.CancelFunc
			r.ctx, cancel = context.WithTimeout(r.ctx, remaining)
			r.continuationCancel = cancel
		}
	}
	return nil
}

// materializeContinuation freezes selected input before any model or tool work.
func (r *runExecution) materializeContinuation() error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	if d.state.Prompt == nil {
		snapshotter, ok := r.owner.PromptBuilder.(interface {
			Snapshot(context.Context) (modelinput.Snapshot, error)
		})
		if !ok {
			return fmt.Errorf("%w: prompt builder does not support snapshots", ErrContinuation)
		}
		snapshot, err := snapshotter.Snapshot(r.ctx)
		if err != nil {
			return err
		}
		d.state.Prompt = &snapshot
		// Execute from the same materialized values that are committed.
		builder, err := modelinput.Restore(snapshot)
		if err != nil {
			return err
		}
		r.owner.PromptBuilder = builder
	}
	r.requiredToolCallSatisfied = d.state.RequiredToolSatisfied
	if !d.state.InputPending {
		r.userMessage = nil
	}
	return d.commit(r.ctx)
}

// continuationBoundary acknowledges pause or appends steering after pending results.
func (r *runExecution) continuationBoundary() bool {
	d := r.owner.durable
	if d == nil {
		return false
	}
	if d.pausing() {
		r.pauseContinuation()
		return true
	}
	take := SteeringOpen
	if r.lastModelRequest() {
		take = SteeringLast
	}
	d.takeSteering(take)
	// Steering taken with the commit below waits for the next boundary, so
	// one boundary applies one generation.
	if d.state.Pending == nil && len(d.state.Steering) > 0 {
		// Steering before the first accepted generation follows the original
		// input. That input is already in the frozen request prefix, so it is
		// recorded as an input message and not sent to the model again.
		var messages []ai.Message
		inputMessages := 0
		if d.state.InputPending && r.userMessage != nil {
			messages = append(messages, r.userMessage.Clone())
			inputMessages = 1
			d.state.InputPending = false
			r.userMessage = nil
		}
		messages = append(messages, ai.CloneMessages(d.state.Steering)...)
		g := Generation{ID: newIdentity(), Messages: messages, InputMessages: inputMessages}
		commands := d.state.SteeringCommands
		d.state.Generations = append(d.state.Generations, g)
		d.state.Steering = nil
		d.state.SteeringCommands = nil
		r.owner.Iterations = append(r.owner.Iterations, g.iteration())
		if d.state.Phase == PhaseDone {
			d.state.Phase = PhaseReady
		}
		if err := d.commit(r.ctx); err != nil {
			sendLoopFailure(r.ctx, r.events, r.state, err)
			return true
		}
		if err := sendEvent(r.ctx, r.events, Event{Type: EventSteeringApplied, GenerationID: g.ID, Steering: &SteeringDetail{Commands: commands}}); err != nil {
			sendLoopFailure(r.ctx, r.events, r.state, err)
			return true
		}
	}
	return false
}

// errCanceledBySteering reports that steering resolved a call before dispatch.
var errCanceledBySteering = errors.New("tool call canceled by steering")

// lastModelRequest reports whether no model request can follow the next one,
// or the current plan when one is pending: steering accepted after that could
// never be applied.
func (r *runExecution) lastModelRequest() bool {
	d := r.owner.durable
	if d.state.Pending != nil {
		return d.state.Pending.Iteration >= r.owner.MaxLoopIterations
	}
	return d.state.NextIteration >= r.owner.MaxLoopIterations
}

// takeSteering applies steering that the owner saved since the loop last took
// it. Afterwards the loop's state matches the saved continuation again.
func (d *durableLoop) takeSteering(take SteeringTake) {
	if d.control.Steering == nil {
		return
	}
	s := d.control.Steering(take)
	d.state.Steering = append(d.state.Steering, ai.CloneMessages(s.Messages)...)
	d.state.SteeringCommands = append(d.state.SteeringCommands, s.Commands...)
	if d.state.Pending == nil {
		return
	}
	for _, saved := range s.Canceled {
		for i := range d.state.Pending.Invocations {
			if d.state.Pending.Invocations[i].ID == saved.ID {
				d.state.Pending.Invocations[i] = cloneInvocationRecord(saved)
			}
		}
	}
}

// beforeTerminalBatch stops steering before a terminal batch ends the loop.
// Steering that is already waiting, or a call that steering canceled, keeps
// the loop running after the batch, so then nothing changes.
func (d *durableLoop) beforeTerminalBatch() {
	if len(d.state.Steering) > 0 {
		return
	}
	if d.state.Pending != nil && slices.ContainsFunc(d.state.Pending.Invocations, func(inv InvocationRecord) bool { return inv.CanceledBySteering }) {
		return
	}
	d.takeSteering(SteeringFinishing)
}

// finished reports whether the loop gave its final answer and holds no steering.
func (d *durableLoop) finished() bool {
	return d.state.Phase == PhaseDone && len(d.state.Steering) == 0
}

// restoreSaved makes a scheduled call publish its saved outcome instead of
// running, as for a call whose result a previous execution committed.
func (t *scheduledTool) restoreSaved(inv InvocationRecord) {
	t.restored = true
	t.result = restoredResult(inv.Result)
	t.execution = inv.Execution
}

// canceledBySteering reports whether steering resolved the call at index.
func (d *durableLoop) canceledBySteering(index int) bool {
	return d.state.Pending.Invocations[index].CanceledBySteering
}

// pauseContinuation commits settled state before emitting the paused outcome.
func (r *runExecution) pauseContinuation() {
	d := r.owner.durable
	if err := d.commit(r.ctx); err != nil {
		sendLoopFailure(r.ctx, r.events, r.state, err)
		return
	}
	r.state.markPaused()
	event := Event{Type: EventPaused}
	if d.state.Pending != nil {
		event.IterationCount = d.state.Pending.Iteration
		event.AttemptID = d.state.Pending.Attempt
		iteration := d.state.Pending.iteration()
		event.Iteration = &iteration
	}
	_ = sendEvent(r.ctx, r.events, event)
}

// resumePending continues the saved assistant plan without regenerating it.
func (r *runExecution) resumePending() iterationOutcome {
	d := r.owner.durable
	g := d.state.Pending
	ctx, state := r.state.startIteration(r.ctx, g.Iteration, g.Attempt)
	ctx, cancel := context.WithCancel(ctx)
	d.generationID = g.ID
	a := &attemptExecution{run: r, ctx: ctx, state: state, iteration: g.iteration(), cancel: cancel, generationID: g.ID}
	// The saved pending message has the accepted assistant, but no emitted tool
	// results. Restore diagnostics in precisely the plan's original order.
	for i, inv := range g.Invocations {
		a.toolCalls = append(a.toolCalls, pendingToolCall{partIndex: i, call: inv.Call.Clone()})
	}
	for _, m := range g.Messages {
		if m.Role == ai.RoleAssistant {
			for _, part := range m.Parts {
				token := ai.Token{Part: &part}
				if token.Type() == ai.TokenTypeText || token.Type() == ai.TokenTypeThought {
					if err := sendEvent(r.ctx, r.events, TokenEvent(g.Iteration, g.Attempt, r.state.retryCount, token)); err != nil {
						a.terminateSendFailure(err)
						return iterationTerminal
					}
				}
			}
		}
	}
	return r.postAttempt(a, false)
}

// commitModelStart reserves generation identity and attempt budget before the provider call.
func (r *runExecution) commitModelStart(a *attemptExecution) error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	d.generationID = newIdentity()
	a.generationID = d.generationID
	d.state.Usage = append(d.state.Usage, GenerationUsage{ID: d.generationID})
	d.state.Phase = PhaseGenerating
	d.state.NextIteration = a.iteration.Count
	d.state.NextAttempt = a.state.attemptID() + 1
	d.state.RetryCount = r.state.retryCount
	return d.commit(r.ctx)
}

// commitPlan acknowledges the exact accepted message and stable invocation identities.
func (r *runExecution) commitPlan(a *attemptExecution) error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	if d.state.Pending != nil {
		return nil
	}
	g := generationFromIteration(d.generationID, a.state.attemptID(), a.iteration)
	for _, call := range a.toolCalls {
		g.Invocations = append(g.Invocations, InvocationRecord{ID: newIdentity(), Call: call.call.Clone(), Disposition: InvocationPlanned, Execution: ToolExecution{State: ToolNotStarted}})
	}
	d.state.Pending = &g
	d.state.Phase = PhaseTools
	d.account(g.ID, a.iteration)
	return d.commit(r.ctx)
}

// account replaces usage by generation identity and retains missing-accounting status.
func (d *durableLoop) account(id string, it Iteration) {
	for index, v := range d.state.Usage {
		if v.ID == id {
			d.state.Usage[index] = GenerationUsage{ID: id, Usage: it.Usage, Reported: it.UsageReported}
			if !it.UsageReported {
				d.state.UsageIncomplete = true
			}
			return
		}
	}
	d.state.Usage = append(d.state.Usage, GenerationUsage{ID: id, Usage: it.Usage, Reported: it.UsageReported})
	if !it.UsageReported {
		d.state.UsageIncomplete = true
	}
}

// commitDiscard preserves billed usage and consumed iterations for rejected generations.
func (r *runExecution) commitDiscard(a *attemptExecution) error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	d.account(d.generationID, a.iteration)
	d.state.Phase = PhaseReady
	d.state.NextIteration = a.iteration.Count + 1
	d.state.NextAttempt = 1
	d.state.RetryCount = 0
	return d.commit(r.ctx)
}

// commitRetry preserves usage and retry budget before scheduling another attempt.
func (r *runExecution) commitRetry(a *attemptExecution) error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	d.account(d.generationID, a.iteration)
	d.state.Phase = PhaseReady
	d.state.RetryCount = r.state.retryCount
	return d.commit(r.ctx)
}

// commitIteration accepts a resolved generation before the next model request.
func (r *runExecution) commitIteration(a *attemptExecution, final bool) error {
	d := r.owner.durable
	if d == nil {
		return nil
	}
	g := generationFromIteration(d.generationID, a.state.attemptID(), a.iteration)
	g.Invocations = d.state.Pending.Invocations
	d.state.Generations = append(d.state.Generations, g)
	d.state.Pending = nil
	d.state.InputPending = false
	d.state.NextIteration = a.iteration.Count + 1
	d.state.NextAttempt = 1
	d.state.RetryCount = 0
	d.state.RequiredToolSatisfied = r.requiredToolCallSatisfied || hasPermittedToolCall(a.toolCalls, r.owner.Tools, r.owner.ToolChoice.Names)
	d.state.Phase = PhaseReady
	if final && len(d.state.Steering) == 0 {
		d.state.Phase = PhaseDone
	}
	return d.commit(r.ctx)
}

// invocation builds handler metadata from the acknowledged invocation ledger.
func (d *durableLoop) invocation(index int) Invocation {
	v := d.identity()
	inv := d.state.Pending.Invocations[index]
	v.InvocationID = inv.ID
	v.Attempt = inv.Attempt
	return v
}

// beforeDispatch fences handlers behind acknowledged intent and honors a concurrent pause.
// It returns errCanceledBySteering when steering resolved the call instead.
func (d *durableLoop) beforeDispatch(ctx context.Context, index int, execution ToolExecution, synthetic bool) error {
	if d.pausing() {
		return ErrPaused
	}
	if d.canceledBySteering(index) {
		return errCanceledBySteering
	}
	inv := &d.state.Pending.Invocations[index]
	inv.Execution = execution
	if !synthetic {
		inv.Disposition = InvocationDispatched
		inv.Attempt++
		inv.Execution.State = ToolRunning
	}
	acknowledged := d.commits
	if err := d.commit(ctx); err != nil {
		if !synthetic && !d.canceledBySteering(index) {
			if d.commits > acknowledged {
				// Storage acknowledged the intent, but delivering its commit event
				// failed, for example because the run was canceled. The handler
				// never starts, so the saved dispatch is reverted.
				if undoErr := d.abandonDispatch(ctx, index); undoErr != nil {
					err = errors.Join(err, undoErr)
				}
			} else {
				// The intent was not saved; later settlement writes must not save it.
				d.revertDispatch(index)
			}
		}
		return err
	}
	// Steering accepted before this commit canceled the call: the owner saved
	// the canceled record in place of the dispatch intent.
	if d.canceledBySteering(index) {
		return errCanceledBySteering
	}
	if d.pausing() {
		if synthetic {
			inv.Execution.State = ToolNotStarted
			if err := d.commitSettled(ctx); err != nil {
				return err
			}
		} else if err := d.abandonDispatch(ctx, index); err != nil {
			return err
		}
		return ErrPaused
	}
	return nil
}

// abandonDispatch reverts an acknowledged dispatch whose handler never started,
// so recovery does not report an unknown outcome for it.
func (d *durableLoop) abandonDispatch(ctx context.Context, index int) error {
	d.revertDispatch(index)
	return d.commitSettled(ctx)
}

// revertDispatch undoes a dispatch intent in memory. A call that steering
// canceled stays canceled.
func (d *durableLoop) revertDispatch(index int) {
	inv := &d.state.Pending.Invocations[index]
	if inv.CanceledBySteering {
		return
	}
	inv.Disposition = InvocationPlanned
	inv.Execution.State = ToolNotStarted
	inv.Attempt--
}

// completed saves processed outcomes independently, including during cancellation.
// A handler interrupted because the execution stopped (canceled or timed out
// with the batch) may have partly run its effect. Its dispatch stays saved, so
// resuming requires an explicit recovery resolution instead of showing the
// model an error that could lead to a duplicate call.
func (d *durableLoop) completed(ctx context.Context, done toolCompletion, interrupted bool) error {
	// Only a call that never ran can be canceled by steering, such as one
	// refused without a handler, and an acknowledged cancellation stays.
	if interrupted || d.canceledBySteering(done.index) {
		return nil
	}
	inv := &d.state.Pending.Invocations[done.index]
	inv.Execution = done.execution
	inv.Disposition = InvocationCompleted
	inv.ProcessingFailed = done.err != nil
	if done.result != nil {
		output := done.result.canonical(inv.Call)
		inv.Result = &output
	}
	return d.commitSettled(ctx)
}

// prepareTasks restores completed results and rejects unresolved output failures.
func (d *durableLoop) prepareTasks(tasks []scheduledTool) error {
	if d.state.Pending == nil || len(tasks) != len(d.state.Pending.Invocations) {
		return ErrContinuation
	}
	for i := range tasks {
		inv := d.state.Pending.Invocations[i]
		if inv.Disposition == InvocationCompleted {
			if inv.ProcessingFailed {
				return &RecoveryRequiredError{Invocations: []InvocationRecord{inv}}
			}
			tasks[i].execution = inv.Execution
			tasks[i].result = restoredResult(inv.Result)
			tasks[i].restored = true
		} else if inv.Disposition == InvocationDispatched {
			return &RecoveryRequiredError{Invocations: []InvocationRecord{inv}}
		}
	}
	return nil
}

// deferredApprovals persists requests or decisions before admission and rechecks policy.
func (d *durableLoop) deferredApprovals(ctx context.Context, l *Loop, tasks []scheduledTool, events chan<- Event, iteration, attempt, retry int) error {
	pending := false
	for i := range tasks {
		task := &tasks[i]
		inv := &d.state.Pending.Invocations[i]
		if task.restored {
			continue
		}
		// A recorded explicit denial survives policy changes. A recorded approval
		// never overrides a new policy denial.
		if inv.ApprovalDecision != nil && !inv.ApprovalDecision.Approved && task.execution.Decision.Action != ToolDeny {
			task.execution.ApprovalID = inv.Approval.ID
			task.execution.Approval = ToolDecision{Action: ToolDeny, Code: "approval_denied", Reason: inv.ApprovalDecision.Reason}
			task.result = &ToolResult{Err: decisionError(task.execution.Approval, ErrToolDenied)}
		}
		if task.execution.Decision.Action != ToolRequireApproval {
			continue
		}
		if inv.Approval == nil {
			request := ToolApprovalRequest{ID: newIdentity(), Input: ToolPolicyInput{Call: inv.Call.Clone(), Traits: task.options.Traits}, Decision: task.execution.Decision}
			// A rejected input is refused without a persisted request, so it
			// never pauses the run.
			ok, err := l.prepareApproval(ctx, task, &request)
			if err != nil {
				return err
			}
			if !ok {
				continue
			}
			inv.Approval = &request
		}
		task.execution.ApprovalID = inv.Approval.ID
		if inv.ApprovalDecision == nil {
			pending = true
			continue
		}
		task.execution.Approval = ToolDecision{Action: ToolDeny, Code: "approval_denied", Reason: inv.ApprovalDecision.Reason}
		if inv.ApprovalDecision.Approved {
			task.execution.Approval.Action = ToolAllow
			task.execution.Approval.Code = "approval_granted"
			task.result = nil
		} else {
			task.result = &ToolResult{Err: decisionError(task.execution.Approval, ErrToolDenied)}
		}
	}
	for i := range tasks {
		d.state.Pending.Invocations[i].Execution = tasks[i].execution
	}
	if err := d.commit(ctx); err != nil {
		return err
	}
	// Steering taken with that commit may have canceled calls that were
	// waiting for a decision; they no longer wait.
	pending = false
	for i, task := range tasks {
		inv := d.state.Pending.Invocations[i]
		if inv.Approval == nil || task.restored || inv.CanceledBySteering {
			continue
		}
		if task.execution.Decision.Action == ToolRequireApproval && inv.ApprovalDecision == nil {
			pending = true
		}
		kind := EventToolApprovalRequested
		if inv.ApprovalDecision != nil {
			kind = EventToolApprovalResolved
		}
		if err := sendEvent(ctx, events, Event{Type: kind, IterationCount: iteration, AttemptID: attempt, RetryCount: retry, ToolCall: &task.pending.call, ToolApproval: inv.Approval, ToolExecution: &task.execution}); err != nil {
			return err
		}
	}
	if pending {
		return ErrPaused
	}
	return nil
}

// Identity is attached at the loop event boundary by the single coordinator.
type durableEventKey struct{}

// durableRuns counts running durable loops. While it is zero, event sends skip
// the context lookup for a durable loop, so processes that never use durability
// pay nothing per streamed event.
var durableRuns atomic.Int64

// stampLoopEvent attaches recovery identities at the coordinator-owned event boundary.
func stampLoopEvent(ctx context.Context, event Event) Event {
	if durableRuns.Load() == 0 {
		return event
	}
	d, _ := ctx.Value(durableEventKey{}).(*durableLoop)
	if d == nil {
		return event
	}
	if event.GenerationID == "" {
		event.GenerationID = d.generationID
	}
	if event.ToolCall != nil && d.state.Pending != nil {
		for _, inv := range d.state.Pending.Invocations {
			if inv.Call.ID == event.ToolCall.ID {
				event.InvocationID = inv.ID
				break
			}
		}
	}
	return event
}

// isPause distinguishes cooperative suspension from execution failure.
func isPause(err error) bool { return errors.Is(err, ErrPaused) }

// commitTerminalUsage saves the known cost of a canceled or failed attempt. The
// attempt's outcome is then known, so it is settled: a resume starts a new
// attempt instead of charging retry budget for an interrupted one.
func (a *attemptExecution) commitTerminalUsage() error {
	d := a.run.owner.durable
	if d == nil {
		return nil
	}
	if d.failed != nil {
		return d.failed
	}
	if a.generationID == "" {
		return nil
	}
	d.account(a.generationID, a.iteration)
	if d.state.Phase == PhaseGenerating {
		d.state.Phase = PhaseReady
	}
	return d.commitSettled(a.run.ctx)
}

// joinTerminalUsage saves terminal usage and adds a failure to do so to err,
// unless err already reports that same latched failure.
func (a *attemptExecution) joinTerminalUsage(err error) error {
	if commitErr := a.commitTerminalUsage(); commitErr != nil && !errors.Is(err, commitErr) {
		return errors.Join(err, commitErr)
	}
	return err
}

// terminateCommit ends an attempt whose checkpoint commit failed. A failure
// caused by canceling the execution, including a commit event that could not be
// delivered, is a cancellation rather than a storage failure.
func (a *attemptExecution) terminateCommit(err error) attemptOutcome {
	if cancelErr := cancellationError(a.run.ctx, err); cancelErr != nil {
		return a.terminateCanceled(cancelErr)
	}
	return a.terminateError(err)
}

// sendLoopFailure reports a run-level failure, as a cancellation when the
// execution was canceled.
func sendLoopFailure(ctx context.Context, events chan<- Event, state *loopRunState, err error) {
	if cancelErr := cancellationError(ctx, err); cancelErr != nil {
		sendLoopCanceled(ctx, events, state, cancelErr)
		return
	}
	sendLoopError(ctx, events, state, err)
}
