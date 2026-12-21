package loop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/Samuelk0nrad/gai"
	"github.com/Samuelk0nrad/gai/ai"
)

// DetachedApprovalVersion identifies the DetachedApproval schema.
const DetachedApprovalVersion = 1

// AwaitingApprovalStatus is the status in the default synthetic result of a
// detached approval.
const AwaitingApprovalStatus = "awaiting_user_approval"

// approvalDetachedCode marks a call handed off as a detached approval.
const approvalDetachedCode = "approval_detached"

// detachedHandoff reports whether execution is a call handed off as a
// detached approval within the run.
func detachedHandoff(execution ToolExecution) bool {
	return execution.State == ToolNotStarted && execution.Approval.Action == ToolRequireApproval && execution.Approval.Code == approvalDetachedCode
}

// DetachedApprovals is the application storage for approvals that a run hands
// off without waiting or pausing. Every field except ResultText is required.
//
// Create durably saves a new pending record before the model sees its
// synthetic result. It must be idempotent by Request.ID: when a record with
// that ID exists, whatever its state, Create keeps it and returns nil. A
// durable run that recovers before its tool results were saved creates the
// same request again. An error terminates the run. Storage is the source of
// truth: if the run ends after Create returned nil but before
// EventToolApprovalRequested was delivered, the record stays pending without
// an event. A durable run creates and announces it again on resume; for
// other runs, reconcile pending records from storage, for example by RunID.
//
// Commit saves next by compare-and-swap from the expected revision, like
// agent.Durability.Commit. Returning nil promises that exactly next was
// durably saved. On an ambiguous acknowledgement, reload the record and
// compare its revision and content before returning nil. Every dispatch has
// its own DispatchID, so equal content means the same write. A lost
// compare-and-swap must return an error: that is how concurrent resolutions
// run a call at most once. Never reuse a revision for a request ID: do not
// delete a record and let Create save it again at revision 1, because a write
// that expects an old revision could then succeed. Dispatch and outcome
// writes during a resolution use
// a context that keeps values but ignores cancellation, so Commit must enforce
// its own storage timeout. Commit and Create must not modify their argument.
//
// ResultText renders the synthetic tool result the model receives instead of
// the call's output. Nil uses AwaitingApprovalText. It must not panic.
type DetachedApprovals struct {
	Create     func(context.Context, DetachedApproval) error
	Commit     func(ctx context.Context, expected uint64, next DetachedApproval) error
	ResultText func(DetachedApproval) string
}

// Validate rejects incomplete storage.
func (s *DetachedApprovals) Validate() error {
	if s == nil || s.Create == nil || s.Commit == nil {
		return fmt.Errorf("%w: Create and Commit are required", ErrDetachedApproval)
	}
	return nil
}

// DetachedApproval is the application-stored record of one detached approval.
// GAI owns its transitions; the application stores it and passes it back.
//
// Disposition uses the invocation ledger's vocabulary:
//   - InvocationPlanned: waiting for a decision (Decision is nil).
//   - InvocationDispatched: approved and admitted; the handler may have run.
//     Its outcome is unknown until the record is completed, so it requires
//     RecoverDetachedApproval when the execution that dispatched it ended.
//   - InvocationCompleted: denied (Decision.Approved is false and Result holds
//     the refusal) or executed (Result holds the processed output, unless
//     ProcessingFailed).
//
// RunID and Invocation identify the run and, for durable runs, the accepted
// call that requested the approval. Invocation.StageID routes a record from a
// middleware stage to the agent that registered the tool.
type DetachedApproval struct {
	Version     int                   `json:"version"`
	Revision    uint64                `json:"revision"`
	RunID       string                `json:"run_id,omitempty"`
	Invocation  *Invocation           `json:"invocation,omitempty"`
	Request     ToolApprovalRequest   `json:"request"`
	Disposition InvocationDisposition `json:"disposition"`
	// CommandID is the application's idempotency key for the resolution.
	CommandID string                `json:"command_id,omitempty"`
	Decision  *ToolApprovalDecision `json:"decision,omitempty"`
	// RetiredCommandIDs lists the commands whose dispatch a recovery returned
	// to pending, oldest first. A retired command never resolves the record
	// again. There is one per recovery, so a pending or denied record has
	// Attempt of them and an approved one Attempt-1.
	RetiredCommandIDs []string `json:"retired_command_ids,omitempty"`
	// Attempt counts physical dispatches, including explicitly recovered replays.
	Attempt int `json:"attempt,omitempty"`
	// DispatchID is unique to the latest dispatch, so no two dispatch writes
	// are equal: a Commit that reloads the record after an ambiguous
	// acknowledgement can tell its own write from a concurrent one.
	DispatchID string `json:"dispatch_id,omitempty"`
	// DispatchedAt is when the latest dispatch was attempted, in UTC. A
	// dispatched record may belong to a resolution that is still running.
	DispatchedAt     time.Time      `json:"dispatched_at,omitzero"`
	Execution        ToolExecution  `json:"execution"`
	Result           *ai.ToolResult `json:"result,omitempty"`
	ProcessingFailed bool           `json:"processing_failed,omitempty"`
}

// Clone returns a deep copy that shares no mutable memory with a.
func (a DetachedApproval) Clone() DetachedApproval {
	if a.Invocation != nil {
		invocation := *a.Invocation
		a.Invocation = &invocation
	}
	a.Request = a.Request.Clone()
	if a.Decision != nil {
		decision := *a.Decision
		a.Decision = &decision
	}
	a.RetiredCommandIDs = slices.Clone(a.RetiredCommandIDs)
	if a.Result != nil {
		result := *a.Result
		result.Parts = ai.CloneParts(result.Parts)
		a.Result = &result
	}
	return a
}

// Pending reports whether the approval waits for a decision.
func (a DetachedApproval) Pending() bool {
	return a.Disposition == InvocationPlanned
}

// Validate checks the schema and the invariants of each disposition. Records
// come back from application storage, so GAI validates them before use.
func (a DetachedApproval) Validate() error {
	invalid := func(reason string) error { return fmt.Errorf("%w: %s", ErrDetachedApproval, reason) }
	if _, err := json.Marshal(a); err != nil {
		return fmt.Errorf("%w: %w", ErrDetachedApproval, err)
	}
	if a.Version != DetachedApprovalVersion || a.Revision == 0 {
		return invalid("unsupported version or zero revision")
	}
	call := a.Request.Input.Call
	if a.Request.ID == "" || a.Request.Decision.Action != ToolRequireApproval {
		return invalid("request needs an ID and an approval-required decision")
	}
	if err := call.Validate(); err != nil || !json.Valid(call.Args) {
		return invalid("request has an invalid tool call")
	}
	if err := a.Request.Preview.validate(); err != nil {
		return invalid("preview details are not valid JSON")
	}
	if a.Invocation != nil && a.Invocation.InvocationID == "" {
		return invalid("invocation needs an ID")
	}
	if a.Attempt < 0 || a.Execution.ApprovalID != a.Request.ID {
		return invalid("negative attempt or mismatched approval ID")
	}
	resolved := a.CommandID != "" && a.Decision != nil
	if a.Decision != nil && a.Decision.RequestID != a.Request.ID {
		return invalid("decision does not match the request")
	}
	switch a.Disposition {
	case InvocationPlanned:
		if a.CommandID != "" || a.Decision != nil || a.Result != nil || a.ProcessingFailed || a.hasDispatch() {
			return invalid("pending record has a resolution")
		}
	case InvocationDispatched:
		if !resolved || !a.Decision.Approved || a.Attempt < 1 || !a.dispatched() || a.Result != nil || a.ProcessingFailed {
			return invalid("dispatched record needs an approval and no result")
		}
	case InvocationCompleted:
		if !resolved || (a.Result == nil) != a.ProcessingFailed {
			return invalid("completed record needs a resolution and exactly one of result or processing failure")
		}
		if !a.Decision.Approved && (a.Result == nil || a.Execution.State != ToolNotStarted || a.hasDispatch()) {
			return invalid("denied record needs a refusal and no execution")
		}
		if a.Decision.Approved && (a.Attempt < 1 || !a.dispatched()) {
			return invalid("executed record needs a dispatch attempt")
		}
	default:
		return invalid("unknown disposition")
	}
	retired := make(map[string]bool, len(a.RetiredCommandIDs))
	for _, id := range a.RetiredCommandIDs {
		if id == "" || retired[id] {
			return invalid("retired command IDs must be non-empty and unique")
		}
		retired[id] = true
	}
	if retired[a.CommandID] {
		return invalid("the record's command is retired")
	}
	// Each recovery retires the command of one dispatch, and recoveries and
	// dispatches alternate. The exact count also catches storage that drops
	// the list.
	recoveries := a.Attempt
	if a.Decision != nil && a.Decision.Approved {
		recoveries--
	}
	if len(a.RetiredCommandIDs) != recoveries {
		return invalid("retired command IDs do not match the dispatch attempts")
	}
	if a.Result != nil {
		if a.Result.ToolCallID != call.ID || a.Result.Name != call.Name {
			return invalid("result does not match the call")
		}
		if err := (ai.Message{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: a.Result}}}).Validate(); err != nil {
			return fmt.Errorf("%w: %w", ErrDetachedApproval, err)
		}
	}
	return nil
}

// dispatched reports whether the record has a complete dispatch identity.
func (a DetachedApproval) dispatched() bool {
	return a.DispatchID != "" && !a.DispatchedAt.IsZero()
}

// hasDispatch reports whether any part of a dispatch identity is present.
func (a DetachedApproval) hasDispatch() bool {
	return a.DispatchID != "" || !a.DispatchedAt.IsZero()
}

// AwaitingApprovalText is the default synthetic result of a detached approval:
// JSON with the AwaitingApprovalStatus status, the approval ID, the tool name,
// the preview summary when there is one, and an instruction for the model.
func AwaitingApprovalText(approval DetachedApproval) string {
	payload := struct {
		Status     string `json:"status"`
		ApprovalID string `json:"approval_id"`
		Tool       string `json:"tool"`
		Summary    string `json:"summary,omitempty"`
		Message    string `json:"message"`
	}{
		Status:     AwaitingApprovalStatus,
		ApprovalID: approval.Request.ID,
		Tool:       approval.Request.Input.Call.Name,
		Message:    "Not run yet: the user must approve this action first. It runs once approved, without another reply from you. Tell the user what needs approval and do not call the tool again for this action.",
	}
	if approval.Request.Preview != nil {
		payload.Summary = approval.Request.Preview.Summary
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return AwaitingApprovalStatus
	}
	return string(data)
}

// ToolDeniedError reports that ToolPolicy denied an approved detached call
// when it was about to run. The record is unchanged, so a later resolution can
// run it once policy allows it again. It matches ErrToolDenied.
type ToolDeniedError struct{ Decision ToolDecision }

// Error returns the policy's safe reason, or the generic denial text.
func (e *ToolDeniedError) Error() string {
	if e.Decision.Reason != "" {
		return e.Decision.Reason
	}
	return ErrToolDenied.Error()
}

// Unwrap allows errors.Is to identify a policy denial.
func (e *ToolDeniedError) Unwrap() error { return ErrToolDenied }

// restoreDetached marks calls that an earlier execution handed off, so they
// keep their synthetic outcome instead of running. Without detached approvals
// configured the run fails closed rather than resolving them another way.
func (d *durableLoop) restoreDetached(tasks []scheduledTool, configured bool) error {
	for i := range tasks {
		inv := d.state.Pending.Invocations[i]
		if tasks[i].restored || inv.DetachedApproval == nil {
			continue
		}
		if !configured {
			return fmt.Errorf("%w: an accepted call has a detached approval but DetachedApprovals is not configured", ErrContinuation)
		}
		request := inv.DetachedApproval.Clone()
		tasks[i].detached = &request
		tasks[i].execution.Decision = request.Decision
	}
	return nil
}

// detachedToolApprovals hands approval-required calls to the application. A
// durable loop first saves each new request with its invocation, so recovery
// creates the same request again instead of a duplicate, and the call never
// runs within the loop afterwards. Create happens before the request event, so
// a consumer of the event can rely on the saved record. Once the loop observes
// a pause it hands off and announces nothing more: a request saved before then
// is created on Resume, and other calls are evaluated again.
func (l *Loop) detachedToolApprovals(ctx context.Context, tasks []scheduledTool, events chan<- Event, iteration, attempt, retry int) error {
	d := l.durable
	requests := make([]*ToolApprovalRequest, len(tasks))
	for i := range tasks {
		task := &tasks[i]
		if err := ctx.Err(); err != nil {
			return err
		}
		if task.restored {
			continue
		}
		request := task.detached
		if request == nil {
			if task.execution.Decision.Action != ToolRequireApproval {
				continue
			}
			fresh := ToolApprovalRequest{ID: newIdentity(), Input: ToolPolicyInput{Call: task.pending.call.Clone(), Traits: task.options.Traits}, Decision: task.execution.Decision}
			ok, err := l.prepareApproval(ctx, task, &fresh)
			if err != nil {
				return err
			}
			if !ok {
				continue
			}
			request = &fresh
		}
		task.execution.ApprovalID = request.ID
		task.execution.Approval = ToolDecision{Action: ToolRequireApproval, Code: approvalDetachedCode}
		requests[i] = request
	}
	// A pause requested while policy or a preparer ran stops the batch before
	// any request is saved. The pause commits the loop state as it is, so no
	// handoff may be written to it before this check.
	if d.pausing() {
		return ErrPaused
	}
	created := false
	if d != nil {
		for i, request := range requests {
			if request != nil && tasks[i].detached == nil {
				saved := request.Clone()
				d.state.Pending.Invocations[i].DetachedApproval = &saved
				created = true
			}
		}
	}
	if d != nil && created {
		for i := range tasks {
			if !tasks[i].restored {
				d.state.Pending.Invocations[i].Execution = tasks[i].execution
			}
		}
		if err := d.commit(ctx); err != nil {
			return err
		}
	}
	for i, request := range requests {
		if request == nil {
			continue
		}
		task := &tasks[i]
		// Steering saved before that commit canceled the call, and the loop
		// took the canceled record with it; nothing was handed off.
		if d != nil && d.canceledBySteering(i) {
			continue
		}
		// The handoff is saved, as after a crash before Create: Resume creates
		// and announces the record.
		if d.pausing() {
			return ErrPaused
		}
		approval := DetachedApproval{
			Version: DetachedApprovalVersion, Revision: 1, Request: request.Clone(), Disposition: InvocationPlanned,
			Execution: ToolExecution{Decision: request.Decision, ApprovalID: request.ID, State: ToolNotStarted},
		}
		if runID, ok := gai.ObservationRunIDFromContext(ctx); ok {
			approval.RunID = runID
		}
		if d != nil {
			invocation := d.invocation(i)
			approval.Invocation = &invocation
			approval.RunID = invocation.RunID
		}
		text, err := createDetachedApproval(ctx, l.DetachedApprovals, approval)
		if err != nil {
			return err
		}
		task.result = &ToolResult{Text: text}
		if events != nil {
			event := Event{Type: EventToolApprovalRequested, IterationCount: iteration, AttemptID: attempt, RetryCount: retry, ToolCall: &task.pending.call, ToolApproval: request, ToolExecution: &task.execution}
			if err := sendEvent(ctx, events, event); err != nil {
				return err
			}
		}
	}
	return nil
}

// createDetachedApproval saves a new record and renders its synthetic text.
func createDetachedApproval(ctx context.Context, store *DetachedApprovals, approval DetachedApproval) (text string, err error) {
	defer func() {
		if recover() != nil {
			text, err = "", ErrToolPanic
		}
	}()
	if err := store.Create(ctx, approval.Clone()); err != nil {
		return "", fmt.Errorf("%w: %w", ErrToolApproval, err)
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if store.ResultText == nil {
		return AwaitingApprovalText(approval), nil
	}
	return store.ResultText(approval.Clone()), nil
}

// DetachedApprovalResolution is one decision for a detached approval.
// CommandID is the application's idempotency key: redelivering the same
// command and decision returns the saved outcome without running the call
// again. Decision.RequestID must be the record's request ID.
//
// Use a new CommandID for each decision a person makes. A recovery that
// returns the record to pending retires its command, and only a new command
// resolves it again. Build the ID once, from the pending record the person
// decided on, such as fmt.Sprintf("card-7:approve:%d", approval.Attempt), and
// keep it with the decision: a double tap repeats it, and a decision after a
// recovery gets a new one. Reuse it on redelivery. Deriving it again from a
// reloaded record changes it once the call is dispatched, because a dispatch
// increments Attempt, and the redelivery then gets ErrDetachedApprovalConflict
// instead of the saved outcome.
type DetachedApprovalResolution struct {
	CommandID string
	Decision  ToolApprovalDecision
}

// ResolveDetachedApproval applies a decision to a detached approval without a
// model request. It returns the record as of the last commit storage
// acknowledged; when a commit fails, the write may still have landed, so the
// application reloads the record before retrying. Observations and result
// processing use the record's RunID unless ctx carries an observation run ID.
//
// A denial completes the record with the refusal as its result. An approval:
//  1. Looks up the call's current registration among all of Loop.Tools. A
//     missing tool returns ErrToolNotFound.
//  2. Waits for the registration's ToolGuard, honoring ctx.
//  3. Evaluates ToolPolicy again with the registration's current traits. A
//     denial returns a *ToolDeniedError. Neither a denial nor a missing tool
//     changes the record, so a later resolution can run the call once that
//     is fixed. An approval-required decision is satisfied by this approval.
//  4. Commits the dispatch, with a new DispatchID and DispatchedAt, using a
//     context that ignores cancellation. A lost compare-and-swap returns the
//     Commit error before the handler runs, so concurrent resolutions run a
//     call at most once.
//  5. Runs exactly the saved call with the registration's timeout or
//     ToolExecution.DefaultTimeout, Loop.ToolResultProcessor, Loop.Media and
//     the tool span, metrics and observations of an in-run call. The
//     handler receives InvocationFromContext with the originating invocation,
//     or, for a non-durable run, InvocationID set to the request ID and RunID
//     to the record's run. Use RunID + ":" + InvocationID as an external
//     idempotency key.
//  6. Commits the outcome with a context that ignores cancellation.
//
// If ctx ends before the handler starts, the dispatch is reverted to pending.
// If the handler stops because ctx ended, the record stays dispatched and
// returns ctx's error; it then needs RecoverDetachedApproval. A result
// processing failure or a panic completes the record with ProcessingFailed
// and returns the error. When saving the outcome or the revert fails, the
// error is a *DetachedOutcomeError that carries the unsaved outcome.
//
// Redelivering a command whose record is dispatched or failed processing
// returns an error matching ErrRecoveryRequired; any other command or decision
// returns ErrDetachedApprovalConflict. So does a command in RetiredCommandIDs,
// whatever the record's state: a recovery reopened its dispatch, and a delayed
// copy of it must not take the reopened approval. A different command decided
// before the recovery but delivered after it still resolves the pending
// record; to drop such decisions, compare an attempt carried in the command
// with the loaded record's Attempt. A dispatched record may belong to a
// resolution that is still running. Recover it only once you have confirmed
// that the resolution returned or its process stopped. The handler runs on
// the resolution's goroutine, so a returned resolution has no running handler.
// The age of DispatchedAt is not such a confirmation: a handler can ignore its
// timeout. Without confirmation, fence the original resolver first, for
// example with a worker lease of your own.
//
// The method reads Loop configuration only, so concurrent resolutions may
// share a Loop. ToolOptions.Serial and ToolExecution.MaxConcurrent apply within
// one run and have no effect here. Authorizing the person who decides is the
// application's job; ctx reaches ToolPolicy and the handler.
func (l *Loop) ResolveDetachedApproval(ctx context.Context, approval DetachedApproval, resolution DetachedApprovalResolution) (DetachedApproval, error) {
	store, err := l.detachedStore()
	if err != nil {
		return approval, err
	}
	if err := approval.Validate(); err != nil {
		return approval, err
	}
	approval = approval.Clone()
	if resolution.CommandID == "" || resolution.Decision.RequestID != approval.Request.ID {
		return approval, fmt.Errorf("%w: a resolution needs a command ID and the request's ID", ErrDetachedApproval)
	}
	if slices.Contains(approval.RetiredCommandIDs, resolution.CommandID) {
		return approval, fmt.Errorf("%w: command %q was retired by a recovery", ErrDetachedApprovalConflict, resolution.CommandID)
	}
	if approval.Decision != nil {
		if approval.CommandID != resolution.CommandID || *approval.Decision != resolution.Decision {
			return approval, ErrDetachedApprovalConflict
		}
		if approval.Disposition == InvocationDispatched || approval.ProcessingFailed {
			return approval, fmt.Errorf("%w: detached approval %s has no usable outcome", ErrRecoveryRequired, approval.Request.ID)
		}
		return approval, nil
	}
	if err := ctx.Err(); err != nil {
		return approval, err
	}
	if _, ok := gai.ObservationRunIDFromContext(ctx); !ok && approval.RunID != "" {
		ctx = gai.WithObservationRunID(ctx, approval.RunID)
	}
	processor := l.resultProcessorFor(ai.NewMediaAdapter(l.Model, l.Media))
	if !resolution.Decision.Approved {
		return l.denyDetached(ctx, store, approval, resolution, processor)
	}
	return l.runDetached(ctx, store, approval, resolution, processor)
}

// detachedStore checks the dependencies a resolution uses without changing
// the Loop, which may be shared.
func (l *Loop) detachedStore() (*DetachedApprovals, error) {
	if l == nil {
		return nil, ErrNilLoop
	}
	if l.DetachedApprovals == nil {
		return nil, fmt.Errorf("%w: DetachedApprovals is not configured", ErrDetachedApproval)
	}
	if err := l.DetachedApprovals.Validate(); err != nil {
		return nil, err
	}
	if err := l.ToolExecution.Validate(); err != nil {
		return nil, err
	}
	if l.ToolPolicy != nil && nilImplementation(l.ToolPolicy) {
		return nil, fmt.Errorf("%w: typed nil policy", ErrToolPolicy)
	}
	if l.ToolResultProcessor != nil && nilImplementation(l.ToolResultProcessor) {
		return nil, fmt.Errorf("%w: processor is a typed nil", ErrToolResultProcess)
	}
	return l.DetachedApprovals, nil
}

// denyDetached completes a pending record with the refusal the model would
// see for a denied in-run approval.
func (l *Loop) denyDetached(ctx context.Context, store *DetachedApprovals, approval DetachedApproval, resolution DetachedApprovalResolution, processor ToolResultProcessor) (DetachedApproval, error) {
	call := approval.Request.Input.Call
	traits := approval.Request.Input.Traits
	if _, options, err := l.detachedRegistration(call.Name); err == nil {
		traits = options.Traits
	}
	refusal := ToolDecision{Action: ToolDeny, Code: "approval_denied", Reason: resolution.Decision.Reason}
	original := ToolResult{Err: decisionError(refusal, ErrToolDenied)}
	processed, err := processUninvoked(ctx, scheduledTool{pending: pendingToolCall{call: call.Clone()}, options: ToolOptions{Traits: traits}, result: &original}, processor)
	if err != nil {
		return approval, err
	}
	next := approval.Clone()
	decision := resolution.Decision
	next.Disposition = InvocationCompleted
	next.CommandID = resolution.CommandID
	next.Decision = &decision
	next.Execution = ToolExecution{Decision: approval.Request.Decision, ApprovalID: approval.Request.ID, Approval: refusal, State: ToolNotStarted, Output: outputState(original, processed)}
	result := processed.canonical(call)
	next.Result = &result
	return commitDetached(ctx, store, approval, next)
}

// detachedRegistration finds the current registration of name.
func (l *Loop) detachedRegistration(name string) (Tool, ToolOptions, error) {
	tools, optionsByName, err := snapshotToolRegistrations(l.Tools)
	if err != nil {
		return nil, ToolOptions{}, err
	}
	options, ok := optionsByName[name]
	if !ok {
		return nil, ToolOptions{}, fmt.Errorf("%w: %s", ErrToolNotFound, name)
	}
	for _, tool := range tools {
		if tool.Name() == name {
			return tool, options, nil
		}
	}
	return nil, ToolOptions{}, fmt.Errorf("%w: %s", ErrToolNotFound, name)
}

// runDetached admits and runs an approved pending record once.
func (l *Loop) runDetached(ctx context.Context, store *DetachedApprovals, approval DetachedApproval, resolution DetachedApprovalResolution, processor ToolResultProcessor) (DetachedApproval, error) {
	call := approval.Request.Input.Call.Clone()
	tool, options, err := l.detachedRegistration(call.Name)
	if err != nil {
		return approval, err
	}
	release, err := acquireToolGuard(ctx, options.Guard)
	if err != nil {
		return approval, err
	}
	released := false
	defer func() {
		if !released {
			release()
		}
	}()
	// Policy is evaluated once the guard admits the call, so a permission
	// revoked while the resolution waited still applies.
	input := ToolPolicyInput{Call: call, Traits: options.Traits}
	decision := ToolDecision{Action: ToolAllow}
	if l.ToolPolicy != nil {
		if decision, err = evaluateToolPolicy(ctx, l.ToolPolicy, input); err != nil {
			return approval, err
		}
	}
	if decision.Action == ToolDeny {
		return approval, &ToolDeniedError{Decision: decision}
	}
	dispatched := approval.Clone()
	approvedBy := resolution.Decision
	dispatched.Disposition = InvocationDispatched
	dispatched.CommandID = resolution.CommandID
	dispatched.Decision = &approvedBy
	dispatched.Attempt++
	dispatched.Execution = ToolExecution{Decision: decision, ApprovalID: approval.Request.ID, Approval: ToolDecision{Action: ToolAllow, Code: "approval_granted", Reason: approvedBy.Reason}, State: ToolRunning}
	if err := ctx.Err(); err != nil {
		return approval, err
	}
	dispatched.DispatchID = newIdentity()
	dispatched.DispatchedAt = time.Now().UTC()
	// The dispatch ignores cancellation. Without an owner fence, a write that
	// landed unseen could not be safely reverted: reverting by revision alone
	// could undo another resolution's dispatch. A cancellation during the
	// write keeps the handler from starting, and the dispatch is reverted
	// below.
	dispatched, err = commitDetached(context.WithoutCancel(ctx), store, approval, dispatched)
	if err != nil {
		return approval, err
	}
	invocation := Invocation{RunID: approval.RunID, InvocationID: approval.Request.ID}
	if approval.Invocation != nil {
		invocation = *approval.Invocation
	}
	invocation.Attempt = dispatched.Attempt
	timeout := l.ToolExecution.DefaultTimeout
	if options.Timeout != nil {
		timeout = *options.Timeout
	}
	execution := dispatched.Execution
	result, processErr := runDetachedTool(context.WithValue(ctx, invocationKey{}, invocation), input, tool, processor, timeout, &execution, l.ObservationSink)
	release()
	released = true
	settle := context.WithoutCancel(ctx)
	if ctxErr := ctx.Err(); ctxErr != nil {
		switch execution.State {
		case ToolNotStarted:
			// The handler provably never started: revert the dispatch so the
			// record does not report an unknown outcome.
			reverted, err := commitDetached(settle, store, dispatched, approval)
			if err != nil {
				outcome := approval.Clone()
				outcome.Revision = dispatched.Revision + 1
				return dispatched, &DetachedOutcomeError{Outcome: outcome, Err: errors.Join(ctxErr, err)}
			}
			return reverted, ctxErr
		case ToolCanceled, ToolTimedOut:
			// The handler stopped because the resolution ended and may have
			// partly run its effect. Only an explicit recovery resolves it.
			return dispatched, ctxErr
		}
	}
	completed := dispatched.Clone()
	completed.Disposition = InvocationCompleted
	completed.Execution = execution
	completed.ProcessingFailed = processErr != nil
	if result != nil {
		output := result.canonical(call)
		completed.Result = &output
	}
	saved, err := commitDetached(settle, store, dispatched, completed)
	if err != nil {
		completed.Revision = dispatched.Revision + 1
		return dispatched, &DetachedOutcomeError{Outcome: completed, Err: errors.Join(err, processErr)}
	}
	return saved, processErr
}

// DetachedOutcomeError reports an outcome of ResolveDetachedApproval that was
// known after the dispatch was saved but could not be saved itself. Outcome is
// a valid record: completed, or pending when the handler never started.
//
// Save it as is with DetachedApprovals.Commit(ctx, Outcome.Revision-1,
// Outcome). The compare-and-swap expects the revision of the dispatch that
// produced Outcome, so it fails once the record has changed, for example when
// it was recovered and dispatched again. Do not apply Outcome to a reloaded
// record: it would pair this dispatch's result with a later one. When the
// commit fails, reload the record. If it is still at Outcome.Revision-1,
// retry. Otherwise stop: either the first write landed, or the record has
// moved on and Outcome no longer applies.
type DetachedOutcomeError struct {
	// Outcome is the record that was not saved.
	Outcome DetachedApproval
	Err     error
}

func (e *DetachedOutcomeError) Error() string { return e.Err.Error() }

func (e *DetachedOutcomeError) Unwrap() error { return e.Err }

// runDetachedTool runs the observed tool pipeline. A panic in the handler or
// processor is a processing failure, as for a loop worker.
func runDetachedTool(ctx context.Context, input ToolPolicyInput, tool Tool, processor ToolResultProcessor, timeout time.Duration, execution *ToolExecution, sink gai.ObservationSink) (result *ToolResult, err error) {
	defer func() {
		if recover() != nil {
			result, err = nil, ErrToolPanic
			execution.Output = ToolOutputRejected
			if execution.State == ToolRunning {
				execution.State = ToolFailed
			}
		}
	}()
	result, _, err = processObservedToolExecution(ctx, input, []Tool{tool}, processor, timeout, execution, sink)
	return result, err
}

// commitDetached saves next as the revision after current.
func commitDetached(ctx context.Context, store *DetachedApprovals, current, next DetachedApproval) (saved DetachedApproval, err error) {
	defer func() {
		if recover() != nil {
			saved, err = DetachedApproval{}, fmt.Errorf("%w: %w", ErrCheckpointCommit, ErrToolPanic)
		}
	}()
	next = next.Clone()
	next.Revision = current.Revision + 1
	if err := next.Validate(); err != nil {
		return DetachedApproval{}, err
	}
	if err := store.Commit(ctx, current.Revision, next.Clone()); err != nil {
		if !errors.Is(err, ErrCheckpointCommit) {
			err = fmt.Errorf("%w: %w", ErrCheckpointCommit, err)
		}
		return DetachedApproval{}, err
	}
	return next, nil
}

// acquireToolGuard waits for guard ownership, honoring ctx.
func acquireToolGuard(ctx context.Context, guard *ToolGuard) (func(), error) {
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		release, changed := guard.tryAcquire()
		if release != nil {
			return release, nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// RecoverDetachedApproval applies an explicit application assertion to a
// detached approval whose outcome is unknown: a dispatched record, or a
// completed one whose result processing failed. The rules match
// Continuation.ResolveRecovery, with InvocationID set to the request ID:
//
//   - UseVerifiedResult completes the record with an already processed result
//     and the execution state the application verified.
//   - ReplayInvocation (with SafeReplay) and ConfirmNotExecuted return the
//     record to pending, keeping its attempt count, and add its command to
//     RetiredCommandIDs. Resolve it again with a new CommandID to run it.
//     ConfirmNotExecuted is rejected when the record shows the handler ran.
//
// The change is saved with DetachedApprovals.Commit and the new record returned.
func (l *Loop) RecoverDetachedApproval(ctx context.Context, approval DetachedApproval, resolution ToolRecoveryResolution) (DetachedApproval, error) {
	store, err := l.detachedStore()
	if err != nil {
		return approval, err
	}
	if err := approval.Validate(); err != nil {
		return approval, err
	}
	approval = approval.Clone()
	if resolution.InvocationID != approval.Request.ID {
		return approval, fmt.Errorf("%w: recovery must name the request ID", ErrDetachedApproval)
	}
	if approval.Disposition != InvocationDispatched && !approval.ProcessingFailed {
		return approval, fmt.Errorf("%w: the approval has a known outcome", ErrDetachedApproval)
	}
	next := approval.Clone()
	call := approval.Request.Input.Call
	switch resolution.Action {
	case UseVerifiedResult:
		state := resolution.Execution.State
		switch state {
		case ToolNotStarted, ToolSucceeded, ToolFailed, ToolTimedOut, ToolCanceled:
		default:
			return approval, fmt.Errorf("%w: invalid verified execution state", ErrDetachedApproval)
		}
		if resolution.Result == nil || resolution.Result.ToolCallID != call.ID || resolution.Result.Name != call.Name {
			return approval, fmt.Errorf("%w: verified result does not match the call", ErrDetachedApproval)
		}
		result := *resolution.Result
		result.Parts = ai.CloneParts(result.Parts)
		next.Result = &result
		next.ProcessingFailed = false
		next.Disposition = InvocationCompleted
		// Provenance stays GAI's; the application asserts only the outcome.
		next.Execution.State = state
		next.Execution.Output = resolution.Execution.Output
	case ReplayInvocation, ConfirmNotExecuted:
		if resolution.Action == ReplayInvocation && !resolution.SafeReplay {
			return approval, fmt.Errorf("%w: replay requires SafeReplay", ErrDetachedApproval)
		}
		if resolution.Action == ConfirmNotExecuted && approval.Disposition == InvocationCompleted && approval.Execution.State != ToolNotStarted {
			return approval, fmt.Errorf("%w: the handler ran", ErrDetachedApproval)
		}
		next.Disposition = InvocationPlanned
		next.RetiredCommandIDs = append(next.RetiredCommandIDs, approval.CommandID)
		next.CommandID = ""
		next.Decision = nil
		next.DispatchID = ""
		next.DispatchedAt = time.Time{}
		next.Result = nil
		next.ProcessingFailed = false
		next.Execution = ToolExecution{Decision: approval.Request.Decision, ApprovalID: approval.Request.ID, State: ToolNotStarted}
	default:
		return approval, fmt.Errorf("%w: unknown recovery action", ErrDetachedApproval)
	}
	if err := ctx.Err(); err != nil {
		return approval, err
	}
	saved, err := commitDetached(ctx, store, approval, next)
	if err != nil {
		return approval, err
	}
	return saved, nil
}
