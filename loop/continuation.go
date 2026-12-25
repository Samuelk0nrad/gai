package loop

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/Samuelk0nrad/gai/ai"
	"github.com/Samuelk0nrad/gai/modelinput"
)

// ContinuationVersion identifies the loop's semantic snapshot schema. A
// continuation that holds a detached approval handoff is saved as version 2,
// which library versions without detached approvals reject instead of
// dropping the handoff and running the call themselves. Validation accepts
// both versions.
const ContinuationVersion = 1

// continuationVersionDetached is the version of a continuation that has held
// a detached approval handoff. The version never goes back down, so a
// handoff that steering replaced may leave a version 2 continuation without
// one.
const continuationVersionDetached = 2

// ContinuationPhase identifies the next operation after restoring loop state.
type ContinuationPhase string

const (
	PhaseReady      ContinuationPhase = "ready"
	PhaseGenerating ContinuationPhase = "generating"
	PhaseTools      ContinuationPhase = "tools"
	PhaseDone       ContinuationPhase = "done"
)

var (
	ErrContinuation     = errors.New("invalid loop continuation")
	ErrCheckpointCommit = errors.New("checkpoint commit failed")
	ErrPaused           = errors.New("loop paused")
	ErrRecoveryRequired = errors.New("tool recovery required")
	// ErrTimeoutExhausted reports that a durable loop has used its whole
	// RetryPolicy.TotalTimeout budget of active execution time. It matches
	// context.DeadlineExceeded.
	ErrTimeoutExhausted = fmt.Errorf("%w: total timeout budget exhausted", context.DeadlineExceeded)
)

// Invocation identifies an accepted call independently of the provider call ID.
// Attempt counts physical dispatches, including explicitly authorized replays.
type Invocation struct {
	RunID        string `json:"run_id"`
	ExecutionID  string `json:"execution_id"`
	StageID      string `json:"stage_id"`
	GenerationID string `json:"generation_id"`
	InvocationID string `json:"invocation_id"`
	Attempt      int    `json:"attempt"`
}
type invocationKey struct{}

// InvocationFromContext returns durable invocation metadata for an executing handler.
func InvocationFromContext(ctx context.Context) (Invocation, bool) {
	v, ok := ctx.Value(invocationKey{}).(Invocation)
	return v, ok
}

// InvocationDisposition describes acknowledged admission and result progress.
type InvocationDisposition string

const (
	InvocationPlanned    InvocationDisposition = "planned"
	InvocationDispatched InvocationDisposition = "dispatched"
	InvocationCompleted  InvocationDisposition = "completed"
)

// InvocationRecord retains only processed output. Processing failure is distinct
// from handler failure and never makes a dispatched handler safe to repeat.
type InvocationRecord struct {
	ID               string                `json:"id"`
	Call             ai.ToolCall           `json:"call"`
	Disposition      InvocationDisposition `json:"disposition"`
	Attempt          int                   `json:"attempt"`
	Execution        ToolExecution         `json:"execution"`
	Result           *ai.ToolResult        `json:"result,omitempty"`
	ProcessingFailed bool                  `json:"processing_failed,omitempty"`
	// CanceledBySteering marks a call that a CancelUnstartedTools command
	// resolved without running it.
	CanceledBySteering bool                  `json:"canceled_by_steering,omitempty"`
	Approval           *ToolApprovalRequest  `json:"approval,omitempty"`
	ApprovalDecision   *ToolApprovalDecision `json:"approval_decision,omitempty"`
	// DetachedApproval marks a call handed off as a detached approval. Once
	// saved, the call never runs within the loop: its outcome is the
	// synthetic awaiting-approval result, and recovery submits the same
	// request again. Steering does not cancel it.
	DetachedApproval *ToolApprovalRequest `json:"detached_approval,omitempty"`
}

// Generation is semantic accepted state, not a serialized runtime Iteration.
type Generation struct {
	ID            string             `json:"id"`
	Iteration     int                `json:"iteration"`
	Attempt       int                `json:"attempt"`
	Messages      []ai.Message       `json:"messages"`
	InputMessages int                `json:"input_messages"`
	Usage         ai.Usage           `json:"usage"`
	UsageReported bool               `json:"usage_reported"`
	Invocations   []InvocationRecord `json:"invocations,omitempty"`
}

// GenerationUsage records provider-reported costs independently of acceptance.
type GenerationUsage struct {
	ID       string   `json:"id"`
	Usage    ai.Usage `json:"usage"`
	Reported bool     `json:"reported"`
}

// Continuation contains the next operation, consumed limits, exact materialized
// prompt, accepted conversation and independently committed tool outcomes.
type Continuation struct {
	Version       int                  `json:"version"`
	Phase         ContinuationPhase    `json:"phase"`
	Prompt        *modelinput.Snapshot `json:"prompt,omitempty"`
	NextIteration int                  `json:"next_iteration"`
	NextAttempt   int                  `json:"next_attempt"`
	RetryCount    int                  `json:"retry_count"`
	// Elapsed is the active execution time consumed against
	// RetryPolicy.TotalTimeout, measured up to the last acknowledged commit.
	// Time spent paused or waiting for a resume does not count.
	Elapsed               time.Duration     `json:"elapsed,omitempty"`
	RequiredToolSatisfied bool              `json:"required_tool_satisfied"`
	InputPending          bool              `json:"input_pending"`
	Generations           []Generation      `json:"generations,omitempty"`
	Pending               *Generation       `json:"pending,omitempty"`
	Usage                 []GenerationUsage `json:"usage,omitempty"`
	UsageIncomplete       bool              `json:"usage_incomplete,omitempty"`
	Steering              []ai.Message      `json:"steering,omitempty"`
	// SteeringCommands lists the IDs of the commands whose messages are
	// waiting in Steering, in the order they were accepted. A command that only
	// cancels unstarted tools adds no messages and is not listed.
	SteeringCommands []string `json:"steering_commands,omitempty"`
}

// Clone returns a deep copy that shares no mutable memory with c. Strings are
// immutable and stay shared.
func (c Continuation) Clone() Continuation {
	if c.Prompt != nil {
		prompt := c.Prompt.Clone()
		c.Prompt = &prompt
	}
	if c.Generations != nil {
		generations := make([]Generation, len(c.Generations))
		for i, g := range c.Generations {
			generations[i] = g.clone()
		}
		c.Generations = generations
	}
	if c.Pending != nil {
		pending := c.Pending.clone()
		c.Pending = &pending
	}
	c.Usage = slices.Clone(c.Usage)
	c.Steering = ai.CloneMessages(c.Steering)
	c.SteeringCommands = slices.Clone(c.SteeringCommands)
	return c
}

// detach copies the parts of the state that the loop still changes. The prompt
// and accepted generations never change once committed, so the copy shares them.
func (c Continuation) detach() Continuation {
	out := c
	out.Generations = slices.Clone(c.Generations)
	if c.Pending != nil {
		pending := c.Pending.clone()
		out.Pending = &pending
	}
	out.Usage = slices.Clone(c.Usage)
	out.Steering = ai.CloneMessages(c.Steering)
	out.SteeringCommands = slices.Clone(c.SteeringCommands)
	return out
}

// clone deep-copies one generation, including its invocation ledger.
func (g Generation) clone() Generation {
	g.Messages = ai.CloneMessages(g.Messages)
	if g.Invocations != nil {
		invocations := make([]InvocationRecord, len(g.Invocations))
		for i, inv := range g.Invocations {
			invocations[i] = cloneInvocationRecord(inv)
		}
		g.Invocations = invocations
	}
	return g
}

// cloneInvocationRecord deep-copies one invocation record.
func cloneInvocationRecord(inv InvocationRecord) InvocationRecord {
	inv.Call = inv.Call.Clone()
	if inv.Result != nil {
		result := *inv.Result
		result.Parts = ai.CloneParts(result.Parts)
		inv.Result = &result
	}
	if inv.Approval != nil {
		approval := inv.Approval.Clone()
		inv.Approval = &approval
	}
	if inv.ApprovalDecision != nil {
		decision := *inv.ApprovalDecision
		inv.ApprovalDecision = &decision
	}
	if inv.DetachedApproval != nil {
		request := inv.DetachedApproval.Clone()
		inv.DetachedApproval = &request
	}
	return inv
}

// LimitError reports a limit of l that already prevents continuing c: a
// used-up TotalTimeout budget (ErrTimeoutExhausted), no retry left for an
// attempt interrupted by a lost worker (ErrMaxRetries), or no iteration left
// for new model work (ErrMaxIterations). A finished continuation without
// steering needs nothing and reports nil. agent.Resume checks this before
// claiming a checkpoint.
func (c Continuation) LimitError(l *Loop) error {
	if c.Phase == PhaseDone && len(c.Steering) == 0 {
		return nil
	}
	p := l.RetryPolicy
	if p != nil && p.TotalTimeout > 0 && c.Elapsed >= p.TotalTimeout {
		return ErrTimeoutExhausted
	}
	// Without a retry policy no retry is allowed, as in ordinary runs, so an
	// interrupted attempt cannot be repeated.
	if c.Phase == PhaseGenerating && (p == nil || !p.hasRetryBudget(c.RetryCount)) {
		limit := 0
		if p != nil {
			limit = p.MaxRetries
		}
		return fmt.Errorf("%w: limit=%d", ErrMaxRetries, limit)
	}
	// An accepted plan still runs its tools; only new model work needs an iteration.
	if c.Pending == nil && c.NextIteration > l.MaxLoopIterations {
		return fmt.Errorf("%w: limit=%d", ErrMaxIterations, l.MaxLoopIterations)
	}
	return nil
}

// Validate checks schema, canonical messages, identities and invocation consistency.
func (c Continuation) Validate() error {
	if _, err := json.Marshal(c); err != nil {
		return ErrContinuation
	}
	return c.validate(0, true)
}

// validate checks the continuation. The first trusted generations were
// validated earlier and never change, so only their identities are checked
// again. checkPrompt is false once the frozen prompt has been validated.
func (c Continuation) validate(trusted int, checkPrompt bool) error {
	if (c.Version != ContinuationVersion && c.Version != continuationVersionDetached) || c.NextIteration < 1 || c.NextAttempt < 1 || c.RetryCount < 0 || c.Elapsed < 0 {
		return ErrContinuation
	}
	switch c.Phase {
	case PhaseReady, PhaseGenerating, PhaseTools, PhaseDone:
	default:
		return ErrContinuation
	}
	if (c.Phase == PhaseTools) != (c.Pending != nil) {
		return ErrContinuation
	}
	if c.Prompt == nil {
		return ErrContinuation
	}
	if checkPrompt {
		if err := c.Prompt.Validate(); err != nil {
			return fmt.Errorf("%w: %v", ErrContinuation, err)
		}
	}
	for _, m := range c.Steering {
		if err := m.Validate(); err != nil {
			return fmt.Errorf("%w: %v", ErrContinuation, err)
		}
	}
	if len(c.SteeringCommands) > 0 && len(c.Steering) == 0 || slices.Contains(c.SteeringCommands, "") {
		return ErrContinuation
	}
	ids := map[string]bool{}
	detached := c.Version == continuationVersionDetached
	for i, g := range c.Generations {
		if err := g.validate(ids, i >= trusted, detached); err != nil {
			return err
		}
	}
	if c.Pending != nil {
		return c.Pending.validate(ids, true, detached)
	}
	return nil
}

// raiseVersion marks a continuation whose pending calls hold a detached
// approval handoff. Handoffs are added only to Pending and saved before the
// generation is archived, so earlier generations were covered then.
func (c *Continuation) raiseVersion() {
	if c.Version != ContinuationVersion || c.Pending == nil {
		return
	}
	for _, inv := range c.Pending.Invocations {
		if inv.DetachedApproval != nil {
			c.Version = continuationVersionDetached
			return
		}
	}
}

// validate checks one generation and records its identities in ids. Without
// deep, only identity uniqueness is checked. detached permits detached
// approval handoffs.
func (g Generation) validate(ids map[string]bool, deep, detached bool) error {
	if g.ID == "" || ids[g.ID] || g.Iteration < 0 || g.Attempt < 0 || g.InputMessages < 0 || g.InputMessages > len(g.Messages) {
		return ErrContinuation
	}
	ids[g.ID] = true
	if !deep {
		for _, inv := range g.Invocations {
			if inv.ID == "" || ids[inv.ID] {
				return ErrContinuation
			}
			ids[inv.ID] = true
		}
		return nil
	}
	for _, m := range g.Messages {
		if err := m.Validate(); err != nil {
			return fmt.Errorf("%w: %v", ErrContinuation, err)
		}
	}
	var calls []ai.ToolCall
	for _, m := range g.Messages {
		calls = append(calls, m.ToolCalls()...)
	}
	if len(calls) != len(g.Invocations) {
		return ErrContinuation
	}
	for i, inv := range g.Invocations {
		if inv.ID == "" || ids[inv.ID] || inv.Attempt < 0 || !sameJSON(calls[i], inv.Call) {
			return ErrContinuation
		}
		ids[inv.ID] = true
		switch inv.Disposition {
		case InvocationPlanned:
			if inv.Result != nil || inv.ProcessingFailed || inv.CanceledBySteering {
				return ErrContinuation
			}
		case InvocationDispatched:
			if inv.Attempt < 1 || inv.Result != nil || inv.CanceledBySteering {
				return ErrContinuation
			}
		case InvocationCompleted:
			if inv.Result == nil && !inv.ProcessingFailed {
				return ErrContinuation
			}
		default:
			return ErrContinuation
		}
		if inv.Result != nil {
			if inv.Result.ToolCallID != inv.Call.ID || inv.Result.Name != inv.Call.Name {
				return ErrContinuation
			}
			if err := (ai.Message{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: inv.Result}}}).Validate(); err != nil {
				return ErrContinuation
			}
		}
		if inv.Approval != nil && (inv.Approval.ID == "" || !sameJSON(inv.Approval.Input.Call, inv.Call)) {
			return ErrContinuation
		}
		if inv.ApprovalDecision != nil && (inv.Approval == nil || inv.ApprovalDecision.RequestID != inv.Approval.ID) {
			return ErrContinuation
		}
		if marker := inv.DetachedApproval; marker != nil && (!detached || inv.Approval != nil || marker.ID == "" || marker.Decision.Action != ToolRequireApproval || !sameJSON(marker.Input.Call, inv.Call) || marker.Preview.validate() != nil) {
			return ErrContinuation
		}
		if inv.Approval != nil && inv.Approval.Preview.validate() != nil {
			return ErrContinuation
		}
	}
	return nil
}

// sameJSON compares materialized payloads without relying on Go pointer identity.
func sameJSON(a, b any) bool {
	x, e := json.Marshal(a)
	y, f := json.Marshal(b)
	return e == nil && f == nil && string(x) == string(y)
}

// ContinuationControl is the optional loop integration boundary. Commit must
// acknowledge the exact snapshot before returning nil. Applications normally use
// agent.Durability, which adds revision ownership and workflow aggregation.
// The loop invokes Commit serially. The supplied value shares the frozen prompt
// and accepted generations with the loop, so Commit must not modify it; use
// Continuation.Clone for an independent copy.
// Settlement writes retain context values but detach execution cancellation;
// Commit must enforce its own storage timeout. Admission writes remain cancelable.
type ContinuationControl struct {
	Revision                    func() uint64
	RunID, ExecutionID, StageID string
	Initial                     *Continuation
	Commit                      func(context.Context, Continuation) error
	PauseRequested              func() bool
	PauseSignal                 <-chan struct{}
	DeferredApprovals           bool
	// Steering, when set, hands the loop steering that the owner accepted and
	// saved while the loop runs. The loop calls it from its own goroutine after
	// each acknowledged commit, at each continuation boundary and before it
	// accepts a terminal tool batch, and takes ownership of the result. The
	// owner must have saved the returned state already: it adds steering the
	// loop has not taken to every snapshot that Commit receives, so the loop's
	// state matches the saved continuation once it applies the result. The
	// SteeringTake argument tells the owner when to stop accepting steering.
	Steering func(SteeringTake) Steering
	// SteeringSignal, when set, receives a value after the owner canceled
	// accepted calls through steering. A loop waiting to admit tools then takes
	// the steering at once, so a canceled call does not wait for a guard.
	SteeringSignal <-chan struct{}
}

// SteeringTake tells a ContinuationControl owner whether the loop could
// still apply steering that the owner accepts after this take.
type SteeringTake uint8

const (
	// SteeringOpen means the loop can still apply later steering.
	SteeringOpen SteeringTake = iota
	// SteeringLast means the loop applies the returned steering before its
	// last allowed model request, or has no model request left. It could not
	// apply later steering, so the owner stops accepting steering.
	SteeringLast
	// SteeringFinishing means the loop is about to run a terminal tool batch,
	// which ends it unless steering is waiting or cancels one of its calls.
	// When no steering is waiting, including a pending cancellation, the owner
	// stops accepting steering; otherwise the loop continues after the batch.
	SteeringFinishing
)

// SteeringDetail identifies the steering commands of a steering event.
type SteeringDetail struct {
	// Commands lists command IDs in the order they were accepted.
	Commands []string
}

// Steering is input that a ContinuationControl owner accepted for a running
// loop. The loop appends Messages and Commands to its continuation and applies
// them at the next continuation boundary. Canceled holds the owner's saved
// version of accepted calls it resolved as canceled by steering; the loop
// replaces its own records with them and never runs those calls.
type Steering struct {
	Messages []ai.Message
	Commands []string
	Canceled []InvocationRecord
}

// RecoveryRequiredError identifies effects or processed output requiring an
// explicit application resolution before the workflow can continue.
type RecoveryRequiredError struct{ Invocations []InvocationRecord }

// Error reports the number of unresolved invocations without exposing their payloads.
func (e *RecoveryRequiredError) Error() string {
	return fmt.Sprintf("%v: %d unresolved invocation(s)", ErrRecoveryRequired, len(e.Invocations))
}

// Unwrap allows errors.Is to identify a recovery-required outcome.
func (e *RecoveryRequiredError) Unwrap() error { return ErrRecoveryRequired }

// ToolRecoveryAction selects the application's assertion about an uncertain call.
type ToolRecoveryAction string

const (
	UseVerifiedResult  ToolRecoveryAction = "use_verified_result"
	ReplayInvocation   ToolRecoveryAction = "replay"
	ConfirmNotExecuted ToolRecoveryAction = "not_executed"
)

// ToolRecoveryResolution is an explicit application assertion. Replay requires
// SafeReplay, never merely the descriptive ToolTraits.Idempotent flag. Result is
// already processed/redacted canonical output verified by the application.
type ToolRecoveryResolution struct {
	InvocationID string             `json:"invocation_id"`
	Action       ToolRecoveryAction `json:"action"`
	SafeReplay   bool               `json:"safe_replay,omitempty"`
	Result       *ai.ToolResult     `json:"result,omitempty"`
	Execution    ToolExecution      `json:"execution"`
}

// ResolveRecovery applies explicit resolutions to uncertain invocations only.
// For an invocation handed off as a detached approval, UseVerifiedResult
// requires ToolNotStarted and keeps the handoff's approval fields.
func (c *Continuation) ResolveRecovery(resolutions []ToolRecoveryResolution) error {
	seen := map[string]bool{}
	for _, resolution := range resolutions {
		if seen[resolution.InvocationID] {
			return ErrContinuation
		}
		seen[resolution.InvocationID] = true
		index := -1
		if c.Pending != nil {
			index = slices.IndexFunc(c.Pending.Invocations, func(v InvocationRecord) bool { return v.ID == resolution.InvocationID })
		}
		if index < 0 {
			return ErrContinuation
		}
		inv := &c.Pending.Invocations[index]
		if inv.Disposition != InvocationDispatched && !(inv.Disposition == InvocationCompleted && inv.ProcessingFailed) {
			return ErrContinuation
		}
		switch resolution.Action {
		case UseVerifiedResult:
			if resolution.Result == nil || resolution.Result.ToolCallID != inv.Call.ID || resolution.Result.Name != inv.Call.Name || resolution.Execution.State == ToolRunning || resolution.Execution.State == "" {
				return ErrContinuation
			}
			switch resolution.Execution.State {
			case ToolNotStarted, ToolSucceeded, ToolFailed, ToolTimedOut, ToolCanceled:
			default:
				return ErrContinuation
			}
			if err := (ai.Message{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: resolution.Result}}}).Validate(); err != nil {
				return fmt.Errorf("%w: %w", ErrContinuation, err)
			}
			execution := resolution.Execution
			if marker := inv.DetachedApproval; marker != nil {
				// A handed-off call never runs within the run, and its
				// result stays the synthetic handoff, whatever recovery
				// supplies for the execution's provenance.
				if execution.State != ToolNotStarted {
					return ErrContinuation
				}
				execution.Decision = marker.Decision
				execution.ApprovalID = marker.ID
				execution.Approval = ToolDecision{Action: ToolRequireApproval, Code: approvalDetachedCode}
			}
			// The checkpoint owns its copy; the caller may reuse its value.
			result := *resolution.Result
			result.Parts = ai.CloneParts(result.Parts)
			inv.Result = &result
			inv.Execution = execution
			inv.ProcessingFailed = false
			inv.Disposition = InvocationCompleted
		case ReplayInvocation, ConfirmNotExecuted:
			if resolution.Action == ReplayInvocation && !resolution.SafeReplay {
				return ErrContinuation
			}
			// A saved handler outcome proves the handler ran, for example when only
			// result processing failed. Only an explicit safe replay may repeat it.
			if resolution.Action == ConfirmNotExecuted && inv.Disposition == InvocationCompleted && inv.Execution.State != ToolNotStarted {
				return ErrContinuation
			}
			inv.Disposition = InvocationPlanned
			inv.Result = nil
			inv.ProcessingFailed = false
			inv.Execution = ToolExecution{State: ToolNotStarted}
		default:
			return ErrContinuation
		}
	}
	var unknown []InvocationRecord
	if c.Pending != nil {
		for _, inv := range c.Pending.Invocations {
			if inv.Disposition == InvocationDispatched || inv.ProcessingFailed {
				unknown = append(unknown, inv)
			}
		}
	}
	if len(unknown) > 0 {
		return &RecoveryRequiredError{Invocations: unknown}
	}
	return nil
}

// ApplyApprovals binds decisions to saved requests and rejects conflicting decisions.
func (c *Continuation) ApplyApprovals(decisions []ToolApprovalDecision) error {
	seen := map[string]bool{}
	for _, decision := range decisions {
		if seen[decision.RequestID] {
			return ErrContinuation
		}
		seen[decision.RequestID] = true
		found := false
		if c.Pending != nil {
			for i := range c.Pending.Invocations {
				inv := &c.Pending.Invocations[i]
				if inv.Approval != nil && inv.Approval.ID == decision.RequestID {
					if inv.ApprovalDecision != nil && !sameJSON(*inv.ApprovalDecision, decision) {
						return ErrContinuation
					}
					d := decision
					inv.ApprovalDecision = &d
					found = true
				}
			}
		}
		if !found {
			return ErrContinuation
		}
	}
	return nil
}

// CancelUnstarted resolves only calls whose dispatch was never authorized.
func (c *Continuation) CancelUnstarted() error {
	if c.Pending == nil {
		return nil
	}
	for i := range c.Pending.Invocations {
		inv := &c.Pending.Invocations[i]
		if inv.Disposition == InvocationDispatched || inv.ProcessingFailed {
			return &RecoveryRequiredError{Invocations: []InvocationRecord{*inv}}
		}
	}
	c.CancelPlanned()
	return nil
}

// CancelPlanned resolves every planned call of the pending plan as canceled by
// steering and returns the changed records. Unlike CancelUnstarted it leaves
// dispatched calls alone, because in a running loop they are in progress rather
// than uncertain. A call handed off as a detached approval is not canceled
// either: its approval request already exists, so its outcome is fixed. It
// changes the pending invocation records in place, so the caller must own them.
func (c *Continuation) CancelPlanned() []InvocationRecord {
	if c.Pending == nil {
		return nil
	}
	var canceled []InvocationRecord
	for i := range c.Pending.Invocations {
		inv := &c.Pending.Invocations[i]
		if inv.Disposition != InvocationPlanned || inv.DetachedApproval != nil {
			continue
		}
		inv.Disposition = InvocationCompleted
		inv.CanceledBySteering = true
		inv.Execution = ToolExecution{State: ToolNotStarted, Output: ToolOutputAccepted, Decision: ToolDecision{Action: ToolDeny, Code: "steering_canceled"}}
		inv.Result = &ai.ToolResult{ToolCallID: inv.Call.ID, Name: inv.Call.Name, Parts: ai.TextParts("Not executed: canceled by steering."), IsError: true}
		canceled = append(canceled, *inv)
	}
	return canceled
}

// Iterations reconstructs accepted semantic history without pending invocations.
func (c Continuation) Iterations() []Iteration {
	result := make([]Iteration, len(c.Generations))
	for i, g := range c.Generations {
		result[i] = g.iteration()
	}
	return result
}

// iteration restores canonical messages and processed tool diagnostics.
func (g Generation) iteration() Iteration {
	it := Iteration{Count: g.Iteration, Conversation: ai.CloneMessages(g.Messages), inputMessages: g.InputMessages, Usage: g.Usage, UsageReported: g.UsageReported}
	for _, inv := range g.Invocations {
		call := inv.Call.Clone()
		it.Parts = append(it.Parts, IterationPart{Type: IterationTypeToolCall, ToolReq: &call, ToolResp: restoredResult(inv.Result), ToolExecution: cloneToolExecution(&inv.Execution)})
	}
	return it
}

// restoredResult adapts canonical processed output to live execution diagnostics.
func restoredResult(r *ai.ToolResult) *ToolResult {
	if r == nil {
		return nil
	}
	v := &ToolResult{Text: r.Text()}
	if r.IsError {
		v.Err = errors.New(r.Text())
		return v
	}
	for _, part := range r.Parts {
		if part.Media != nil {
			v.Media = append(v.Media, *part.Media)
		}
	}
	v.Media = cloneMedia(v.Media)
	return v
}

// generationFromIteration snapshots accepted semantic state without runtime diagnostics.
func generationFromIteration(id string, attempt int, it Iteration) Generation {
	return Generation{ID: id, Iteration: it.Count, Attempt: attempt, Messages: ai.CloneMessages(it.Conversation), InputMessages: it.inputMessages, Usage: it.Usage, UsageReported: it.UsageReported}
}

type durableLoop struct {
	control      *ContinuationControl
	state        Continuation
	generationID string
	failed       error
	events       chan<- Event
	// started and baseElapsed measure active execution time for this handle.
	started     time.Time
	baseElapsed time.Duration
	// validated counts accepted generations that were already validated.
	validated       int
	promptValidated bool
	// commits counts checkpoints acknowledged by Commit for this handle.
	commits int
}

// commit acknowledges progress using the live execution context before new work.
func (d *durableLoop) commit(ctx context.Context) error {
	return d.commitWithContexts(ctx, ctx)
}

// commitSettled saves known outcomes after cancellation without detaching event
// delivery. The application still owns storage timeouts and ownership fencing.
func (d *durableLoop) commitSettled(ctx context.Context) error {
	return d.commitWithContexts(context.WithoutCancel(ctx), ctx)
}

// commitWithContexts keeps storage acknowledgement distinct from live delivery.
func (d *durableLoop) commitWithContexts(storageCtx, eventCtx context.Context) error {
	if d.failed != nil {
		return d.failed
	}
	d.state.Elapsed = d.baseElapsed + time.Since(d.started)
	d.state.raiseVersion()
	if err := d.state.validate(d.validated, !d.promptValidated); err != nil {
		return err
	}
	if err := d.control.Commit(storageCtx, d.state.detach()); err != nil {
		if !errors.Is(err, ErrCheckpointCommit) {
			err = fmt.Errorf("%w: %w", ErrCheckpointCommit, err)
		}
		// A write that failed only because the execution was canceled does not
		// prove storage is broken. Settlement writes, which ignore cancellation,
		// may still save known outcomes; a write that did land makes their
		// compare-and-swap fail instead.
		if storageCtx.Err() == nil {
			d.failed = err
		}
		return err
	}
	d.commits++
	d.validated = len(d.state.Generations)
	d.promptValidated = true
	// Steering accepted before this commit was saved with it, so the loop takes
	// it now, before anything else changes its state.
	d.takeSteering(SteeringOpen)
	if d.events != nil {
		event := Event{Type: EventCheckpointCommitted}
		if d.control.Revision != nil {
			event.CheckpointRevision = d.control.Revision()
		}
		err := sendEvent(eventCtx, d.events, event)
		if eventCtx.Err() != nil && errors.Is(err, eventCtx.Err()) && storageCtx.Err() == nil {
			// Storage acknowledged settlement; a canceled consumer does not undo it.
			return nil
		}
		return err
	}
	return nil
}

// pausing checks the cooperative pause request without acknowledging suspension.
func (d *durableLoop) pausing() bool {
	return d != nil && d.control.PauseRequested != nil && d.control.PauseRequested()
}

// identity separates physical execution identity from the logical run and generation.
func (d *durableLoop) identity() Invocation {
	return Invocation{RunID: d.control.RunID, ExecutionID: d.control.ExecutionID, StageID: d.control.StageID, GenerationID: d.generationID}
}

// newIdentity allocates an identity that is persisted before it can authorize work.
func newIdentity() string { return rand.Text() }
