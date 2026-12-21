package agent

import (
	"context"
	"fmt"

	"github.com/Samuelk0nrad/gai/loop"
)

// DetachedApprovalInput is one decision for a detached approval.
type DetachedApprovalInput struct {
	// CommandID is the application's idempotency key for this decision.
	// Redelivering the same command and decision returns the saved outcome.
	// Use a new one for each decision, and reuse it on redelivery: a recovery
	// that reopens the record retires its command (see
	// loop.DetachedApprovalResolution).
	CommandID string
	// Decision must echo the record's request ID.
	Decision loop.ToolApprovalDecision
	// Execution applies the same overrides as the run that requested the
	// approval, such as a per-session ToolPolicy, Tools or ToolExecution. Nil
	// uses the Definition. They are resolved and validated as for a run, so
	// the Definition and Execution must still form a valid run configuration,
	// with a model and a ToolChoice that names registered tools. Only the
	// tools, policy, ToolExecution, result processor and the model's media
	// support affect the resolution; no model request is made.
	Execution *ExecutionOverrides
}

// ResolveDetachedApproval applies a decision to a detached approval that a
// run of this agent handed off, without a model request. An approval runs the
// exact saved call once through the current registration: ToolPolicy is
// evaluated again, then the tool's guard, timeout, ToolResultProcessor, media
// policy and observability apply as in a run. The record is saved with
// Definition.DetachedApprovals.Commit at each step and returned. See
// loop.Loop.ResolveDetachedApproval for the outcomes and errors.
//
// For a record from a middleware stage (Invocation.StageID), call the method
// on that stage's agent. Observations use the record's RunID unless ctx
// already carries an observation run ID.
func (a *Agent) ResolveDetachedApproval(ctx context.Context, approval loop.DetachedApproval, input DetachedApprovalInput) (loop.DetachedApproval, error) {
	l, err := a.detachedApprovalLoop(input.Execution)
	if err != nil {
		return approval, err
	}
	return l.ResolveDetachedApproval(ctx, approval, loop.DetachedApprovalResolution{CommandID: input.CommandID, Decision: input.Decision})
}

// RecoverDetachedApproval applies an explicit application assertion to a
// detached approval whose outcome is unknown, and saves it with
// Definition.DetachedApprovals.Commit. It neither calls the model nor runs the
// tool, so it needs only that storage. See loop.Loop.RecoverDetachedApproval.
func (a *Agent) RecoverDetachedApproval(ctx context.Context, approval loop.DetachedApproval, resolution loop.ToolRecoveryResolution) (loop.DetachedApproval, error) {
	if a == nil {
		return approval, loop.ErrNilLoop
	}
	if a.def.DetachedApprovals == nil {
		return approval, fmt.Errorf("%w: Definition.DetachedApprovals is not configured", loop.ErrDetachedApproval)
	}
	l := &loop.Loop{DetachedApprovals: a.def.DetachedApprovals}
	return l.RecoverDetachedApproval(ctx, approval, resolution)
}

// detachedApprovalLoop builds a tool-only loop from the effective execution
// settings. It has no prompt and never generates.
func (a *Agent) detachedApprovalLoop(overrides *ExecutionOverrides) (*loop.Loop, error) {
	if a == nil {
		return nil, loop.ErrNilLoop
	}
	execution, err := resolveExecution(a.def, cloneExecution(overrides))
	if err != nil {
		return nil, err
	}
	if execution.detachedApprovals == nil {
		return nil, fmt.Errorf("%w: Definition.DetachedApprovals is not configured", loop.ErrDetachedApproval)
	}
	l := &loop.Loop{
		Model:               execution.model,
		Tools:               execution.tools,
		ToolExecution:       execution.toolExecution,
		ToolPolicy:          execution.toolPolicy,
		ToolResultProcessor: execution.toolResultProcessor,
		DetachedApprovals:   execution.detachedApprovals,
		ObservationSink:     a.def.ObservationSink,
		Media:               a.def.Media,
	}
	return l, nil
}

// requireDetachedApprovals fails before the ownership claim when a stage has a
// call handed off as a detached approval but the restored loop could not keep
// it detached.
func requireDetachedApprovals(stage StageCheckpoint, l *loop.Loop) error {
	if l.DetachedApprovals != nil || stage.Continuation == nil || stage.Continuation.Pending == nil {
		return nil
	}
	for _, inv := range stage.Continuation.Pending.Invocations {
		if inv.DetachedApproval != nil && inv.Disposition != loop.InvocationCompleted {
			return fmt.Errorf("%w: stage %q has a detached approval but DetachedApprovals is not configured", ErrDefinitionRevision, stage.ID)
		}
	}
	return nil
}
