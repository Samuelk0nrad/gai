package loop

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
)

// ToolApprovalRequest is a snapshot of one pending authorization request. ID is
// a correlation token retained while a durable approval is pending. It remains
// separate from the invocation identity used for recovery and idempotency.
// Preview is set when a ToolApprovalPreparer described the request.
type ToolApprovalRequest struct {
	ID       string
	Input    ToolPolicyInput
	Decision ToolDecision
	Preview  *ToolApprovalPreview `json:",omitempty"`
}

// Clone copies the request and its mutable call arguments, extensions and preview.
func (r ToolApprovalRequest) Clone() ToolApprovalRequest {
	r.Input.Call = r.Input.Call.Clone()
	r.Preview = r.Preview.clone()
	return r
}

// ToolApprovalPreview describes an approval request for the person who
// decides it. A ToolApprovalPreparer builds it from validated arguments.
type ToolApprovalPreview struct {
	// Summary is short text for an approval card, such as "Send an email to Ana".
	Summary string `json:"summary,omitempty"`
	// Details is application-defined JSON, such as the decoded arguments to
	// show. It must be valid JSON when set.
	Details json.RawMessage `json:"details,omitempty"`
}

// clone deep-copies a preview, keeping nil.
func (p *ToolApprovalPreview) clone() *ToolApprovalPreview {
	if p == nil {
		return nil
	}
	copy := *p
	copy.Details = bytes.Clone(p.Details)
	return &copy
}

// validate rejects details that are not JSON, which no checkpoint or record
// could encode.
func (p *ToolApprovalPreview) validate() error {
	if p != nil && len(p.Details) > 0 && !json.Valid(p.Details) {
		return fmt.Errorf("%w: preview details are not valid JSON", ErrToolApproval)
	}
	return nil
}

// ToolApprovalPreparer validates a call that requires approval and describes
// it, after ToolPolicy and before the request reaches a resolver, a deferred
// checkpoint or a detached approval. It receives the request without a preview.
//
// A returned error refuses the call: the model sees it as the call's tool
// result, matching ErrToolInputInvalid, no request is created or emitted, and
// the call does not run. Return errors whose text is safe for the model, as for
// handler errors. A panic or an invalid preview terminates the run.
//
// The preparer must be concurrency-safe, honor ctx, and be pure: a deferred
// approval that pauses, or a durable run that recovers, can prepare the same
// call again.
type ToolApprovalPreparer interface {
	PrepareToolApproval(context.Context, ToolApprovalRequest) (ToolApprovalPreview, error)
}

// ToolApprovalPreparerFunc adapts a function to ToolApprovalPreparer.
type ToolApprovalPreparerFunc func(context.Context, ToolApprovalRequest) (ToolApprovalPreview, error)

// PrepareToolApproval calls the adapter.
func (f ToolApprovalPreparerFunc) PrepareToolApproval(ctx context.Context, request ToolApprovalRequest) (ToolApprovalPreview, error) {
	return f(ctx, request)
}

// approvalInvalidCode marks a call whose preparer rejected its input.
const approvalInvalidCode = "approval_invalid_input"

// prepareApproval runs the configured preparer for a new request. It sets the
// request's preview, or refuses the task and reports false when the preparer
// rejected the input. An error terminates the batch.
func (l *Loop) prepareApproval(ctx context.Context, task *scheduledTool, request *ToolApprovalRequest) (bool, error) {
	if l.ToolApprovalPreparer == nil {
		return true, nil
	}
	preview, invalid, err := runApprovalPreparer(ctx, l.ToolApprovalPreparer, *request)
	if err != nil {
		return false, err
	}
	if invalid != nil {
		task.execution.Approval = ToolDecision{Action: ToolDeny, Code: approvalInvalidCode, Reason: invalid.Error()}
		task.result = &ToolResult{Err: invalid}
		return false, nil
	}
	request.Preview = preview
	return true, nil
}

// runApprovalPreparer calls the preparer with an isolated request. invalid is
// the model-visible refusal; err terminates the batch.
func runApprovalPreparer(ctx context.Context, preparer ToolApprovalPreparer, request ToolApprovalRequest) (preview *ToolApprovalPreview, invalid error, err error) {
	defer func() {
		if recover() != nil {
			preview, invalid, err = nil, nil, ErrToolPanic
		}
	}()
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	request = request.Clone()
	request.Preview = nil
	value, prepErr := preparer.PrepareToolApproval(ctx, request)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, nil, ctxErr
	}
	if prepErr != nil {
		return nil, fmt.Errorf("%w: %w", ErrToolInputInvalid, prepErr), nil
	}
	if value.Summary == "" && len(value.Details) == 0 {
		return nil, nil, nil
	}
	preview = (&value).clone()
	if err := preview.validate(); err != nil {
		return nil, nil, err
	}
	return preview, nil, nil
}

// ToolApprovalDecision must echo the exact request ID, for approval and denial.
// Reason must be safe to expose in events and model-visible refusal results.
type ToolApprovalDecision struct {
	RequestID string
	Approved  bool
	Reason    string
}

// ToolApprovalResolver resolves approvals within a live run. Implementations
// own their UI/transport and must respect ctx. Calls are sequential within a
// batch, before any worker or guard is acquired. Shared resolvers must be safe
// for concurrent runs. This interface does not provide durable pause/resume.
type ToolApprovalResolver interface {
	ResolveToolApproval(context.Context, ToolApprovalRequest) (ToolApprovalDecision, error)
}

// ToolApprovalResolverFunc adapts a function to ToolApprovalResolver.
type ToolApprovalResolverFunc func(context.Context, ToolApprovalRequest) (ToolApprovalDecision, error)

// ResolveToolApproval calls the adapter after checking for a nil function.
func (f ToolApprovalResolverFunc) ResolveToolApproval(ctx context.Context, request ToolApprovalRequest) (ToolApprovalDecision, error) {
	if f == nil {
		return ToolApprovalDecision{}, fmt.Errorf("%w: nil resolver", ErrToolApproval)
	}
	return f(ctx, request)
}

func resolveToolApproval(ctx context.Context, resolver ToolApprovalResolver, request ToolApprovalRequest) (decision ToolApprovalDecision, err error) {
	defer func() {
		if recover() != nil {
			decision, err = ToolApprovalDecision{}, ErrToolPanic
		}
	}()
	if err := ctx.Err(); err != nil {
		return ToolApprovalDecision{}, err
	}
	decision, err = resolver.ResolveToolApproval(ctx, request.Clone())
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ToolApprovalDecision{}, ctxErr
	}
	if err != nil {
		return ToolApprovalDecision{}, fmt.Errorf("%w: %w", ErrToolApproval, err)
	}
	if decision.RequestID != request.ID {
		return ToolApprovalDecision{}, fmt.Errorf("%w: response request ID mismatch", ErrToolApproval)
	}
	return decision, nil
}

func (l *Loop) preflightToolApprovals(ctx context.Context, tasks []scheduledTool, events chan<- Event, iteration, attempt, retry int) error {
	for i := range tasks {
		task := &tasks[i]
		if err := ctx.Err(); err != nil {
			return err
		}
		if task.restored || task.execution.Decision.Action != ToolRequireApproval {
			continue
		}
		request := ToolApprovalRequest{ID: rand.Text(), Input: ToolPolicyInput{Call: task.pending.call.Clone(), Traits: task.options.Traits}, Decision: task.execution.Decision}
		if ok, err := l.prepareApproval(ctx, task, &request); err != nil || !ok {
			if err != nil {
				return err
			}
			continue
		}
		task.execution.ApprovalID = request.ID
		eventFor := func(kind EventType, err error) Event {
			return Event{Type: kind, IterationCount: iteration, AttemptID: attempt, RetryCount: retry, ToolCall: &task.pending.call, ToolApproval: &request, ToolExecution: &task.execution, Err: err}
		}
		emit := func(kind EventType) error {
			if events == nil {
				return nil
			}
			return sendEvent(ctx, events, eventFor(kind, nil))
		}
		failed := func(requested bool) {
			safeErr := ErrToolApproval
			task.execution.Approval = ToolDecision{Action: ToolDeny, Code: "approval_failed", Reason: "tool approval failed"}
			if ctx.Err() != nil {
				safeErr = ctx.Err()
				task.execution.Approval.Code = "approval_canceled"
				task.execution.Approval.Reason = "tool approval canceled"
			}
			if !requested || events == nil {
				return
			}
			event := eventFor(EventToolApprovalResolved, safeErr)
			if ctx.Err() == nil && sendEvent(ctx, events, event) == nil {
				return
			}
			// Cancellation must not wait for a consumer that has stopped reading.
			// A full buffer can omit this event and the later terminal snapshot.
			sendTerminalEvent(ctx, events, cloneToolEventPayload(event))
		}
		if err := emit(EventToolApprovalRequested); err != nil {
			failed(false)
			return err
		}
		if l.ToolApprovalResolver == nil {
			task.execution.Approval = ToolDecision{Action: ToolDeny, Code: "approval_unavailable", Reason: "tool approval resolver is not configured"}
		} else {
			decision, err := resolveToolApproval(ctx, l.ToolApprovalResolver, request)
			if err != nil {
				failed(true)
				return err
			}
			task.execution.Approval = ToolDecision{Action: ToolDeny, Code: "approval_denied", Reason: decision.Reason}
			if decision.Approved {
				task.execution.Approval.Action = ToolAllow
				task.execution.Approval.Code = "approval_granted"
				task.result = nil
			} else {
				task.result = &ToolResult{Err: decisionError(task.execution.Approval, ErrToolDenied)}
			}
		}
		if err := emit(EventToolApprovalResolved); err != nil {
			return err
		}
	}
	return nil
}
