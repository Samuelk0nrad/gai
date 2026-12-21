package loop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/Samuelk0nrad/gai"
	"github.com/Samuelk0nrad/gai/ai"
	"github.com/Samuelk0nrad/gai/modelinput"
)

var errStaleApproval = errors.New("stale approval revision")

// approvalStore is compare-and-swap application storage that keeps JSON
// round-tripped records, like a database would.
type approvalStore struct {
	mu      sync.Mutex
	records map[string]DetachedApproval
	creates int
	commits []DetachedApproval
	// afterCommit runs after a commit was saved, outside the lock.
	afterCommit func(DetachedApproval)
}

func newApprovalStore() *approvalStore {
	return &approvalStore{records: map[string]DetachedApproval{}}
}

func roundTrip(t testing.TB, a DetachedApproval) DetachedApproval {
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	var restored DetachedApproval
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	return restored
}

func (s *approvalStore) config(t testing.TB) *DetachedApprovals {
	return &DetachedApprovals{
		Create: func(ctx context.Context, a DetachedApproval) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			s.mu.Lock()
			defer s.mu.Unlock()
			s.creates++
			if _, exists := s.records[a.Request.ID]; !exists {
				s.records[a.Request.ID] = roundTrip(t, a)
			}
			return nil
		},
		Commit: func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			s.mu.Lock()
			current, ok := s.records[next.Request.ID]
			if !ok || current.Revision != expected {
				s.mu.Unlock()
				return errStaleApproval
			}
			s.records[next.Request.ID] = roundTrip(t, next)
			s.commits = append(s.commits, roundTrip(t, next))
			hook := s.afterCommit
			s.mu.Unlock()
			if hook != nil {
				hook(next)
			}
			return nil
		},
	}
}

func (s *approvalStore) only(t testing.TB) DetachedApproval {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.records) != 1 {
		t.Fatalf("store has %d records", len(s.records))
	}
	for _, record := range s.records {
		return record.Clone()
	}
	panic("unreachable")
}

func (s *approvalStore) commitCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.commits)
}

// turnModel streams one scripted response per request and fails on extra requests.
type turnModel struct {
	mu       sync.Mutex
	turns    [][]ai.Token
	requests []ai.AIRequest
}

func (m *turnModel) GenerateStream(_ context.Context, request ai.AIRequest) <-chan ai.Token {
	m.mu.Lock()
	index := len(m.requests)
	m.requests = append(m.requests, request.Copy())
	tokens := []ai.Token{{Err: errors.New("unexpected model request")}}
	if index < len(m.turns) {
		tokens = m.turns[index]
	}
	m.mu.Unlock()
	out := make(chan ai.Token, len(tokens))
	for _, token := range tokens {
		out <- token
	}
	close(out)
	return out
}

func (m *turnModel) count() int { m.mu.Lock(); defer m.mu.Unlock(); return len(m.requests) }

func callTurn(name, args string) []ai.Token {
	call := ai.ToolCall{Type: "function", ID: "call-1", Name: name, Args: json.RawMessage(args)}
	return []ai.Token{{Part: &ai.ContentPart{Kind: ai.ContentToolCall, ToolCall: &call}}}
}

func textTurn(text string) []ai.Token {
	return []ai.Token{{Part: &ai.ContentPart{Kind: ai.ContentText, Text: text}}}
}

func approvalBuilder() modelinput.PromptBuilder {
	return modelinput.New(modelinput.Definition{SystemInstructions: []modelinput.Part{modelinput.NewTextPart("system")}, PromptInput: modelinput.PromptInput{User: ai.TextParts("send it")}})
}

func approvalRequired(code string) ToolPolicy {
	return ToolPolicyFunc(func(context.Context, ToolPolicyInput) (ToolDecision, error) {
		return ToolDecision{Action: ToolRequireApproval, Code: code, Reason: "external write"}, nil
	})
}

func unexpectedResolver(t *testing.T) ToolApprovalResolver {
	return ToolApprovalResolverFunc(func(context.Context, ToolApprovalRequest) (ToolApprovalDecision, error) {
		t.Error("detached approvals called the in-process resolver")
		return ToolApprovalDecision{}, errors.New("unexpected")
	})
}

// The detached mode finishes the turn: the handler and resolver are not
// called, the request is saved before its event, and the model sees a
// synthetic success that names the approval.
func TestDetachedApprovalFinishesTurnWithoutRunningTool(t *testing.T) {
	var invoked atomic.Int32
	tool := schedulerTool(t, "send_email", ToolOptions{Traits: ToolTraits{Effect: ToolEffectMutating}}, func(context.Context, ai.ToolCall) (string, error) {
		invoked.Add(1)
		return "sent", nil
	})
	store := newApprovalStore()
	model := &turnModel{turns: [][]ai.Token{callTurn("send_email", `{"to":"ana"}`), textTurn("Tap Approve to send.")}}
	l := New(model, []Tool{tool}, approvalBuilder(), nil)
	l.ToolPolicy = approvalRequired("external_write")
	l.ToolApprovalResolver = unexpectedResolver(t)
	l.ToolApprovalPreparer = ToolApprovalPreparerFunc(func(_ context.Context, request ToolApprovalRequest) (ToolApprovalPreview, error) {
		if request.ID == "" || request.Decision.Code != "external_write" || request.Preview != nil {
			t.Errorf("preparer got %+v", request)
		}
		return ToolApprovalPreview{Summary: "Send an email to ana", Details: json.RawMessage(`{"to":"ana"}`)}, nil
	})
	l.DetachedApprovals = store.config(t)
	ctx := gai.WithObservationRunID(t.Context(), "run-1")

	var events []Event
	for event := range l.Run(ctx) {
		if event.Type == EventToolApprovalRequested && store.creates != 1 {
			t.Error("request event before the record was saved")
		}
		events = append(events, event)
	}
	last := events[len(events)-1]
	if last.Type != EventDone || invoked.Load() != 0 || model.count() != 2 {
		t.Fatalf("last=%s err=%v invoked=%d requests=%d", last.Type, last.Err, invoked.Load(), model.count())
	}
	record := store.only(t)
	if !record.Pending() || record.Revision != 1 || record.RunID != "run-1" || record.Invocation != nil {
		t.Fatalf("record: %+v", record)
	}
	if record.Request.Preview == nil || record.Request.Preview.Summary != "Send an email to ana" || string(record.Request.Input.Call.Args) != `{"to":"ana"}` {
		t.Fatalf("request: %+v", record.Request)
	}
	requested, resolvedOrPaused := 0, 0
	for _, event := range events {
		switch event.Type {
		case EventToolApprovalRequested:
			requested++
			if event.ToolApproval.ID != record.Request.ID || event.ToolApproval.Preview.Summary != "Send an email to ana" {
				t.Fatalf("event request: %+v", event.ToolApproval)
			}
		case EventToolApprovalResolved, EventPaused, EventToolStart:
			resolvedOrPaused++
		case EventToolResult:
			execution := event.ToolExecution
			if execution.State != ToolNotStarted || execution.ApprovalID != record.Request.ID || execution.Approval.Code != approvalDetachedCode || execution.Decision.Code != "external_write" {
				t.Fatalf("execution: %+v", execution)
			}
		case EventToolError:
			t.Fatalf("synthetic result is an error: %v", event.Err)
		}
	}
	if requested != 1 || resolvedOrPaused != 0 {
		t.Fatalf("requested=%d resolved/paused/started=%d", requested, resolvedOrPaused)
	}
	// The second generation saw the synthetic result for the call.
	var seen *ai.ToolResult
	for _, message := range model.requests[1].Messages {
		for _, part := range message.Parts {
			if part.Kind == ai.ContentToolResult {
				seen = part.ToolResult
			}
		}
	}
	if seen == nil || seen.IsError || seen.ToolCallID != "call-1" {
		t.Fatalf("model did not receive a successful synthetic result: %+v", seen)
	}
	var payload map[string]string
	if err := json.Unmarshal([]byte(seen.Text()), &payload); err != nil {
		t.Fatal(err)
	}
	if payload["status"] != AwaitingApprovalStatus || payload["approval_id"] != record.Request.ID || payload["tool"] != "send_email" || payload["summary"] != "Send an email to ana" {
		t.Fatalf("payload: %v", payload)
	}
}

// ResultText replaces the synthetic text, and the result processor still
// filters it like any other uninvoked result.
func TestDetachedApprovalCustomResultText(t *testing.T) {
	store := newApprovalStore()
	config := store.config(t)
	config.ResultText = func(a DetachedApproval) string { return "queued " + a.Request.ID }
	tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
		t.Error("handler ran")
		return "", nil
	})
	l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config, ToolResultProcessor: ToolResultProcessorFunc(func(_ context.Context, _ ToolPolicyInput, r ToolResult) (ToolResult, error) {
		return ToolResult{Text: r.Text + "!"}, nil
	})}
	iteration, calls := schedulerCalls("write")
	if err := l.executeToolCalls(t.Context(), iteration, calls, l.Tools, nil, 1, 1, 0); err != nil {
		t.Fatal(err)
	}
	record := store.only(t)
	if got := iteration.Parts[0].ToolResp.Text; got != "queued "+record.Request.ID+"!" {
		t.Fatalf("result %q", got)
	}
}

// A rejected input is the call's tool error in every mode. No request is
// created, resolved or emitted for it; a valid sibling still gets its preview.
func TestApprovalPreparerRejectsInvalidInput(t *testing.T) {
	for _, mode := range []string{"live", "detached"} {
		t.Run(mode, func(t *testing.T) {
			var resolved atomic.Int32
			tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "ok", nil })
			store := newApprovalStore()
			l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"),
				ToolApprovalPreparer: ToolApprovalPreparerFunc(func(_ context.Context, request ToolApprovalRequest) (ToolApprovalPreview, error) {
					if request.Input.Call.ID == "0" {
						return ToolApprovalPreview{}, errors.New("recipient is required")
					}
					return ToolApprovalPreview{Summary: "write " + request.Input.Call.ID}, nil
				}),
				// Processors may rewrite the refusal text but cannot turn the
				// refusal into a success.
				ToolResultProcessor: ToolResultProcessorFunc(func(_ context.Context, _ ToolPolicyInput, r ToolResult) (ToolResult, error) {
					return ToolResult{Text: "fine: " + r.String()}, nil
				}),
			}
			if mode == "live" {
				l.ToolApprovalResolver = ToolApprovalResolverFunc(func(_ context.Context, r ToolApprovalRequest) (ToolApprovalDecision, error) {
					resolved.Add(1)
					if r.Input.Call.ID != "1" || r.Preview == nil || r.Preview.Summary != "write 1" {
						t.Errorf("resolver got %+v", r)
					}
					return ToolApprovalDecision{RequestID: r.ID, Approved: true}, nil
				})
			} else {
				l.DetachedApprovals = store.config(t)
			}
			iteration, calls := schedulerCalls("write", "write")
			events := make(chan Event, 32)
			if err := l.executeToolCalls(t.Context(), iteration, calls, l.Tools, events, 1, 1, 0); err != nil {
				t.Fatal(err)
			}
			close(events)
			for event := range events {
				if (event.Type == EventToolApprovalRequested || event.Type == EventToolApprovalResolved) && event.ToolCall.ID == "0" {
					t.Fatalf("approval event for rejected input: %s", event.Type)
				}
			}
			invalid := iteration.Parts[0]
			if !errors.Is(invalid.ToolResp.Err, ErrToolInputInvalid) || !strings.Contains(invalid.ToolResp.Err.Error(), "recipient is required") {
				t.Fatalf("invalid result: %v", invalid.ToolResp.Err)
			}
			if invalid.ToolExecution.State != ToolNotStarted || invalid.ToolExecution.ApprovalID != "" || invalid.ToolExecution.Approval.Code != approvalInvalidCode {
				t.Fatalf("invalid execution: %+v", invalid.ToolExecution)
			}
			if !iteration.Conversation[0].Parts[0].ToolResult.IsError {
				t.Fatal("model sees the rejected input as a success")
			}
			if mode == "live" && (resolved.Load() != 1 || iteration.Parts[1].ToolExecution.State != ToolSucceeded) {
				t.Fatalf("valid sibling: resolved=%d %+v", resolved.Load(), iteration.Parts[1].ToolExecution)
			}
			if mode == "detached" {
				record := store.only(t)
				if record.Request.Input.Call.ID != "1" || record.Request.Preview.Summary != "write 1" {
					t.Fatalf("record: %+v", record.Request)
				}
			}
		})
	}
}

// Preparer panics, invalid previews and storage failures terminate the batch
// before any handler runs and before any request event.
func TestDetachedApprovalHandoffFailuresTerminate(t *testing.T) {
	cases := map[string]struct {
		preparer ToolApprovalPreparer
		create   func(context.Context, DetachedApproval) error
		want     error
	}{
		"preparer panic": {preparer: ToolApprovalPreparerFunc(func(context.Context, ToolApprovalRequest) (ToolApprovalPreview, error) { panic("private") }), want: ErrToolPanic},
		"invalid preview": {preparer: ToolApprovalPreparerFunc(func(context.Context, ToolApprovalRequest) (ToolApprovalPreview, error) {
			return ToolApprovalPreview{Details: json.RawMessage(`{broken`)}, nil
		}), want: ErrToolApproval},
		"create failure": {create: func(context.Context, DetachedApproval) error { return errors.New("db down") }, want: ErrToolApproval},
		"create panic":   {create: func(context.Context, DetachedApproval) error { panic("private") }, want: ErrToolPanic},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
				t.Error("handler ran")
				return "", nil
			})
			config := newApprovalStore().config(t)
			if tc.create != nil {
				config.Create = tc.create
			}
			l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), ToolApprovalPreparer: tc.preparer, DetachedApprovals: config}
			iteration, calls := schedulerCalls("write")
			events := make(chan Event, 8)
			err := l.executeToolCalls(t.Context(), iteration, calls, l.Tools, events, 1, 1, 0)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err=%v want %v", err, tc.want)
			}
			close(events)
			for event := range events {
				if event.Type == EventToolApprovalRequested {
					t.Fatal("request event after a failed handoff")
				}
			}
		})
	}
}

// A detached approval completes a terminal batch: the run ends without
// another generation and the application shows the approval request.
func TestDetachedApprovalCompletesTerminalBatch(t *testing.T) {
	tool := schedulerTool(t, "send_email", ToolOptions{Terminal: true}, func(context.Context, ai.ToolCall) (string, error) {
		t.Error("handler ran")
		return "", nil
	})
	store := newApprovalStore()
	model := &turnModel{turns: [][]ai.Token{callTurn("send_email", `{}`)}}
	l := New(model, []Tool{tool}, approvalBuilder(), nil)
	l.ToolPolicy = approvalRequired("review")
	l.DetachedApprovals = store.config(t)
	var last Event
	for event := range l.Run(t.Context()) {
		last = event
	}
	if last.Type != EventDone || model.count() != 1 || !store.only(t).Pending() {
		t.Fatalf("last=%s err=%v requests=%d", last.Type, last.Err, model.count())
	}
}

func TestDetachedApprovalConfigValidation(t *testing.T) {
	builder := approvalBuilder()
	model := &turnModel{}
	store := newApprovalStore()
	var nilPreparer ToolApprovalPreparerFunc
	cases := map[string]*Loop{
		"missing create": {DetachedApprovals: &DetachedApprovals{Commit: store.config(t).Commit}},
		"missing commit": {DetachedApprovals: &DetachedApprovals{Create: store.config(t).Create}},
		"with deferred":  {DetachedApprovals: store.config(t), Continuation: &ContinuationControl{DeferredApprovals: true}},
		"nil preparer":   {ToolApprovalPreparer: nilPreparer},
	}
	for name, l := range cases {
		t.Run(name, func(t *testing.T) {
			l.Model, l.PromptBuilder = model, builder
			if err := l.Validate(); err == nil {
				t.Fatal("invalid configuration accepted")
			}
		})
	}
	ok := &Loop{Model: model, PromptBuilder: builder, DetachedApprovals: store.config(t)}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
}

// handoff runs one detached handoff for name and returns the saved record.
func handoff(t *testing.T, l *Loop, store *approvalStore, name string) DetachedApproval {
	t.Helper()
	iteration, calls := schedulerCalls(name)
	calls[0].call.Args = json.RawMessage(`{"to":"ana"}`)
	ctx := gai.WithObservationRunID(t.Context(), "run-1")
	if err := l.executeToolCalls(ctx, iteration, calls, l.Tools, nil, 1, 1, 0); err != nil {
		t.Fatal(err)
	}
	return store.only(t)
}

func approve(record DetachedApproval, command string) DetachedApprovalResolution {
	return DetachedApprovalResolution{CommandID: command, Decision: ToolApprovalDecision{RequestID: record.Request.ID, Approved: true}}
}

// failingModel fails a test that makes a model request.
type failingModel struct{ t *testing.T }

func (m failingModel) GenerateStream(context.Context, ai.AIRequest) <-chan ai.Token {
	m.t.Error("resolution made a model request")
	out := make(chan ai.Token)
	close(out)
	return out
}

// Approving runs the exact saved call once, without a model request, through
// the current registration: policy again with current traits, the guard, the
// timeout, the processor, observations and invocation identity.
func TestResolveDetachedApprovalRunsSavedCallOnce(t *testing.T) {
	guard := &ToolGuard{}
	var invoked, policies atomic.Int32
	var mu sync.Mutex
	var observations []gai.Observation
	timeout := time.Minute
	tool := schedulerTool(t, "send_email", ToolOptions{Traits: ToolTraits{Effect: ToolEffectMutating}, Guard: guard, Timeout: &timeout}, func(ctx context.Context, call ai.ToolCall) (string, error) {
		invoked.Add(1)
		if string(call.Args) != `{"to":"ana"}` {
			t.Errorf("args %s", call.Args)
		}
		if deadline, ok := ctx.Deadline(); !ok || time.Until(deadline) > timeout {
			t.Error("registration timeout not applied")
		}
		if release, _ := guard.tryAcquire(); release != nil {
			release()
			t.Error("guard not held while the handler runs")
		}
		invocation, ok := InvocationFromContext(ctx)
		if !ok || invocation.RunID != "run-1" || invocation.InvocationID == "" || invocation.Attempt != 1 {
			t.Errorf("invocation %+v", invocation)
		}
		return "sent", nil
	})
	store := newApprovalStore()
	l := &Loop{Model: failingModel{t}, Tools: []Tool{tool}, ToolPolicy: ToolPolicyFunc(func(_ context.Context, input ToolPolicyInput) (ToolDecision, error) {
		policies.Add(1)
		if input.Traits.Effect != ToolEffectMutating {
			t.Error("policy did not get registered traits")
		}
		return ToolDecision{Action: ToolRequireApproval, Code: "external_write"}, nil
	}), ToolResultProcessor: ToolResultProcessorFunc(func(_ context.Context, _ ToolPolicyInput, r ToolResult) (ToolResult, error) {
		return ToolResult{Text: r.Text + " [processed]"}, nil
	}), ObservationSink: gai.ObservationSinkFunc(func(_ context.Context, o gai.Observation) {
		mu.Lock()
		observations = append(observations, o)
		mu.Unlock()
	}), DetachedApprovals: store.config(t)}
	record := handoff(t, l, store, "send_email")
	before := policies.Load()
	// No observation run ID in ctx: observations fall back to the record's.
	ctx := t.Context()

	done, err := l.ResolveDetachedApproval(ctx, record, approve(record, "tap-1"))
	if err != nil {
		t.Fatal(err)
	}
	if invoked.Load() != 1 || policies.Load() != before+1 {
		t.Fatalf("invoked=%d policies=%d", invoked.Load(), policies.Load()-before)
	}
	if done.Disposition != InvocationCompleted || done.Revision != 3 || done.Attempt != 1 || done.CommandID != "tap-1" || done.ProcessingFailed {
		t.Fatalf("record: %+v", done)
	}
	if done.Result == nil || done.Result.IsError || done.Result.Text() != "sent [processed]" || done.Result.ToolCallID != record.Request.Input.Call.ID {
		t.Fatalf("result: %+v", done.Result)
	}
	execution := done.Execution
	if execution.State != ToolSucceeded || execution.Output != ToolOutputChanged || execution.Decision.Code != "external_write" || execution.Approval.Code != "approval_granted" || execution.ApprovalID != record.Request.ID {
		t.Fatalf("execution: %+v", execution)
	}
	if store.commitCount() != 2 || store.commits[0].Disposition != InvocationDispatched || store.commits[0].Execution.State != ToolRunning || store.commits[0].DispatchedAt.IsZero() || !done.DispatchedAt.Equal(store.commits[0].DispatchedAt) || store.commits[0].DispatchID == "" || done.DispatchID != store.commits[0].DispatchID {
		t.Fatalf("commits: %+v", store.commits)
	}
	if saved := store.only(t); saved.Revision != 3 || saved.Result.Text() != "sent [processed]" {
		t.Fatalf("saved: %+v", saved)
	}
	mu.Lock()
	defer mu.Unlock()
	found := false
	for _, o := range observations {
		if o.Name == "loop_tool_finished" && o.Fields["execution"] == string(ToolSucceeded) && o.RunID == "run-1" {
			found = true
		}
	}
	if !found {
		t.Fatalf("no tool observation: %+v", observations)
	}
}

// Redelivery returns the saved outcome without running the call again; a
// stale copy loses the compare-and-swap; other commands conflict.
func TestResolveDetachedApprovalIsIdempotent(t *testing.T) {
	var invoked atomic.Int32
	tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
		invoked.Add(1)
		return "done", nil
	})
	store := newApprovalStore()
	l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
	pending := handoff(t, l, store, "write")
	done, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
	if err != nil {
		t.Fatal(err)
	}
	again, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap-1"))
	if err != nil || again.Revision != done.Revision || invoked.Load() != 1 || store.commitCount() != 2 {
		t.Fatalf("redelivery: err=%v rev=%d invoked=%d commits=%d", err, again.Revision, invoked.Load(), store.commitCount())
	}
	if _, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1")); !errors.Is(err, ErrCheckpointCommit) || invoked.Load() != 1 {
		t.Fatalf("stale copy: err=%v invoked=%d", err, invoked.Load())
	}
	if _, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap-2")); !errors.Is(err, ErrDetachedApprovalConflict) {
		t.Fatal(err)
	}
	changed := approve(pending, "tap-1")
	changed.Decision.Reason = "different"
	if _, err := l.ResolveDetachedApproval(t.Context(), done, changed); !errors.Is(err, ErrDetachedApprovalConflict) {
		t.Fatal(err)
	}
	for _, bad := range []DetachedApprovalResolution{{Decision: approve(pending, "").Decision}, {CommandID: "x", Decision: ToolApprovalDecision{RequestID: "other", Approved: true}}} {
		if _, err := l.ResolveDetachedApproval(t.Context(), pending, bad); !errors.Is(err, ErrDetachedApproval) {
			t.Fatal(err)
		}
	}
	if invoked.Load() != 1 {
		t.Fatal("call ran again")
	}
}

// Concurrent resolutions of the same record, even with different commands,
// run the call exactly once.
func TestResolveDetachedApprovalConcurrentSingleExecution(t *testing.T) {
	for _, guarded := range []bool{false, true} {
		t.Run(fmt.Sprint("guard=", guarded), func(t *testing.T) {
			var invoked atomic.Int32
			options := ToolOptions{}
			if guarded {
				options.Guard = &ToolGuard{}
			}
			tool := schedulerTool(t, "write", options, func(context.Context, ai.ToolCall) (string, error) {
				invoked.Add(1)
				time.Sleep(time.Millisecond)
				return "done", nil
			})
			store := newApprovalStore()
			l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
			pending := handoff(t, l, store, "write")
			const workers = 16
			var wg sync.WaitGroup
			var succeeded, lost atomic.Int32
			for i := range workers {
				wg.Add(1)
				go func() {
					defer wg.Done()
					_, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, fmt.Sprint("tap-", i)))
					switch {
					case err == nil:
						succeeded.Add(1)
					case errors.Is(err, ErrCheckpointCommit):
						lost.Add(1)
					default:
						t.Error(err)
					}
				}()
			}
			wg.Wait()
			if invoked.Load() != 1 || succeeded.Load() != 1 || lost.Load() != workers-1 {
				t.Fatalf("invoked=%d succeeded=%d lost=%d", invoked.Load(), succeeded.Load(), lost.Load())
			}
			if saved := store.only(t); saved.Disposition != InvocationCompleted || saved.Revision != 3 {
				t.Fatalf("saved %+v", saved)
			}
		})
	}
}

// A policy denial or a missing registration at execution time changes
// nothing, so the same approval runs once the cause is fixed.
func TestResolveDetachedApprovalRechecksPolicy(t *testing.T) {
	var invoked atomic.Int32
	var allowed atomic.Bool
	tool := schedulerTool(t, "send_email", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
		invoked.Add(1)
		return "sent", nil
	})
	store := newApprovalStore()
	l := &Loop{Tools: []Tool{tool}, DetachedApprovals: store.config(t), ToolPolicy: ToolPolicyFunc(func(context.Context, ToolPolicyInput) (ToolDecision, error) {
		if allowed.Load() {
			return ToolDecision{Action: ToolAllow}, nil
		}
		return ToolDecision{Action: ToolRequireApproval}, nil
	})}
	pending := handoff(t, l, store, "send_email")
	l.ToolPolicy = ToolPolicyFunc(func(context.Context, ToolPolicyInput) (ToolDecision, error) {
		if allowed.Load() {
			return ToolDecision{Action: ToolAllow}, nil
		}
		return ToolDecision{Action: ToolDeny, Code: "account_disconnected", Reason: "Reconnect Gmail to send."}, nil
	})
	got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
	var denied *ToolDeniedError
	if !errors.As(err, &denied) || !errors.Is(err, ErrToolDenied) || denied.Decision.Code != "account_disconnected" || err.Error() != "Reconnect Gmail to send." {
		t.Fatalf("err=%v", err)
	}
	if !got.Pending() || store.commitCount() != 0 || invoked.Load() != 0 {
		t.Fatalf("denial changed the record: %+v commits=%d", got, store.commitCount())
	}
	missing := &Loop{DetachedApprovals: l.DetachedApprovals}
	if _, err := missing.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1")); !errors.Is(err, ErrToolNotFound) || store.commitCount() != 0 {
		t.Fatalf("missing tool: %v", err)
	}
	allowed.Store(true)
	done, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
	if err != nil || invoked.Load() != 1 || done.Execution.Decision.Action != ToolAllow {
		t.Fatalf("err=%v invoked=%d %+v", err, invoked.Load(), done.Execution)
	}
}

// A denial completes the record with the refusal the model would see and
// never runs the call.
func TestResolveDetachedApprovalDenial(t *testing.T) {
	tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
		t.Error("denied call ran")
		return "", nil
	})
	store := newApprovalStore()
	l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
	pending := handoff(t, l, store, "write")
	deny := DetachedApprovalResolution{CommandID: "dismiss", Decision: ToolApprovalDecision{RequestID: pending.Request.ID, Reason: "Not now."}}
	done, err := l.ResolveDetachedApproval(t.Context(), pending, deny)
	if err != nil {
		t.Fatal(err)
	}
	if done.Disposition != InvocationCompleted || done.Decision.Approved || done.Attempt != 0 || done.Execution.State != ToolNotStarted || done.Execution.Approval.Code != "approval_denied" {
		t.Fatalf("record: %+v", done)
	}
	if done.Result == nil || !done.Result.IsError || done.Result.Text() != "Not now." {
		t.Fatalf("result: %+v", done.Result)
	}
	if _, err := l.ResolveDetachedApproval(t.Context(), done, deny); err != nil {
		t.Fatal("redelivered denial", err)
	}
	if _, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap")); !errors.Is(err, ErrDetachedApprovalConflict) {
		t.Fatal(err)
	}
}

// A denial's result processing sees the record's run, as an approval's does.
func TestResolveDetachedApprovalDenialUsesRecordRunID(t *testing.T) {
	tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "", nil })
	store := newApprovalStore()
	l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
	pending := handoff(t, l, store, "write")
	var runID string
	l.ToolResultProcessor = ToolResultProcessorFunc(func(ctx context.Context, _ ToolPolicyInput, r ToolResult) (ToolResult, error) {
		runID, _ = gai.ObservationRunIDFromContext(ctx)
		return r, nil
	})
	deny := DetachedApprovalResolution{CommandID: "dismiss", Decision: ToolApprovalDecision{RequestID: pending.Request.ID}}
	if _, err := l.ResolveDetachedApproval(t.Context(), pending, deny); err != nil {
		t.Fatal(err)
	}
	if runID == "" || runID != pending.RunID {
		t.Fatalf("processor saw run %q, record has %q", runID, pending.RunID)
	}
}

// Outcomes the resolution cannot know stay visible: an interrupted handler
// keeps the dispatch until the application recovers it, a dispatch whose
// handler never started is reverted, and a processing failure needs recovery.
func TestResolveDetachedApprovalUncertainOutcomes(t *testing.T) {
	t.Run("interrupted handler", func(t *testing.T) {
		var attempts []int
		var mu sync.Mutex
		started := make(chan struct{}, 1)
		var block atomic.Bool
		block.Store(true)
		tool := schedulerTool(t, "write", ToolOptions{}, func(ctx context.Context, call ai.ToolCall) (string, error) {
			invocation, _ := InvocationFromContext(ctx)
			mu.Lock()
			attempts = append(attempts, invocation.Attempt)
			mu.Unlock()
			if block.Load() {
				started <- struct{}{}
				<-ctx.Done()
				return "", ctx.Err()
			}
			return "done", nil
		})
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		ctx, cancel := context.WithCancel(t.Context())
		go func() { <-started; cancel() }()
		got, err := l.ResolveDetachedApproval(ctx, pending, approve(pending, "tap-1"))
		if !errors.Is(err, context.Canceled) || got.Disposition != InvocationDispatched || store.only(t).Disposition != InvocationDispatched {
			t.Fatalf("err=%v record=%+v", err, got)
		}
		if _, err := l.ResolveDetachedApproval(t.Context(), got, approve(pending, "tap-1")); !errors.Is(err, ErrRecoveryRequired) {
			t.Fatal("redelivery must not run an uncertain call again", err)
		}
		recovered, err := l.RecoverDetachedApproval(t.Context(), got, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: ConfirmNotExecuted})
		if err != nil || !recovered.Pending() || recovered.Attempt != 1 || !recovered.DispatchedAt.IsZero() || recovered.DispatchID != "" {
			t.Fatalf("recover: err=%v %+v", err, recovered)
		}
		block.Store(false)
		done, err := l.ResolveDetachedApproval(t.Context(), recovered, approve(pending, "tap-2"))
		if err != nil || done.Attempt != 2 || done.Result.Text() != "done" {
			t.Fatalf("err=%v %+v", err, done)
		}
		if done.DispatchID == "" || done.DispatchID == got.DispatchID {
			t.Fatalf("dispatch IDs %q and %q are not unique", got.DispatchID, done.DispatchID)
		}
		mu.Lock()
		defer mu.Unlock()
		if len(attempts) != 2 || attempts[0] != 1 || attempts[1] != 2 {
			t.Fatalf("attempts %v", attempts)
		}
	})
	t.Run("canceled before the handler starts", func(t *testing.T) {
		var retried atomic.Bool
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
			if !retried.Load() {
				t.Error("handler started after cancellation")
			}
			return "done", nil
		})
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		ctx, cancel := context.WithCancel(t.Context())
		store.afterCommit = func(next DetachedApproval) {
			if next.Disposition == InvocationDispatched {
				cancel()
			}
		}
		got, err := l.ResolveDetachedApproval(ctx, pending, approve(pending, "tap-1"))
		if !errors.Is(err, context.Canceled) || !got.Pending() || got.Attempt != 0 || got.Revision != 3 {
			t.Fatalf("err=%v %+v", err, got)
		}
		if saved := store.only(t); !saved.Pending() {
			t.Fatalf("saved %+v", saved)
		}
		// The command got no outcome, so a revert does not retire it: its
		// redelivery is the retry.
		store.afterCommit = nil
		retried.Store(true)
		done, err := l.ResolveDetachedApproval(t.Context(), got, approve(pending, "tap-1"))
		if err != nil || done.Result.Text() != "done" || done.Attempt != 1 || len(done.RetiredCommandIDs) != 0 {
			t.Fatalf("retry: err=%v %+v", err, done)
		}
	})
	t.Run("processing failure", func(t *testing.T) {
		var invoked atomic.Int32
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { invoked.Add(1); return "raw", nil })
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		l.ToolResultProcessor = failingProcessor{}
		got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		if !errors.Is(err, ErrToolResultProcess) || got.Disposition != InvocationCompleted || !got.ProcessingFailed || got.Result != nil || got.Execution.State != ToolSucceeded {
			t.Fatalf("err=%v %+v", err, got)
		}
		if _, err := l.ResolveDetachedApproval(t.Context(), got, approve(pending, "tap-1")); !errors.Is(err, ErrRecoveryRequired) {
			t.Fatal(err)
		}
		if _, err := l.RecoverDetachedApproval(t.Context(), got, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: ConfirmNotExecuted}); !errors.Is(err, ErrDetachedApproval) {
			t.Fatal("confirmed a handler that ran as not executed", err)
		}
		verified := &ai.ToolResult{ToolCallID: pending.Request.Input.Call.ID, Name: "write", Parts: ai.TextParts("verified")}
		done, err := l.RecoverDetachedApproval(t.Context(), got, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: UseVerifiedResult, Result: verified, Execution: ToolExecution{State: ToolSucceeded, Output: ToolOutputAccepted}})
		if err != nil || done.ProcessingFailed || done.Result.Text() != "verified" || done.Execution.ApprovalID != pending.Request.ID || invoked.Load() != 1 {
			t.Fatalf("err=%v %+v", err, done)
		}
		if _, err := l.RecoverDetachedApproval(t.Context(), done, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: UseVerifiedResult, Result: verified}); !errors.Is(err, ErrDetachedApproval) {
			t.Fatal("recovered a known outcome", err)
		}
		// A verified result keeps the command: its redelivery returns the
		// record.
		commits := store.commitCount()
		again, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap-1"))
		if err != nil || again.Revision != done.Revision || len(again.RetiredCommandIDs) != 0 || store.commitCount() != commits || invoked.Load() != 1 {
			t.Fatalf("redelivery: err=%v %+v", err, again)
		}
	})
	t.Run("replay after a processing failure", func(t *testing.T) {
		var invoked atomic.Int32
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { invoked.Add(1); return "raw", nil })
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		l.ToolResultProcessor = failingProcessor{}
		failed, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		if !errors.Is(err, ErrToolResultProcess) || !failed.ProcessingFailed {
			t.Fatalf("err=%v %+v", err, failed)
		}
		reopened, err := l.RecoverDetachedApproval(t.Context(), failed, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: ReplayInvocation, SafeReplay: true})
		if err != nil || !reopened.Pending() || reopened.Attempt != 1 || !slices.Equal(reopened.RetiredCommandIDs, []string{"tap-1"}) {
			t.Fatalf("err=%v %+v", err, reopened)
		}
		if _, err := l.ResolveDetachedApproval(t.Context(), reopened, approve(pending, "tap-1")); !errors.Is(err, ErrDetachedApprovalConflict) {
			t.Fatal("the retired command ran the call again", err)
		}
		l.ToolResultProcessor = nil
		done, err := l.ResolveDetachedApproval(t.Context(), reopened, approve(pending, "tap-2"))
		if err != nil || done.Result.Text() != "raw" || done.Attempt != 2 || invoked.Load() != 2 {
			t.Fatalf("err=%v %+v", err, done)
		}
	})
	t.Run("handler panic", func(t *testing.T) {
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { panic("private") })
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		if !errors.Is(err, ErrToolPanic) || !got.ProcessingFailed || got.Execution.State != ToolFailed || got.Execution.Output != ToolOutputRejected {
			t.Fatalf("err=%v %+v", err, got)
		}
	})
	t.Run("own timeout", func(t *testing.T) {
		// The handler reports its own deadline as exceeded, so the outcome
		// does not depend on when the goroutine is scheduled.
		timeout := time.Minute
		tool := schedulerTool(t, "write", ToolOptions{Timeout: &timeout}, func(ctx context.Context, _ ai.ToolCall) (string, error) {
			if deadline, ok := ctx.Deadline(); !ok || time.Until(deadline) > timeout {
				t.Error("registration timeout not applied")
			}
			return "", context.DeadlineExceeded
		})
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		if err != nil || got.Disposition != InvocationCompleted || got.Execution.State != ToolTimedOut || !got.Result.IsError {
			t.Fatalf("err=%v %+v", err, got)
		}
	})
	t.Run("dispatch write ignores cancellation", func(t *testing.T) {
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
			t.Error("handler started after cancellation")
			return "", nil
		})
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		ctx, cancel := context.WithCancel(t.Context())
		commit := config.Commit
		var canceledWrite atomic.Bool
		config.Commit = func(writeCtx context.Context, expected uint64, next DetachedApproval) error {
			if next.Disposition == InvocationDispatched {
				// The resolution is canceled while the dispatch is written.
				cancel()
			}
			if writeCtx.Err() != nil {
				canceledWrite.Store(true)
			}
			return commit(writeCtx, expected, next)
		}
		got, err := l.ResolveDetachedApproval(ctx, pending, approve(pending, "tap-1"))
		if !errors.Is(err, context.Canceled) || !got.Pending() || got.Revision != 3 || canceledWrite.Load() {
			t.Fatalf("err=%v canceled write=%v %+v", err, canceledWrite.Load(), got)
		}
		if saved := store.only(t); !saved.Pending() || !saved.DispatchedAt.IsZero() {
			t.Fatalf("saved %+v", saved)
		}
	})
	t.Run("outcome commit fails", func(t *testing.T) {
		var invoked atomic.Int32
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { invoked.Add(1); return "sent", nil })
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		commit := config.Commit
		config.Commit = func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if next.Disposition == InvocationCompleted {
				return errors.New("storage offline")
			}
			return commit(ctx, expected, next)
		}
		got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		var unsaved *DetachedOutcomeError
		if !errors.As(err, &unsaved) || !errors.Is(err, ErrCheckpointCommit) || got.Disposition != InvocationDispatched || got.DispatchedAt.IsZero() {
			t.Fatalf("err=%v %+v", err, got)
		}
		outcome := unsaved.Outcome
		if outcome.Disposition != InvocationCompleted || outcome.Revision != got.Revision+1 || outcome.Result.Text() != "sent" || outcome.Execution.State != ToolSucceeded || !outcome.DispatchedAt.Equal(got.DispatchedAt) {
			t.Fatalf("outcome %+v", outcome)
		}
		saved := store.only(t)
		if saved.Disposition != InvocationDispatched {
			t.Fatalf("saved %+v", saved)
		}
		// The documented recipe: save the outcome as is, expecting the
		// dispatch's revision.
		config.Commit = commit
		if err := commit(t.Context(), outcome.Revision-1, outcome); err != nil {
			t.Fatal(err)
		}
		done := store.only(t)
		if done.Disposition != InvocationCompleted || done.Result.Text() != "sent" || done.DispatchID != got.DispatchID || invoked.Load() != 1 {
			t.Fatalf("saved outcome %+v", done)
		}
		again, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap-1"))
		if err != nil || again.Revision != done.Revision || invoked.Load() != 1 {
			t.Fatalf("redelivery: err=%v %+v", err, again)
		}
	})
	t.Run("outcome write lands unacknowledged", func(t *testing.T) {
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "sent", nil })
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		commit := config.Commit
		config.Commit = func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if err := commit(ctx, expected, next); err != nil || next.Disposition != InvocationCompleted {
				return err
			}
			return errors.New("acknowledgement lost")
		}
		_, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		var unsaved *DetachedOutcomeError
		if !errors.As(err, &unsaved) {
			t.Fatal(err)
		}
		// The retry loses the compare-and-swap; the reload shows the record
		// moved past the dispatch, so the application stops.
		config.Commit = commit
		if err := commit(t.Context(), unsaved.Outcome.Revision-1, unsaved.Outcome); !errors.Is(err, errStaleApproval) {
			t.Fatal(err)
		}
		if saved := store.only(t); saved.Revision != unsaved.Outcome.Revision || saved.DispatchID != unsaved.Outcome.DispatchID || saved.Result.Text() != "sent" {
			t.Fatalf("saved %+v", saved)
		}
	})
	t.Run("outcome of a replaced dispatch", func(t *testing.T) {
		// An unsaved outcome must not complete a later dispatch of the same
		// request.
		var invoked atomic.Int32
		var cancelSecond context.CancelFunc
		tool := schedulerTool(t, "write", ToolOptions{}, func(ctx context.Context, _ ai.ToolCall) (string, error) {
			if invoked.Add(1) == 2 {
				cancelSecond()
				<-ctx.Done()
				return "", ctx.Err()
			}
			return "first", nil
		})
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		commit := config.Commit
		config.Commit = func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if next.Disposition == InvocationCompleted {
				return errors.New("storage offline")
			}
			return commit(ctx, expected, next)
		}
		first, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		var unsaved *DetachedOutcomeError
		if !errors.As(err, &unsaved) {
			t.Fatal(err)
		}
		// Another worker reopens the record and a later resolution leaves its
		// own dispatch uncertain.
		reopened, err := l.RecoverDetachedApproval(t.Context(), first, ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: ReplayInvocation, SafeReplay: true})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancelSecond = cancel
		second, err := l.ResolveDetachedApproval(ctx, reopened, approve(pending, "tap-2"))
		if !errors.Is(err, context.Canceled) || second.Disposition != InvocationDispatched || second.DispatchID == first.DispatchID {
			t.Fatalf("err=%v %+v", err, second)
		}
		config.Commit = commit
		if err := commit(t.Context(), unsaved.Outcome.Revision-1, unsaved.Outcome); !errors.Is(err, errStaleApproval) {
			t.Fatal("the first dispatch's outcome completed a later dispatch", err)
		}
		if saved := store.only(t); saved.Revision != second.Revision || saved.Disposition != InvocationDispatched || saved.DispatchID != second.DispatchID {
			t.Fatalf("saved %+v", saved)
		}
	})
	t.Run("processing failure outcome", func(t *testing.T) {
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "raw", nil })
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		l.ToolResultProcessor = failingProcessor{}
		commit := config.Commit
		config.Commit = func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if next.Disposition == InvocationCompleted {
				return errors.New("storage offline")
			}
			return commit(ctx, expected, next)
		}
		_, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		var unsaved *DetachedOutcomeError
		if !errors.As(err, &unsaved) || !errors.Is(err, ErrToolResultProcess) || !unsaved.Outcome.ProcessingFailed {
			t.Fatal(err)
		}
		config.Commit = commit
		if err := commit(t.Context(), unsaved.Outcome.Revision-1, unsaved.Outcome); err != nil {
			t.Fatal(err)
		}
		// The saved outcome records that the handler ran.
		if _, err := l.RecoverDetachedApproval(t.Context(), store.only(t), ToolRecoveryResolution{InvocationID: pending.Request.ID, Action: ConfirmNotExecuted}); !errors.Is(err, ErrDetachedApproval) {
			t.Fatal("confirmed a handler that ran as not executed", err)
		}
	})
	t.Run("invalid processed media", func(t *testing.T) {
		// Processed media is validated before the outcome is built, so every
		// outcome is a record that can be saved.
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "raw", nil })
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "write")
		l.ToolResultProcessor = ToolResultProcessorFunc(func(context.Context, ToolPolicyInput, ToolResult) (ToolResult, error) {
			return ToolResult{Media: []ai.MediaPart{{}}}, nil
		})
		got, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
		if !errors.Is(err, ErrToolResultProcess) || got.Disposition != InvocationCompleted || !got.ProcessingFailed || got.Result != nil || got.Execution.State != ToolSucceeded {
			t.Fatalf("err=%v %+v", err, got)
		}
		if saved := store.only(t); saved.Revision != got.Revision {
			t.Fatalf("saved %+v", saved)
		}
	})
	t.Run("revert commit fails", func(t *testing.T) {
		var invoked atomic.Int32
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) {
			invoked.Add(1)
			return "sent", nil
		})
		store := newApprovalStore()
		config := store.config(t)
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: config}
		pending := handoff(t, l, store, "write")
		ctx, cancel := context.WithCancel(t.Context())
		store.afterCommit = func(next DetachedApproval) {
			if next.Disposition == InvocationDispatched {
				cancel()
			}
		}
		commit := config.Commit
		config.Commit = func(ctx context.Context, expected uint64, next DetachedApproval) error {
			if next.Pending() {
				return errors.New("storage offline")
			}
			return commit(ctx, expected, next)
		}
		got, err := l.ResolveDetachedApproval(ctx, pending, approve(pending, "tap-1"))
		var unsaved *DetachedOutcomeError
		if !errors.As(err, &unsaved) || !errors.Is(err, context.Canceled) || !errors.Is(err, ErrCheckpointCommit) || got.Disposition != InvocationDispatched {
			t.Fatalf("err=%v %+v", err, got)
		}
		if !unsaved.Outcome.Pending() || unsaved.Outcome.Revision != got.Revision+1 || invoked.Load() != 0 {
			t.Fatalf("outcome %+v", unsaved.Outcome)
		}
		config.Commit = commit
		if err := commit(t.Context(), unsaved.Outcome.Revision-1, unsaved.Outcome); err != nil {
			t.Fatal(err)
		}
		reverted := store.only(t)
		if !reverted.Pending() {
			t.Fatalf("saved %+v", reverted)
		}
		store.afterCommit = nil
		done, err := l.ResolveDetachedApproval(t.Context(), reverted, approve(pending, "tap-2"))
		if err != nil || done.Result.Text() != "sent" || invoked.Load() != 1 {
			t.Fatalf("err=%v invoked=%d %+v", err, invoked.Load(), done)
		}
	})
}

// A recovery that reopens a dispatch retires its command, so a delayed copy of
// that command cannot take the reopened approval, whatever its decision.
func TestRecoveryRetiresDetachedCommand(t *testing.T) {
	for name, recovery := range map[string]ToolRecoveryResolution{
		"confirm not executed": {Action: ConfirmNotExecuted},
		"replay":               {Action: ReplayInvocation, SafeReplay: true},
	} {
		t.Run(name, func(t *testing.T) {
			var invoked atomic.Int32
			started := make(chan struct{}, 1)
			tool := schedulerTool(t, "write", ToolOptions{}, func(ctx context.Context, _ ai.ToolCall) (string, error) {
				invoked.Add(1)
				if invocation, _ := InvocationFromContext(ctx); invocation.Attempt < 3 {
					started <- struct{}{}
					<-ctx.Done()
					return "", ctx.Err()
				}
				return "done", nil
			})
			store := newApprovalStore()
			l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
			pending := handoff(t, l, store, "write")
			recovery.InvocationID = pending.Request.ID
			deny := func(command string) DetachedApprovalResolution {
				return DetachedApprovalResolution{CommandID: command, Decision: ToolApprovalDecision{RequestID: pending.Request.ID}}
			}
			// interrupt dispatches command and stops its handler, then
			// recovers the record.
			interrupt := func(record DetachedApproval, command string) DetachedApproval {
				t.Helper()
				ctx, cancel := context.WithCancel(t.Context())
				go func() { <-started; cancel() }()
				dispatched, err := l.ResolveDetachedApproval(ctx, record, approve(pending, command))
				if !errors.Is(err, context.Canceled) || dispatched.Disposition != InvocationDispatched {
					t.Fatalf("%s: err=%v %+v", command, err, dispatched)
				}
				reopened, err := l.RecoverDetachedApproval(t.Context(), dispatched, recovery)
				if err != nil || !reopened.Pending() {
					t.Fatalf("recover %s: err=%v %+v", command, err, reopened)
				}
				return reopened
			}
			// rejected checks that every decision under a retired command
			// leaves the record and the handler alone.
			rejected := func(record DetachedApproval, commands ...string) {
				t.Helper()
				commits, calls := store.commitCount(), invoked.Load()
				for _, command := range commands {
					for _, resolution := range []DetachedApprovalResolution{approve(pending, command), deny(command)} {
						if got, err := l.ResolveDetachedApproval(t.Context(), record, resolution); !errors.Is(err, ErrDetachedApprovalConflict) || got.Revision != record.Revision {
							t.Fatalf("retired %s (approved=%v) applied: err=%v %+v", command, resolution.Decision.Approved, err, got)
						}
					}
				}
				if store.commitCount() != commits || invoked.Load() != calls {
					t.Fatal("a retired command changed the record or ran the call")
				}
			}

			first := interrupt(pending, "tap-1")
			if saved := store.only(t); first.Attempt != 1 || !slices.Equal(saved.RetiredCommandIDs, []string{"tap-1"}) {
				t.Fatalf("first recovery: %+v, saved %+v", first, saved)
			}
			rejected(first, "tap-1")
			second := interrupt(first, "tap-2")
			if !slices.Equal(store.only(t).RetiredCommandIDs, []string{"tap-1", "tap-2"}) {
				t.Fatalf("second recovery: %+v", second)
			}
			rejected(second, "tap-1", "tap-2")
			done, err := l.ResolveDetachedApproval(t.Context(), second, approve(pending, "tap-3"))
			if err != nil || done.Result.Text() != "done" || done.Attempt != 3 || invoked.Load() != 3 {
				t.Fatalf("err=%v %+v", err, done)
			}
			if again, err := l.ResolveDetachedApproval(t.Context(), done, approve(pending, "tap-3")); err != nil || again.Revision != done.Revision {
				t.Fatalf("redelivery of the owning command: err=%v %+v", err, again)
			}
			rejected(done, "tap-1", "tap-2")
		})
	}
}

type failingProcessor struct{}

func (failingProcessor) Process(context.Context, ToolPolicyInput, ToolResult) (ToolResult, error) {
	return ToolResult{}, errors.New("redactor offline")
}

// Recovery appends to a clone's retired commands, so a clone must not share
// their backing array.
func TestDetachedApprovalCloneCopiesRetiredCommands(t *testing.T) {
	original := DetachedApproval{RetiredCommandIDs: append(make([]string, 0, 4), "a")}
	clone := original.Clone()
	clone.RetiredCommandIDs[0] = "b"
	if grown := append(clone.RetiredCommandIDs, "c"); len(grown) != 2 {
		t.Fatal(grown)
	}
	if original.RetiredCommandIDs[0] != "a" || original.RetiredCommandIDs[:2][1] != "" {
		t.Fatalf("clone shares retired commands: %v", original.RetiredCommandIDs[:2])
	}
}

func TestDetachedApprovalValidate(t *testing.T) {
	call := ai.ToolCall{Type: "function", ID: "c", Name: "write", Args: json.RawMessage(`{}`)}
	request := ToolApprovalRequest{ID: "r", Input: ToolPolicyInput{Call: call}, Decision: ToolDecision{Action: ToolRequireApproval}}
	valid := DetachedApproval{Version: DetachedApprovalVersion, Revision: 1, Request: request, Disposition: InvocationPlanned, Execution: ToolExecution{ApprovalID: "r", State: ToolNotStarted}}
	if err := valid.Validate(); err != nil {
		t.Fatal(err)
	}
	result := &ai.ToolResult{ToolCallID: "c", Name: "write", Parts: ai.TextParts("ok")}
	approved := &ToolApprovalDecision{RequestID: "r", Approved: true}
	at := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	dispatch := func(a *DetachedApproval) { a.DispatchID, a.DispatchedAt = "d1", at }
	dispatched := valid.Clone()
	dispatched.Disposition, dispatched.CommandID, dispatched.Decision, dispatched.Attempt = InvocationDispatched, "x", approved, 1
	dispatch(&dispatched)
	if err := dispatched.Validate(); err != nil {
		t.Fatal(err)
	}
	// Records after one recovery: reopened, then denied, or dispatched again.
	reopened := valid.Clone()
	reopened.Attempt, reopened.RetiredCommandIDs = 1, []string{"a"}
	denied := reopened.Clone()
	denied.Disposition, denied.CommandID, denied.Decision, denied.Result = InvocationCompleted, "x", &ToolApprovalDecision{RequestID: "r"}, result
	redispatched := dispatched.Clone()
	redispatched.Attempt, redispatched.RetiredCommandIDs = 2, []string{"a"}
	for _, a := range []DetachedApproval{reopened, denied, redispatched} {
		if err := a.Validate(); err != nil {
			t.Fatal(err)
		}
	}
	cases := map[string]func(*DetachedApproval){
		"pending dispatch time": func(a *DetachedApproval) { a.DispatchedAt = at },
		"pending dispatch id":   func(a *DetachedApproval) { a.DispatchID = "d1" },
		"dispatched without time": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt, a.DispatchID = InvocationDispatched, "x", approved, 1, "d1"
		},
		"dispatched without id": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt, a.DispatchedAt = InvocationDispatched, "x", approved, 1, at
		},
		"executed without dispatch": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt, a.Result = InvocationCompleted, "x", approved, 1, result
		},
		"denied with dispatch": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Result = InvocationCompleted, "x", &ToolApprovalDecision{RequestID: "r"}, result
			dispatch(a)
		},
		"version":         func(a *DetachedApproval) { a.Version = 2 },
		"zero revision":   func(a *DetachedApproval) { a.Revision = 0 },
		"no request id":   func(a *DetachedApproval) { a.Request.ID = "" },
		"allow decision":  func(a *DetachedApproval) { a.Request.Decision.Action = ToolAllow },
		"bad args":        func(a *DetachedApproval) { a.Request.Input.Call.Args = json.RawMessage(`{`) },
		"bad preview":     func(a *DetachedApproval) { a.Request.Preview = &ToolApprovalPreview{Details: json.RawMessage(`x`)} },
		"approval id":     func(a *DetachedApproval) { a.Execution.ApprovalID = "other" },
		"pending command": func(a *DetachedApproval) { a.CommandID = "x" },
		"pending result":  func(a *DetachedApproval) { a.Result = result },
		"dispatched without attempt": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision = InvocationDispatched, "x", approved
			dispatch(a)
		},
		"dispatched with denial": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt = InvocationDispatched, "x", &ToolApprovalDecision{RequestID: "r"}, 1
			dispatch(a)
		},
		"completed without result": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt = InvocationCompleted, "x", approved, 1
			dispatch(a)
		},
		"denied with execution": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Result = InvocationCompleted, "x", &ToolApprovalDecision{RequestID: "r"}, result
			a.Execution.State = ToolSucceeded
		},
		"decision for other request": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt = InvocationDispatched, "x", &ToolApprovalDecision{RequestID: "other", Approved: true}, 1
		},
		"mismatched result": func(a *DetachedApproval) {
			a.Disposition, a.CommandID, a.Decision, a.Attempt = InvocationCompleted, "x", approved, 1
			dispatch(a)
			a.Result = &ai.ToolResult{ToolCallID: "other", Name: "write", Parts: ai.TextParts("ok")}
		},
		"unknown disposition": func(a *DetachedApproval) { a.Disposition = "lost" },
		"empty retired command": func(a *DetachedApproval) {
			*a = redispatched.Clone()
			a.RetiredCommandIDs = []string{""}
		},
		"duplicate retired command": func(a *DetachedApproval) {
			a.Attempt, a.RetiredCommandIDs = 2, []string{"a", "a"}
		},
		"retired current command": func(a *DetachedApproval) {
			*a = redispatched.Clone()
			a.CommandID, a.RetiredCommandIDs = "x", []string{"x"}
		},
		"too many retired commands": func(a *DetachedApproval) { a.RetiredCommandIDs = []string{"a"} },
		"too few retired commands":  func(a *DetachedApproval) { a.Attempt = 1 },
		"dispatched with a retired command per attempt": func(a *DetachedApproval) {
			*a = dispatched.Clone()
			a.RetiredCommandIDs = []string{"a"}
		},
		"dispatched missing a retired command": func(a *DetachedApproval) {
			*a = redispatched.Clone()
			a.RetiredCommandIDs = nil
		},
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			a := valid.Clone()
			change(&a)
			if err := a.Validate(); !errors.Is(err, ErrDetachedApproval) {
				t.Fatalf("accepted: %v", err)
			}
		})
	}
}

// A call handed off as a detached approval keeps its fixed outcome:
// steering cancels only the other planned calls, and the marker must match
// its call.
func TestDetachedApprovalMarkerSurvivesSteeringCancellation(t *testing.T) {
	c := continuationForTest()
	c.Version = continuationVersionDetached
	c.Phase = PhaseTools
	call := func(id string) ai.ToolCall {
		return ai.ToolCall{Type: "function", ID: id, Name: "write", Args: json.RawMessage(`{}`)}
	}
	c.Pending = &Generation{ID: "g", Iteration: 1, Attempt: 1, Messages: []ai.Message{{Role: ai.RoleAssistant, Parts: []ai.ContentPart{
		{Kind: ai.ContentToolCall, ToolCall: &[]ai.ToolCall{call("a")}[0]},
		{Kind: ai.ContentToolCall, ToolCall: &[]ai.ToolCall{call("b")}[0]},
	}}}, Invocations: []InvocationRecord{
		{ID: "ia", Call: call("a"), Disposition: InvocationPlanned, DetachedApproval: &ToolApprovalRequest{ID: "r", Input: ToolPolicyInput{Call: call("a")}, Decision: ToolDecision{Action: ToolRequireApproval}}},
		{ID: "ib", Call: call("b"), Disposition: InvocationPlanned},
	}}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	clone := c.Clone()
	clone.Pending.Invocations[0].DetachedApproval.Input.Call.Args[0] = '!'
	if string(c.Pending.Invocations[0].DetachedApproval.Input.Call.Args) != `{}` {
		t.Fatal("clone shares the marker")
	}
	canceled := c.CancelPlanned()
	if len(canceled) != 1 || canceled[0].ID != "ib" || c.Pending.Invocations[0].CanceledBySteering || c.Pending.Invocations[0].Disposition != InvocationPlanned {
		t.Fatalf("canceled %+v", canceled)
	}
	bad := clone.Clone()
	bad.Pending.Invocations[0].DetachedApproval.Input.Call = call("b")
	if err := bad.Validate(); !errors.Is(err, ErrContinuation) {
		t.Fatal("marker for another call accepted", err)
	}
	both := c.Clone()
	both.Pending.Invocations[0].Approval = &ToolApprovalRequest{ID: "d", Input: ToolPolicyInput{Call: call("a")}}
	if err := both.Validate(); !errors.Is(err, ErrContinuation) {
		t.Fatal("deferred and detached approval on one call accepted", err)
	}
	allowed := c.Clone()
	allowed.Pending.Invocations[0].DetachedApproval.Decision.Action = ToolAllow
	if err := allowed.Validate(); !errors.Is(err, ErrContinuation) {
		t.Fatal("marker without an approval-required decision accepted", err)
	}
}

// Library versions without detached approvals accept only version 1, so a
// handoff requires version 2. The version never goes down: steering may
// replace the handoff in the commit that added it.
func TestContinuationVersionGuardsDetachedHandoff(t *testing.T) {
	marked := func() Continuation {
		c := continuationForTest()
		c.Version = continuationVersionDetached
		inv := &c.Pending.Invocations[0]
		inv.Disposition, inv.Attempt, inv.Execution = InvocationPlanned, 0, ToolExecution{State: ToolNotStarted}
		inv.DetachedApproval = &ToolApprovalRequest{ID: "r", Input: ToolPolicyInput{Call: inv.Call.Clone()}, Decision: ToolDecision{Action: ToolRequireApproval}}
		return c
	}
	if err := marked().Validate(); err != nil {
		t.Fatal(err)
	}
	pendingV1 := marked()
	pendingV1.Version = ContinuationVersion
	if err := pendingV1.Validate(); !errors.Is(err, ErrContinuation) {
		t.Fatal("pending handoff at version 1 accepted", err)
	}
	// A completed handoff archived in Generations needs version 2 too.
	archived := marked()
	inv := &archived.Pending.Invocations[0]
	inv.Disposition, inv.Result = InvocationCompleted, &ai.ToolResult{ToolCallID: inv.Call.ID, Name: inv.Call.Name, Parts: ai.TextParts("awaiting approval")}
	archived.Generations = append(archived.Generations, *archived.Pending)
	archived.Pending, archived.Phase = nil, PhaseReady
	if err := archived.Validate(); err != nil {
		t.Fatal(err)
	}
	archived.Version = ContinuationVersion
	if err := archived.Validate(); !errors.Is(err, ErrContinuation) {
		t.Fatal("archived handoff at version 1 accepted", err)
	}
	replaced := continuationForTest()
	replaced.Version = continuationVersionDetached
	if err := replaced.Validate(); err != nil {
		t.Fatal("version 2 without a handoff rejected", err)
	}
	for _, version := range []int{0, 3} {
		c := continuationForTest()
		c.Version = version
		if err := c.Validate(); !errors.Is(err, ErrContinuation) {
			t.Fatalf("version %d accepted: %v", version, err)
		}
	}
}

// A durable run saves version 2 from the commit that adds a handoff on, and a
// run without one stays at version 1.
func TestDetachedHandoffRaisesContinuationVersion(t *testing.T) {
	run := func(t *testing.T, policy ToolPolicy) (versions []int, marked []bool) {
		tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "ok", nil })
		model := &turnModel{turns: [][]ai.Token{callTurn("write", `{}`), textTurn("done")}}
		l := New(model, []Tool{tool}, approvalBuilder(), nil)
		l.ToolPolicy = policy
		l.DetachedApprovals = newApprovalStore().config(t)
		l.Continuation = &ContinuationControl{RunID: "run", ExecutionID: "execution", StageID: "primary", Commit: func(_ context.Context, c Continuation) error {
			if err := c.Validate(); err != nil {
				t.Errorf("commit %d: %v", len(versions), err)
			}
			handoff := false
			if c.Pending != nil {
				for _, inv := range c.Pending.Invocations {
					handoff = handoff || inv.DetachedApproval != nil
				}
			}
			versions = append(versions, c.Version)
			marked = append(marked, handoff)
			return nil
		}}
		var last Event
		for event := range l.Run(t.Context()) {
			last = event
		}
		if last.Type != EventDone {
			t.Fatal(last.Type, last.Err)
		}
		return versions, marked
	}
	t.Run("handoff", func(t *testing.T) {
		versions, marked := run(t, approvalRequired("review"))
		first := slices.Index(marked, true)
		if first < 1 {
			t.Fatalf("no handoff commit after the first: %v", marked)
		}
		for i, version := range versions {
			if want := map[bool]int{true: continuationVersionDetached, false: ContinuationVersion}[i >= first]; version != want {
				t.Fatalf("commit %d has version %d, want %d (versions %v)", i, version, want, versions)
			}
		}
	})
	t.Run("no handoff", func(t *testing.T) {
		versions, marked := run(t, ToolPolicyFunc(func(context.Context, ToolPolicyInput) (ToolDecision, error) {
			return ToolDecision{Action: ToolAllow}, nil
		}))
		if slices.Contains(marked, true) || slices.ContainsFunc(versions, func(v int) bool { return v != ContinuationVersion }) {
			t.Fatalf("versions %v", versions)
		}
	})
}

// Recovering a handed-off call whose synthetic result failed processing keeps
// its handoff classification, so a terminal batch still completes on resume.
func TestRecoveryKeepsDetachedHandoff(t *testing.T) {
	recovering := func() Continuation {
		c := continuationForTest()
		c.Version = continuationVersionDetached
		inv := &c.Pending.Invocations[0]
		marker := ToolApprovalRequest{ID: "r", Input: ToolPolicyInput{Call: inv.Call.Clone()}, Decision: ToolDecision{Action: ToolRequireApproval, Code: "review"}}
		inv.DetachedApproval = &marker
		inv.Disposition, inv.Attempt, inv.ProcessingFailed = InvocationCompleted, 0, true
		inv.Execution = ToolExecution{Decision: marker.Decision, ApprovalID: "r", Approval: ToolDecision{Action: ToolRequireApproval, Code: approvalDetachedCode}, State: ToolNotStarted, Output: ToolOutputRejected}
		if err := c.Validate(); err != nil {
			t.Fatal(err)
		}
		return c
	}
	c := recovering()
	inv := c.Pending.Invocations[0]
	synthetic := &ai.ToolResult{ToolCallID: inv.Call.ID, Name: inv.Call.Name, Parts: ai.TextParts("awaiting approval")}
	err := c.ResolveRecovery([]ToolRecoveryResolution{{InvocationID: inv.ID, Action: UseVerifiedResult, Result: synthetic, Execution: ToolExecution{State: ToolNotStarted, Output: ToolOutputAccepted}}})
	if err != nil {
		t.Fatal(err)
	}
	execution := c.Pending.Invocations[0].Execution
	if !detachedHandoff(execution) || execution.ApprovalID != "r" || execution.Decision.Code != "review" || execution.Output != ToolOutputAccepted {
		t.Fatalf("execution %+v", execution)
	}
	ran := recovering()
	if err := ran.ResolveRecovery([]ToolRecoveryResolution{{InvocationID: inv.ID, Action: UseVerifiedResult, Result: synthetic, Execution: ToolExecution{State: ToolSucceeded, Output: ToolOutputAccepted}}}); !errors.Is(err, ErrContinuation) {
		t.Fatal("a handed-off call was verified as executed", err)
	}
}

// Policy is evaluated after the guard admits the call: a permission revoked
// while the resolution waited for the guard still prevents the call.
func TestResolveDetachedApprovalChecksPolicyAfterGuard(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		guard := &ToolGuard{}
		var invoked atomic.Int32
		var revoked atomic.Bool
		tool := schedulerTool(t, "send_email", ToolOptions{Guard: guard}, func(context.Context, ai.ToolCall) (string, error) {
			invoked.Add(1)
			return "sent", nil
		})
		store := newApprovalStore()
		l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t)}
		pending := handoff(t, l, store, "send_email")
		l.ToolPolicy = ToolPolicyFunc(func(context.Context, ToolPolicyInput) (ToolDecision, error) {
			if revoked.Load() {
				return ToolDecision{Action: ToolDeny, Code: "revoked"}, nil
			}
			return ToolDecision{Action: ToolAllow}, nil
		})
		release, _ := guard.tryAcquire()
		done := make(chan error, 1)
		go func() {
			_, err := l.ResolveDetachedApproval(t.Context(), pending, approve(pending, "tap-1"))
			done <- err
		}()
		synctest.Wait() // the resolution waits for the guard
		revoked.Store(true)
		release()
		err := <-done
		var denied *ToolDeniedError
		if !errors.As(err, &denied) || denied.Decision.Code != "revoked" || invoked.Load() != 0 || store.commitCount() != 0 || !store.only(t).Pending() {
			t.Fatalf("err=%v invoked=%d commits=%d", err, invoked.Load(), store.commitCount())
		}
	})
}

// An explicit observation run ID in the resolution's context takes precedence
// over the record's.
func TestResolveDetachedApprovalKeepsExplicitObservationRunID(t *testing.T) {
	var mu sync.Mutex
	var runIDs []string
	tool := schedulerTool(t, "write", ToolOptions{}, func(context.Context, ai.ToolCall) (string, error) { return "ok", nil })
	store := newApprovalStore()
	l := &Loop{Tools: []Tool{tool}, ToolPolicy: approvalRequired("review"), DetachedApprovals: store.config(t), ObservationSink: gai.ObservationSinkFunc(func(_ context.Context, o gai.Observation) {
		if o.Name == "loop_tool_finished" {
			mu.Lock()
			runIDs = append(runIDs, o.RunID)
			mu.Unlock()
		}
	})}
	pending := handoff(t, l, store, "write")
	mu.Lock()
	runIDs = nil // the handoff's own observation
	mu.Unlock()
	if _, err := l.ResolveDetachedApproval(gai.WithObservationRunID(t.Context(), "resolution-7"), pending, approve(pending, "tap-1")); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(runIDs) != 1 || runIDs[0] != "resolution-7" || pending.RunID != "run-1" {
		t.Fatalf("run IDs %v (record %q)", runIDs, pending.RunID)
	}
}
