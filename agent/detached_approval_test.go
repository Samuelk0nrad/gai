package agent_test

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Samuelk0nrad/gai/agent"
	"github.com/Samuelk0nrad/gai/ai"
	"github.com/Samuelk0nrad/gai/loop"
	"github.com/Samuelk0nrad/gai/modelinput"
)

var errStaleApproval = errors.New("stale approval revision")

// approvalRecords is compare-and-swap application storage for detached
// approvals that keeps JSON round-tripped records.
type approvalRecords struct {
	mu       sync.Mutex
	records  map[string]loop.DetachedApproval
	creates  int
	onCreate func(loop.DetachedApproval)
}

func roundTripApproval(a loop.DetachedApproval) (loop.DetachedApproval, error) {
	data, err := json.Marshal(a)
	if err != nil {
		return loop.DetachedApproval{}, err
	}
	var restored loop.DetachedApproval
	err = json.Unmarshal(data, &restored)
	return restored, err
}

func (s *approvalRecords) config() *loop.DetachedApprovals {
	return &loop.DetachedApprovals{
		Create: func(_ context.Context, a loop.DetachedApproval) error {
			if s.onCreate != nil {
				s.onCreate(a)
			}
			s.mu.Lock()
			defer s.mu.Unlock()
			if s.records == nil {
				s.records = map[string]loop.DetachedApproval{}
			}
			s.creates++
			if _, exists := s.records[a.Request.ID]; exists {
				return nil
			}
			restored, err := roundTripApproval(a)
			if err == nil {
				s.records[a.Request.ID] = restored
			}
			return err
		},
		Commit: func(_ context.Context, expected uint64, next loop.DetachedApproval) error {
			s.mu.Lock()
			defer s.mu.Unlock()
			if current, ok := s.records[next.Request.ID]; !ok || current.Revision != expected {
				return errStaleApproval
			}
			restored, err := roundTripApproval(next)
			if err == nil {
				s.records[next.Request.ID] = restored
			}
			return err
		},
	}
}

func (s *approvalRecords) only(t *testing.T) loop.DetachedApproval {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.records) != 1 {
		t.Fatalf("%d approval records", len(s.records))
	}
	for _, record := range s.records {
		return record.Clone()
	}
	panic("unreachable")
}

func requireApproval() loop.ToolPolicy {
	return loop.ToolPolicyFunc(func(context.Context, loop.ToolPolicyInput) (loop.ToolDecision, error) {
		return loop.ToolDecision{Action: loop.ToolRequireApproval, Code: "external_write"}, nil
	})
}

func approveRecord(record loop.DetachedApproval, command string) agent.DetachedApprovalInput {
	return agent.DetachedApprovalInput{CommandID: command, Decision: loop.ToolApprovalDecision{RequestID: record.Request.ID, Approved: true}}
}

// A chat run with detached approvals finishes its turn with the model's reply.
// Approving afterwards runs the saved call once without another model request
// and honors the run's ToolPolicy override.
func TestAgentDetachedApprovalFinishesTurnThenRunsWithoutModel(t *testing.T) {
	var effects atomic.Int32
	tool := durableTool(t, "send_email", func(context.Context, ai.ToolCall) (string, error) {
		effects.Add(1)
		return "sent", nil
	})
	model := &durableModel{responses: [][]ai.Token{calls("send_email"), response("Tap Approve to send.")}}
	records := &approvalRecords{}
	def := durableDefinition(model, tool)
	def.ToolPolicy = requireApproval()
	def.ToolApprovalResolver = loop.ToolApprovalResolverFunc(func(context.Context, loop.ToolApprovalRequest) (loop.ToolApprovalDecision, error) {
		t.Error("detached approvals called the resolver")
		return loop.ToolApprovalDecision{}, errors.New("unexpected")
	})
	def.ToolApprovalPreparer = loop.ToolApprovalPreparerFunc(func(context.Context, loop.ToolApprovalRequest) (loop.ToolApprovalPreview, error) {
		return loop.ToolApprovalPreview{Summary: "Send an email"}, nil
	})
	def.DetachedApprovals = records.config()
	a := agent.New(def)
	w, err := a.NewRun(context.Background(), agent.RunInput{ID: "run-42", Prompt: modelinput.PromptInput{User: ai.TextParts("email ana")}})
	if err != nil {
		t.Fatal(err)
	}
	requested := 0
	for event := range w.RunEvents(context.Background()) {
		if event.Type == agent.EventToolApprovalRequested {
			requested++
			if event.ToolApproval == nil || event.ToolApproval.Preview == nil || event.ToolApproval.Preview.Summary != "Send an email" {
				t.Fatalf("event: %+v", event.ToolApproval)
			}
		}
		if event.Type == agent.EventPaused || event.Type == agent.EventToolApprovalResolved {
			t.Fatalf("unexpected %s", event.Type)
		}
	}
	result := w.Result()
	if result.Text != "Tap Approve to send." || len(result.Errors) != 0 || requested != 1 || effects.Load() != 0 || model.count() != 2 {
		t.Fatalf("text=%q errors=%v requested=%d effects=%d requests=%d", result.Text, result.Errors, requested, effects.Load(), model.count())
	}
	record := records.only(t)
	if !record.Pending() || record.RunID != "run-42" {
		t.Fatalf("record: %+v", record)
	}

	// The session revoked the permission: the run's override is honored and
	// nothing changes.
	deny := loop.ToolPolicy(loop.ToolPolicyFunc(func(context.Context, loop.ToolPolicyInput) (loop.ToolDecision, error) {
		return loop.ToolDecision{Action: loop.ToolDeny, Reason: "Gmail is disconnected."}, nil
	}))
	input := approveRecord(record, "tap-1")
	input.Execution = &agent.ExecutionOverrides{ToolPolicy: agent.Optional[loop.ToolPolicy]{Set: true, Value: deny}}
	if _, err := a.ResolveDetachedApproval(context.Background(), record, input); !errors.Is(err, loop.ErrToolDenied) || effects.Load() != 0 {
		t.Fatalf("override ignored: %v", err)
	}

	done, err := a.ResolveDetachedApproval(context.Background(), records.only(t), approveRecord(record, "tap-1"))
	if err != nil {
		t.Fatal(err)
	}
	if effects.Load() != 1 || model.count() != 2 || done.Disposition != loop.InvocationCompleted || done.Result.Text() != "sent" {
		t.Fatalf("effects=%d requests=%d record=%+v", effects.Load(), model.count(), done)
	}
	again, err := a.ResolveDetachedApproval(context.Background(), done, approveRecord(record, "tap-1"))
	if err != nil || effects.Load() != 1 || again.Revision != done.Revision {
		t.Fatalf("redelivery ran again: %v %d", err, effects.Load())
	}
}

// A durable run saves the request with its invocation before creating the
// record, so recovery creates the same request again, and the call never runs
// within the run even when policy later allows it.
func TestDurableDetachedApprovalSurvivesRecovery(t *testing.T) {
	var effects atomic.Int32
	var seen []loop.Invocation
	var mu sync.Mutex
	tool := durableTool(t, "write", func(ctx context.Context, _ ai.ToolCall) (string, error) {
		effects.Add(1)
		inv, _ := loop.InvocationFromContext(ctx)
		mu.Lock()
		seen = append(seen, inv)
		mu.Unlock()
		return "done", nil
	})
	store := &checkpointStore{}
	records := &approvalRecords{}
	records.onCreate = func(a loop.DetachedApproval) {
		marker := pending(store.load()).Invocations[0].DetachedApproval
		if marker == nil || marker.ID != a.Request.ID {
			t.Error("record created before the checkpoint saved its request")
		}
		if a.Invocation == nil || a.Invocation.StageID != agent.PrimaryStageID || a.Invocation.InvocationID != pending(store.load()).Invocations[0].ID || a.RunID != "logical-run" {
			t.Errorf("record identity: %+v", a.Invocation)
		}
	}
	// The first execution crashes before its synthetic result is saved.
	crash := true
	store.hook = func(next agent.Checkpoint) error {
		if p := pending(next); crash && p != nil && p.Invocations[0].Disposition == loop.InvocationCompleted {
			return errStore
		}
		return nil
	}
	def := durableDefinition(&durableModel{responses: [][]ai.Token{calls("write")}}, tool)
	def.ToolPolicy = requireApproval()
	def.DetachedApprovals = records.config()
	if _, err := newDurableRun(t, agent.New(def), store).Run(context.Background()); !errors.Is(err, loop.ErrCheckpointCommit) {
		t.Fatal(err)
	}
	cp := store.load()
	marker := pending(cp).Invocations[0].DetachedApproval
	if marker == nil || records.creates != 1 || effects.Load() != 0 {
		t.Fatalf("marker=%v creates=%d effects=%d", marker, records.creates, effects.Load())
	}
	// Library versions without detached approvals reject the handoff's
	// continuation instead of running the call.
	if version := cp.Stages[0].Continuation.Version; version != 2 {
		t.Fatalf("continuation version %d", version)
	}
	// A detached request is not a deferred approval: Resume cannot decide it.
	if _, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{CommandID: "approve", Approvals: []loop.ToolApprovalDecision{{RequestID: marker.ID, Approved: true}}}, store.durability()); !errors.Is(err, loop.ErrContinuation) {
		t.Fatal(err)
	}

	crash = false
	def.Model = &durableModel{responses: [][]ai.Token{response("Tap Approve.")}}
	// Policy now allows the call; the saved handoff still wins.
	def.ToolPolicy = loop.ToolPolicyFunc(func(context.Context, loop.ToolPolicyInput) (loop.ToolDecision, error) {
		return loop.ToolDecision{Action: loop.ToolAllow}, nil
	})
	resumed, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability())
	if err != nil {
		t.Fatal(err)
	}
	result := runDurable(t, resumed)
	if result.Status != agent.StatusSucceeded || result.Text != "Tap Approve." || effects.Load() != 0 {
		t.Fatalf("status=%s text=%q effects=%d", result.Status, result.Text, effects.Load())
	}
	record := records.only(t)
	if records.creates != 2 || record.Request.ID != marker.ID || !record.Pending() {
		t.Fatalf("creates=%d record=%+v", records.creates, record)
	}
	if version := store.load().Stages[0].Continuation.Version; version != 2 {
		t.Fatalf("resumed continuation version %d", version)
	}
	final := store.load().Stages[0].Continuation.Generations
	invocation := final[len(final)-2].Invocations[0]
	if invocation.Result == nil || invocation.Result.IsError || invocation.Execution.State != loop.ToolNotStarted {
		t.Fatalf("saved outcome: %+v", invocation)
	}

	done, err := agent.New(def).ResolveDetachedApproval(context.Background(), record, approveRecord(record, "tap-1"))
	if err != nil || effects.Load() != 1 || done.Result.Text() != "done" {
		t.Fatalf("err=%v effects=%d", err, effects.Load())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 1 || seen[0].InvocationID != invocation.ID || seen[0].RunID != "logical-run" || seen[0].StageID != agent.PrimaryStageID || seen[0].Attempt != 1 {
		t.Fatalf("handler identity: %+v", seen)
	}
}

// Steering that cancels the call while its approval is prepared replaces the
// handoff in the commit that adds it. The continuation keeps version 2 without
// a handoff, and every stored checkpoint stays valid for Resume.
func TestSteeringRacingDetachedHandoffKeepsCheckpointsValid(t *testing.T) {
	var w *agent.Workflow
	tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) {
		t.Error("canceled call ran")
		return "", nil
	})
	model := &durableModel{responses: [][]ai.Token{calls("write"), response("replanned")}}
	records := &approvalRecords{}
	def := durableDefinition(model, tool)
	def.ToolPolicy = requireApproval()
	def.DetachedApprovals = records.config()
	def.ToolApprovalPreparer = loop.ToolApprovalPreparerFunc(func(context.Context, loop.ToolApprovalRequest) (loop.ToolApprovalPreview, error) {
		steer(t, w, "replan", "use the new address", agent.CancelUnstartedTools)
		return loop.ToolApprovalPreview{Summary: "Write"}, nil
	})
	store := &checkpointStore{}
	raced := false
	store.hook = func(next agent.Checkpoint) error {
		if err := next.Validate(); err != nil {
			t.Errorf("checkpoint %d is invalid: %v", next.Revision, err)
		}
		c := next.Stages[0].Continuation
		if c.Version == 2 && c.Pending != nil && len(c.Pending.Invocations) == 1 && c.Pending.Invocations[0].CanceledBySteering && c.Pending.Invocations[0].DetachedApproval == nil {
			raced = true
		}
		return nil
	}
	w = newDurableRun(t, agent.New(def), store)
	result := runDurable(t, w)
	if result.Status != agent.StatusSucceeded || result.Text != "replanned" || !raced || records.creates != 0 {
		t.Fatalf("status=%s text=%q raced=%v creates=%d", result.Status, result.Text, raced, records.creates)
	}
	if err := store.load().Validate(); err != nil {
		t.Fatal(err)
	}
}

// runCountingRequests runs w to its end and lists the request IDs of its
// approval request events.
func runCountingRequests(t *testing.T, w *agent.Workflow) (agent.WorkflowResult, []string) {
	t.Helper()
	var requested []string
	for event := range w.RunEvents(context.Background()) {
		if event.Type == agent.EventToolApprovalRequested {
			id := ""
			if event.ToolApproval != nil {
				id = event.ToolApproval.ID
			}
			requested = append(requested, id)
		}
	}
	result, err := w.Wait()
	if err != nil {
		t.Fatal(err)
	}
	return result, requested
}

// A pause requested while policy or the approval preparer runs stops the batch
// before anything is handed off, so Resume evaluates the call again.
func TestPauseBeforeDetachedHandoffSavesNothing(t *testing.T) {
	for _, during := range []string{"policy", "preparer"} {
		t.Run(during, func(t *testing.T) {
			var effects atomic.Int32
			tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) { effects.Add(1); return "done", nil })
			records := &approvalRecords{}
			var w *agent.Workflow
			def := durableDefinition(&durableModel{responses: [][]ai.Token{calls("write"), response("written")}}, tool)
			def.DetachedApprovals = records.config()
			def.ToolPolicy = loop.ToolPolicyFunc(func(context.Context, loop.ToolPolicyInput) (loop.ToolDecision, error) {
				if during == "policy" {
					_ = w.RequestPause()
				}
				return loop.ToolDecision{Action: loop.ToolRequireApproval, Code: "external_write"}, nil
			})
			def.ToolApprovalPreparer = loop.ToolApprovalPreparerFunc(func(context.Context, loop.ToolApprovalRequest) (loop.ToolApprovalPreview, error) {
				if during == "preparer" {
					_ = w.RequestPause()
				}
				return loop.ToolApprovalPreview{Summary: "Write"}, nil
			})
			store := &checkpointStore{}
			w = newDurableRun(t, agent.New(def), store)
			result, requested := runCountingRequests(t, w)
			if result.Status != agent.StatusPaused || len(requested) != 0 || records.creates != 0 || effects.Load() != 0 {
				t.Fatalf("status=%s requested=%v creates=%d effects=%d", result.Status, requested, records.creates, effects.Load())
			}
			cp := store.load()
			if err := cp.Validate(); err != nil {
				t.Fatal(err)
			}
			inv := pending(cp).Invocations[0]
			if inv.DetachedApproval != nil || inv.Execution.ApprovalID != "" || inv.Disposition != loop.InvocationPlanned {
				t.Fatalf("invocation: %+v", inv)
			}
			// Nothing was handed off, so library versions without detached
			// approvals can still resume the run.
			if version := cp.Stages[0].Continuation.Version; version != 1 {
				t.Fatalf("continuation version %d", version)
			}
			def.ToolPolicy = loop.ToolPolicyFunc(func(context.Context, loop.ToolPolicyInput) (loop.ToolDecision, error) {
				return loop.ToolDecision{Action: loop.ToolAllow}, nil
			})
			resumed, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability())
			if err != nil {
				t.Fatal(err)
			}
			result = runDurable(t, resumed)
			if result.Status != agent.StatusSucceeded || result.Text != "written" || effects.Load() != 1 || records.creates != 0 {
				t.Fatalf("status=%s text=%q effects=%d creates=%d", result.Status, result.Text, effects.Load(), records.creates)
			}
		})
	}
}

// A pause observed after the handoff is saved stops before its record is
// created, also when a resumed execution restored the handoff. The next Resume
// creates and announces the saved request.
func TestPauseAfterDetachedHandoffCreatesOnResume(t *testing.T) {
	var reads atomic.Int32
	write := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) {
		t.Error("handed-off call ran")
		return "", nil
	})
	read := durableTool(t, "read", func(context.Context, ai.ToolCall) (string, error) { reads.Add(1); return "read", nil })
	records := &approvalRecords{}
	var current *agent.Workflow
	var pauseOnRead atomic.Bool
	def := durableDefinition(&durableModel{responses: [][]ai.Token{calls("write", "read"), response("Tap Approve.")}}, write, read)
	def.DetachedApprovals = records.config()
	def.ToolPolicy = loop.ToolPolicyFunc(func(_ context.Context, input loop.ToolPolicyInput) (loop.ToolDecision, error) {
		if input.Call.Name == "write" {
			return loop.ToolDecision{Action: loop.ToolRequireApproval, Code: "external_write"}, nil
		}
		if pauseOnRead.Load() {
			_ = current.RequestPause()
		}
		return loop.ToolDecision{Action: loop.ToolAllow}, nil
	})
	store := &checkpointStore{}
	var markerID string
	store.hook = func(next agent.Checkpoint) error {
		if p := pending(next); markerID == "" && p != nil && p.Invocations[0].DetachedApproval != nil {
			markerID = p.Invocations[0].DetachedApproval.ID
			_ = current.RequestPause()
		}
		return nil
	}
	saved := func(label string) agent.Checkpoint {
		t.Helper()
		cp := store.load()
		if err := cp.Validate(); err != nil {
			t.Fatal(label, err)
		}
		inv := pending(cp).Invocations[0]
		if inv.DetachedApproval == nil || inv.DetachedApproval.ID != markerID || inv.Disposition != loop.InvocationPlanned || inv.Result != nil || cp.Stages[0].Continuation.Version != 2 {
			t.Fatalf("%s: %+v", label, inv)
		}
		return cp
	}

	current = newDurableRun(t, agent.New(def), store)
	result, requested := runCountingRequests(t, current)
	if result.Status != agent.StatusPaused || len(requested) != 0 || records.creates != 0 || reads.Load() != 0 {
		t.Fatalf("status=%s requested=%v creates=%d reads=%d", result.Status, requested, records.creates, reads.Load())
	}
	cp := saved("pause during the handoff commit")

	pauseOnRead.Store(true)
	var err error
	current, err = agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability())
	if err != nil {
		t.Fatal(err)
	}
	result, requested = runCountingRequests(t, current)
	if result.Status != agent.StatusPaused || len(requested) != 0 || records.creates != 0 || reads.Load() != 0 {
		t.Fatalf("resumed: status=%s requested=%v creates=%d reads=%d", result.Status, requested, records.creates, reads.Load())
	}
	cp = saved("pause in a resumed execution")

	pauseOnRead.Store(false)
	current, err = agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability())
	if err != nil {
		t.Fatal(err)
	}
	result, requested = runCountingRequests(t, current)
	if result.Status != agent.StatusSucceeded || result.Text != "Tap Approve." || len(requested) != 1 || requested[0] != markerID || records.creates != 1 || reads.Load() != 1 {
		t.Fatalf("final: status=%s text=%q requested=%v creates=%d reads=%d", result.Status, result.Text, requested, records.creates, reads.Load())
	}
	record := records.only(t)
	if record.Request.ID != markerID || record.Invocation == nil || record.Invocation.InvocationID != pending(cp).Invocations[0].ID || !record.Pending() {
		t.Fatalf("record: %+v", record)
	}
}

// A pause observed between two creates in one batch stops before the second.
func TestPauseBetweenDetachedCreatesStopsTheBatch(t *testing.T) {
	tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) {
		t.Error("handed-off call ran")
		return "", nil
	})
	records := &approvalRecords{}
	var w *agent.Workflow
	var paused atomic.Bool
	records.onCreate = func(loop.DetachedApproval) {
		if paused.CompareAndSwap(false, true) {
			_ = w.RequestPause()
		}
	}
	def := durableDefinition(&durableModel{responses: [][]ai.Token{calls("write", "write"), response("Tap Approve.")}}, tool)
	def.ToolPolicy = requireApproval()
	def.DetachedApprovals = records.config()
	store := &checkpointStore{}
	w = newDurableRun(t, agent.New(def), store)
	result, requested := runCountingRequests(t, w)
	if result.Status != agent.StatusPaused || len(requested) != 1 || records.creates != 1 {
		t.Fatalf("status=%s requested=%v creates=%d", result.Status, requested, records.creates)
	}
	cp := store.load()
	if err := cp.Validate(); err != nil {
		t.Fatal(err)
	}
	// Both handoffs were saved before the pause, so Resume keeps their IDs.
	var markers []string
	for _, inv := range pending(cp).Invocations {
		if inv.DetachedApproval == nil {
			t.Fatalf("handoff not saved: %+v", inv)
		}
		markers = append(markers, inv.DetachedApproval.ID)
	}
	resumed, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability())
	if err != nil {
		t.Fatal(err)
	}
	result, requested = runCountingRequests(t, resumed)
	if result.Status != agent.StatusSucceeded || !reflect.DeepEqual(requested, markers) || records.creates != 3 || len(records.records) != 2 {
		t.Fatalf("status=%s requested=%v markers=%v creates=%d records=%d", result.Status, requested, markers, records.creates, len(records.records))
	}
	for _, id := range markers {
		if record, ok := records.records[id]; !ok || !record.Pending() {
			t.Fatalf("record %s: %+v", id, record)
		}
	}
}

// Recovery neither calls the model nor runs the tool, so it works when runs
// supply their model through per-run overrides.
func TestRecoverDetachedApprovalNeedsNoModel(t *testing.T) {
	records := &approvalRecords{}
	call := ai.ToolCall{Type: "function", ID: "call-1", Name: "send_email", Args: json.RawMessage(`{}`)}
	dispatched := loop.DetachedApproval{
		Version: loop.DetachedApprovalVersion, Revision: 2, RunID: "run-1",
		Request:     loop.ToolApprovalRequest{ID: "r1", Input: loop.ToolPolicyInput{Call: call}, Decision: loop.ToolDecision{Action: loop.ToolRequireApproval}},
		Disposition: loop.InvocationDispatched, CommandID: "tap-1",
		Decision: &loop.ToolApprovalDecision{RequestID: "r1", Approved: true}, Attempt: 1,
		DispatchID: "d1", DispatchedAt: time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC),
		Execution: loop.ToolExecution{ApprovalID: "r1", State: loop.ToolRunning},
	}
	if err := dispatched.Validate(); err != nil {
		t.Fatal(err)
	}
	records.records = map[string]loop.DetachedApproval{"r1": dispatched}
	def := durableDefinition(nil, durableTool(t, "send_email", func(context.Context, ai.ToolCall) (string, error) {
		t.Error("recovery ran the tool")
		return "", nil
	}))
	def.Model = nil // runs would supply it through Execution.Model
	def.DetachedApprovals = records.config()
	worker := agent.New(def)
	recovered, err := worker.RecoverDetachedApproval(t.Context(), dispatched, loop.ToolRecoveryResolution{InvocationID: "r1", Action: loop.ConfirmNotExecuted})
	if err != nil || !recovered.Pending() || recovered.Revision != 3 || !records.only(t).Pending() || !slices.Equal(records.only(t).RetiredCommandIDs, []string{"tap-1"}) {
		t.Fatalf("err=%v %+v", err, recovered)
	}
	if _, err := worker.ResolveDetachedApproval(t.Context(), recovered, approveRecord(recovered, "tap-2")); !errors.Is(err, loop.ErrModelNotConfigured) {
		t.Fatal("a resolution without a model or override", err)
	}
	def.DetachedApprovals = nil
	bare := agent.New(def)
	if _, err := bare.RecoverDetachedApproval(t.Context(), dispatched, loop.ToolRecoveryResolution{InvocationID: "r1", Action: loop.ConfirmNotExecuted}); !errors.Is(err, loop.ErrDetachedApproval) {
		t.Fatal("recovery without detached storage", err)
	}
}

// A checkpoint with an open detached handoff fails closed before the claim
// when the definition no longer configures detached approvals.
func TestResumeRejectsDetachedHandoffWithoutDetachedApprovals(t *testing.T) {
	tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) {
		t.Error("handler ran")
		return "", nil
	})
	store := &checkpointStore{}
	store.hook = func(next agent.Checkpoint) error {
		if p := pending(next); p != nil && p.Invocations[0].Disposition == loop.InvocationCompleted {
			return errStore
		}
		return nil
	}
	records := &approvalRecords{}
	def := durableDefinition(&durableModel{responses: [][]ai.Token{calls("write")}}, tool)
	def.ToolPolicy = requireApproval()
	def.DetachedApprovals = records.config()
	if _, err := newDurableRun(t, agent.New(def), store).Run(context.Background()); err == nil {
		t.Fatal("expected the crash")
	}
	cp := store.load()
	def.DetachedApprovals = nil
	if _, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{}, store.durability()); !errors.Is(err, agent.ErrDefinitionRevision) {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(cp, store.load()) {
		t.Fatal("rejected resume claimed the checkpoint")
	}
}

func TestDetachedApprovalsRejectDeferredDurability(t *testing.T) {
	def := durableDefinition(&durableModel{}, durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) { return "", nil }))
	def.DetachedApprovals = (&approvalRecords{}).config()
	store := &checkpointStore{}
	durability := store.durability()
	durability.DeferredApprovals = true
	if _, err := agent.New(def).NewRun(context.Background(), agent.RunInput{Durability: &durability}); !errors.Is(err, agent.ErrDurability) {
		t.Fatal(err)
	}
	def.DetachedApprovals = &loop.DetachedApprovals{Create: (&approvalRecords{}).config().Create}
	if _, err := agent.New(def).NewRun(context.Background(), agent.RunInput{}); !errors.Is(err, agent.ErrInvalidExecutionConfig) {
		t.Fatal("incomplete storage accepted", err)
	}
}

// A run paused on a deferred approval resumes when a stage that already
// completed or was skipped now enables detached approvals: that stage only
// replays. The paused stage itself still cannot enable them.
func TestResumeAllowsDetachedApprovalsOnFinishedStages(t *testing.T) {
	var effects atomic.Int32
	tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) { effects.Add(1); return "done", nil })
	approverModel := &durableModel{responses: [][]ai.Token{calls("write"), response("approved")}}
	records := &approvalRecords{}
	build := func(detached ...string) *agent.Agent {
		defs := map[string]*agent.Definition{}
		primary := durableDefinition(&durableModel{responses: [][]ai.Token{response("main")}})
		skipped := durableDefinition(&durableModel{})
		approver := durableDefinition(approverModel, tool)
		approver.ToolPolicy = requireApproval()
		defs["main"], defs["skipped"], defs["approver"] = &primary, &skipped, &approver
		for _, id := range detached {
			defs[id].DetachedApprovals = records.config()
		}
		primary.Middleware = []agent.Middleware{
			agent.NewAgentMiddleware(agent.New(skipped), agent.AgentMiddlewareConfig{ID: "skipped", ShouldRun: func(agent.WorkflowResult) bool { return false }}),
			agent.NewAgentMiddleware(agent.New(approver), agent.AgentMiddlewareConfig{ID: "approver", Output: agent.AppendOutput}),
		}
		return agent.New(primary)
	}
	store := &checkpointStore{}
	durability := store.durability()
	durability.DeferredApprovals = true
	w, err := build().NewRun(context.Background(), agent.RunInput{Durability: &durability})
	if err != nil {
		t.Fatal(err)
	}
	if result := runDurable(t, w); result.Status != agent.StatusPaused {
		t.Fatal(result.Status)
	}
	cp := store.load()
	if cp.ActiveStageID != "approver" || !cp.Stages[0].Complete || !cp.Stages[1].Skipped {
		t.Fatalf("checkpoint: %+v", cp)
	}
	approval := pending(cp).Invocations[0].Approval
	input := agent.ResumeInput{CommandID: "approve", Approvals: []loop.ToolApprovalDecision{{RequestID: approval.ID, Approved: true}}}
	if _, err := build("approver").Resume(context.Background(), cp, input, durability); !errors.Is(err, agent.ErrDurability) {
		t.Fatal("paused stage accepted detached approvals:", err)
	}
	if !reflect.DeepEqual(cp, store.load()) {
		t.Fatal("rejected resume claimed the checkpoint")
	}
	resumed, err := build("main", "skipped").Resume(context.Background(), cp, input, durability)
	if err != nil {
		t.Fatal(err)
	}
	result := runDurable(t, resumed)
	if result.Status != agent.StatusSucceeded || result.Text != "mainapproved" || effects.Load() != 1 || records.creates != 0 {
		t.Fatal(result.Status, result.Text, effects.Load(), records.creates)
	}
}

// Deferred pause/resume is unchanged; a configured preparer refuses invalid
// input without pausing and persists the preview of valid requests.
func TestDeferredApprovalWithPreparer(t *testing.T) {
	var effects atomic.Int32
	tool := durableTool(t, "write", func(context.Context, ai.ToolCall) (string, error) { effects.Add(1); return "done", nil })
	model := &durableModel{responses: [][]ai.Token{calls("write", "write")}}
	def := durableDefinition(model, tool)
	def.ToolPolicy = requireApproval()
	def.ToolApprovalPreparer = loop.ToolApprovalPreparerFunc(func(_ context.Context, request loop.ToolApprovalRequest) (loop.ToolApprovalPreview, error) {
		if request.Input.Call.ID == "a" {
			return loop.ToolApprovalPreview{}, errors.New("recipient is required")
		}
		return loop.ToolApprovalPreview{Summary: "write b", Details: json.RawMessage(`{"id":"b"}`)}, nil
	})
	store := &checkpointStore{}
	durability := store.durability()
	durability.DeferredApprovals = true
	w, err := agent.New(def).NewRun(context.Background(), agent.RunInput{Durability: &durability})
	if err != nil {
		t.Fatal(err)
	}
	if result := runDurable(t, w); result.Status != agent.StatusPaused || effects.Load() != 0 {
		t.Fatal(result.Status)
	}
	cp := store.load()
	invocations := pending(cp).Invocations
	if invocations[0].Approval != nil || invocations[1].Approval == nil || invocations[1].Approval.Preview == nil || invocations[1].Approval.Preview.Summary != "write b" {
		t.Fatalf("approvals: %+v / %+v", invocations[0].Approval, invocations[1].Approval)
	}
	def.Model = &durableModel{responses: [][]ai.Token{response("finished")}}
	resumed, err := agent.New(def).Resume(context.Background(), cp, agent.ResumeInput{CommandID: "approve", Approvals: []loop.ToolApprovalDecision{{RequestID: invocations[1].Approval.ID, Approved: true}}}, durability)
	if err != nil {
		t.Fatal(err)
	}
	result := runDurable(t, resumed)
	if result.Status != agent.StatusSucceeded || effects.Load() != 1 {
		t.Fatal(result.Status, effects.Load())
	}
	generations := store.load().Stages[0].Continuation.Generations
	refused := generations[len(generations)-2].Invocations[0]
	if refused.Result == nil || !refused.Result.IsError || refused.Execution.State != loop.ToolNotStarted {
		t.Fatalf("refusal: %+v", refused)
	}
}
