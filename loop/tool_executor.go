package loop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"time"

	"github.com/Samuelk0nrad/gai"
	"github.com/Samuelk0nrad/gai/ai"
)

type scheduledTool struct {
	restored  bool
	execution ToolExecution
	pending   pendingToolCall
	tool      Tool
	options   ToolOptions
	result    *ToolResult
	// detached is the saved request of a call already handed off as a
	// detached approval. Such a call is never dispatched in the loop.
	detached *ToolApprovalRequest
}

type toolCompletion struct {
	execution ToolExecution
	index     int
	result    *ToolResult
	duration  time.Duration
	err       error
}

// snapshotToolRegistrations captures trusted execution options once per run so
// classification and scheduling cannot observe different mutable provider values.
func snapshotToolRegistrations(tools []Tool) ([]Tool, map[string]ToolOptions, error) {
	snapshots := make([]Tool, len(tools))
	optionsByName := make(map[string]ToolOptions, len(tools))
	for i, tool := range tools {
		if nilImplementation(tool) {
			return nil, nil, fmt.Errorf("%w: tool is nil", ai.ErrInvalidToolDefinition)
		}
		name := tool.Name()
		if _, exists := optionsByName[name]; exists {
			return nil, nil, fmt.Errorf("%w: duplicate tool %q", ai.ErrInvalidToolDefinition, name)
		}
		options, err := optionsForTool(tool)
		if err != nil {
			return nil, nil, err
		}
		optionsByName[name] = options.clone()
		snapshots[i] = &configuredTool{Tool: tool, options: options.clone()}
	}
	return snapshots, optionsByName, nil
}

func validateToolCallBatch(calls []pendingToolCall) error {
	ids := make(map[string]struct{}, len(calls))
	for _, pending := range calls {
		id := pending.call.ID
		if _, exists := ids[id]; exists {
			return fmt.Errorf("%w: duplicate tool call ID %q", ai.ErrInvalidToolCall, id)
		}
		ids[id] = struct{}{}
	}
	return nil
}

// classifyTerminalBatch uses trusted registration metadata to classify the
// complete model-requested batch. Unknown calls do not make a known terminal
// batch ordinary; execution will retain their normal synthetic failures. A
// permissive terminal call mixed with ordinary calls behaves as ordinary, while
// any non-permissive terminal call makes that mixed batch invalid.
func classifyTerminalBatch(calls []pendingToolCall, optionsByName map[string]ToolOptions) (terminal, mixed bool) {
	var ordinary, rejectsOrdinary bool
	for _, pending := range calls {
		options, known := optionsByName[pending.call.Name]
		if !known {
			continue
		}
		if options.Terminal {
			terminal = true
			if !options.AllowNonTerminalCalls {
				rejectsOrdinary = true
			}
		} else {
			ordinary = true
		}
	}
	return terminal && !ordinary, ordinary && rejectsOrdinary
}

func terminalBatchError(iteration Iteration, calls []pendingToolCall) error {
	for _, pending := range calls {
		if pending.partIndex < 0 || pending.partIndex >= len(iteration.Parts) {
			return fmt.Errorf("%w: tool %q has no execution result", ErrTerminalToolBatch, pending.call.Name)
		}
		part := iteration.Parts[pending.partIndex]
		// A detached approval completes its batch: the application shows the
		// approval request and the loop ends without another generation.
		if part.ToolExecution != nil && detachedHandoff(*part.ToolExecution) && part.ToolExecution.Output != ToolOutputRejected && part.ToolResp != nil && part.ToolResp.Err == nil {
			continue
		}
		if part.ToolExecution == nil || part.ToolExecution.State != ToolSucceeded ||
			part.ToolExecution.Output == ToolOutputRejected || part.ToolResp == nil || part.ToolResp.Err != nil {
			state := ToolNotStarted
			if part.ToolExecution != nil {
				state = part.ToolExecution.State
			}
			return fmt.Errorf("%w: tool %q did not succeed (state=%s)", ErrTerminalToolBatch, pending.call.Name, state)
		}
	}
	return nil
}

// reflect.Select accepts at most 65,536 cases; reserve three for completion/context/pause.
const maxToolGuardWaits = 65533

// validateToolGuardCount rejects batches beyond the runtime select-case limit before dispatch.
func validateToolGuardCount(tasks []scheduledTool) error {
	guards := make(map[*ToolGuard]struct{})
	for _, task := range tasks {
		if task.result == nil && task.options.Guard != nil {
			guards[task.options.Guard] = struct{}{}
		}
	}
	if len(guards) > maxToolGuardWaits {
		return fmt.Errorf("%w: batch exceeds %d distinct tool guards", ErrToolExecutionConfig, maxToolGuardWaits)
	}
	return nil
}

// prepareToolCalls copies requests and snapshots registration settings.
func prepareToolCalls(calls []pendingToolCall, tools []Tool) ([]scheduledTool, error) {
	registry := make(map[string]Tool, len(tools))
	options := make(map[string]ToolOptions, len(tools))
	for _, tool := range tools {
		if nilImplementation(tool) {
			return nil, fmt.Errorf("%w: tool is nil", ai.ErrInvalidToolDefinition)
		}
		name := tool.Name()
		if _, exists := registry[name]; exists {
			return nil, fmt.Errorf("%w: duplicate tool %q", ai.ErrInvalidToolDefinition, name)
		}
		opts, err := optionsForTool(tool)
		if err != nil {
			return nil, err
		}
		registry[name], options[name] = tool, opts
	}
	tasks := make([]scheduledTool, len(calls))
	for i, pending := range calls {
		pending.call = pending.call.Clone()
		task := scheduledTool{execution: ToolExecution{State: ToolNotStarted}, pending: pending, tool: registry[pending.call.Name], options: options[pending.call.Name]}
		err := pending.call.Validate()
		if err == nil && !json.Valid(pending.call.Args) {
			err = ErrToolCallMalformed
		}
		if err == nil && task.tool == nil {
			err = fmt.Errorf("%w: %s", ErrToolNotFound, pending.call.Name)
		}
		if err != nil {
			task.result = &ToolResult{Err: err}
		}
		tasks[i] = task
	}
	return tasks, nil
}

// executeToolCalls owns all iteration writes. Only admitted work gets a worker;
// queued calls and shared-guard waiters never occupy goroutines or worker slots.
func (l *Loop) executeToolCalls(ctx context.Context, iteration *Iteration, calls []pendingToolCall, tools []Tool, events chan<- Event, iterationCount, attemptID, retryCount int) error {
	if err := l.ToolExecution.Validate(); err != nil {
		return err
	}
	tasks, err := prepareToolCalls(calls, tools)
	if err != nil {
		return err
	}
	if l.durable != nil {
		if err := l.durable.prepareTasks(tasks); err != nil {
			return err
		}
		if err := l.durable.restoreDetached(tasks, l.DetachedApprovals != nil); err != nil {
			return err
		}
	}
	preflightErr := l.preflightToolPolicies(ctx, tasks, events, iterationCount, attemptID, retryCount)
	if preflightErr == nil {
		switch {
		case l.durable != nil && l.durable.control.DeferredApprovals:
			preflightErr = l.durable.deferredApprovals(ctx, l, tasks, events, iterationCount, attemptID, retryCount)
		case l.DetachedApprovals != nil:
			preflightErr = l.detachedToolApprovals(ctx, tasks, events, iterationCount, attemptID, retryCount)
		default:
			preflightErr = l.preflightToolApprovals(ctx, tasks, events, iterationCount, attemptID, retryCount)
		}
	}
	for _, task := range tasks {
		iteration.Parts[task.pending.partIndex].ToolExecution = cloneToolExecution(&task.execution)
	}
	if preflightErr != nil {
		return preflightErr
	}
	if err := validateToolGuardCount(tasks); err != nil {
		return err
	}
	workerCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	limit := l.ToolExecution.MaxConcurrent
	if limit == 0 || limit > len(tasks) {
		limit = len(tasks)
	}
	completions := make(chan toolCompletion, limit)
	pending := make([]int, len(tasks))
	for i := range pending {
		pending[i] = i
	}
	active := 0
	busy := map[string]bool{}
	var firstErr error
	fail := func(err error) {
		if firstErr == nil {
			firstErr = err
			if !errors.Is(err, ErrCheckpointCommit) {
				cancel()
			}
		}
	}
	publish := func(done toolCompletion) {
		task := tasks[done.index]
		if l.durable != nil && !task.restored {
			// A handler that stopped because the batch was canceled or timed out
			// was interrupted, unlike one that hit its own tool timeout.
			interrupted := task.result == nil && workerCtx.Err() != nil &&
				(done.execution.State == ToolCanceled || done.execution.State == ToolTimedOut)
			if err := l.durable.completed(ctx, done, interrupted); err != nil {
				fail(err)
			}
			// Steering may cancel a call refused without a handler while its
			// result is processed. The saved cancellation is its outcome.
			if l.durable.canceledBySteering(done.index) {
				inv := l.durable.state.Pending.Invocations[done.index]
				done.result = restoredResult(inv.Result)
				done.execution = inv.Execution
				done.err = nil
			}
		}
		iteration.Parts[task.pending.partIndex].ToolResp = done.result
		iteration.Parts[task.pending.partIndex].ToolExecution = cloneToolExecution(&done.execution)
		if task.result != nil {
			outcome, _, safeErr := toolResult(done.result)
			if done.err != nil {
				outcome, safeErr = toolOutcomeProcessing, errObservedToolProcessing
				if done.err == ErrToolPanic {
					outcome, safeErr = toolOutcomePanic, errObservedToolPanic
				}
			}
			status := "success"
			if safeErr != nil {
				status = "error"
			}
			fields := toolObservationFields(task.pending.call, &done.execution, outcome, status, 0)
			fields["invoked"] = false
			gai.EmitObservation(ctx, l.ObservationSink, gai.Observation{
				Name: "loop_tool_finished", Source: "loop:Tool", Err: safeErr, Fields: fields,
			})
		}
		if events != nil && firstErr == nil {
			var event Event
			if done.err != nil {
				event = ToolErrorEvent(iterationCount, attemptID, retryCount, task.pending.call, nil, done.duration, done.err)
			} else {
				event = ToolResultEvent(iterationCount, attemptID, retryCount, task.pending.call, done.result, done.duration)
			}
			event.ToolExecution = cloneToolExecution(&done.execution)
			if err := sendEvent(ctx, events, event); err != nil {
				fail(err)
			}
		}
		if done.err != nil {
			fail(done.err)
		}
	}
	for len(pending) > 0 || active > 0 {
		if err := ctx.Err(); err != nil {
			fail(err)
		}
		var guards []<-chan struct{}
		waitingGuards := map[*ToolGuard]bool{}
		blockedNames := map[string]bool{}
		if firstErr == nil && (l.durable == nil || !l.durable.pausing()) {
			for position := 0; position < len(pending) && active < limit; {
				if l.durable != nil && l.durable.pausing() {
					break
				}
				index := pending[position]
				// A call that steering canceled publishes its saved result. It
				// runs no handler, so it does not wait for its guard.
				if l.durable != nil && !tasks[index].restored && l.durable.canceledBySteering(index) {
					tasks[index].restoreSaved(l.durable.state.Pending.Invocations[index])
				}
				task := tasks[index]
				name := task.pending.call.Name
				if task.options.Serial && (busy[name] || blockedNames[name]) {
					position++
					continue
				}
				// Synthetic refusals do not use the handler's shared resource.
				// Keep local Serial/capacity rules for their result processors.
				guard := task.options.Guard
				if task.result != nil {
					guard = nil
				}
				release, changed := guard.tryAcquire()
				if release == nil {
					if !waitingGuards[guard] {
						guards = append(guards, changed)
						waitingGuards[guard] = true
					}
					if task.options.Serial {
						blockedNames[name] = true
					}
					position++
					continue
				}
				if err := ctx.Err(); err != nil {
					release()
					fail(err)
					break
				}
				dispatched := false
				if l.durable != nil && !task.restored {
					err := l.durable.beforeDispatch(ctx, index, task.execution, task.result != nil)
					switch {
					case errors.Is(err, errCanceledBySteering):
						// Steering resolved the call. Publish its saved result
						// without running the handler or the result processor.
						tasks[index].restoreSaved(l.durable.state.Pending.Invocations[index])
						task = tasks[index]
					case err != nil:
						release()
						if !isPause(err) {
							fail(err)
						}
					default:
						dispatched = task.result == nil
					}
					if err != nil && !task.restored {
						break
					}
				}
				// abandon stops before the handler starts. An acknowledged dispatch
				// is reverted, because the handler provably never ran.
				abandon := func(err error) {
					release()
					if dispatched {
						if undoErr := l.durable.abandonDispatch(ctx, index); undoErr != nil {
							err = errors.Join(err, undoErr)
						}
					}
					fail(err)
				}
				if events != nil && task.result == nil {
					if err := sendEvent(ctx, events, ToolStartEvent(iterationCount, attemptID, retryCount, task.pending.call)); err != nil {
						abandon(err)
						break
					}
				}
				if err := ctx.Err(); err != nil {
					abandon(err)
					break
				}
				pending = append(pending[:position], pending[position+1:]...)
				active++
				if task.options.Serial {
					busy[name] = true
				}
				invocationCtx := workerCtx
				if l.durable != nil {
					invocationCtx = context.WithValue(workerCtx, invocationKey{}, l.durable.invocation(index))
				}
				go func(index int, task scheduledTool, release func(), invocationCtx context.Context) {
					done := toolCompletion{index: index, execution: task.execution}
					defer func() {
						if recover() != nil {
							done.result = nil
							done.err = ErrToolPanic
							done.execution.Output = ToolOutputRejected
							if done.execution.State == ToolRunning {
								done.execution.State = ToolFailed
							}
						}
						release()
						completions <- done
					}()
					if task.restored {
						done.result = task.result
						return
					}
					if task.result != nil {
						done.result, done.err = processUninvoked(invocationCtx, task, l.resultProcessor())
						done.execution.Output = outputState(*task.result, done.result)
						return
					}
					timeout := l.ToolExecution.DefaultTimeout
					if task.options.Timeout != nil {
						timeout = *task.options.Timeout
					}
					done.result, done.duration, done.err = processObservedToolExecution(invocationCtx, ToolPolicyInput{Call: task.pending.call, Traits: task.options.Traits}, []Tool{task.tool}, l.resultProcessor(), timeout, &done.execution, l.ObservationSink)
				}(index, task, release, invocationCtx)
			}
		}
		if firstErr != nil {
			pending = nil
		}
		if active == 0 && l.durable != nil && l.durable.pausing() && firstErr == nil {
			return ErrPaused
		}
		if active == 0 && len(pending) == 0 {
			break
		}
		cases := []reflect.SelectCase{{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(completions)}}
		steering := -1
		if firstErr == nil {
			cases = append(cases, reflect.SelectCase{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(ctx.Done())})
			if l.durable != nil && !l.durable.pausing() && l.durable.control.PauseSignal != nil {
				cases = append(cases, reflect.SelectCase{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(l.durable.control.PauseSignal)})
			}
			if l.durable != nil && l.durable.control.SteeringSignal != nil {
				steering = len(cases)
				cases = append(cases, reflect.SelectCase{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(l.durable.control.SteeringSignal)})
			}
			for _, guard := range guards {
				cases = append(cases, reflect.SelectCase{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(guard)})
			}
		}
		selected, value, _ := reflect.Select(cases)
		if selected == steering {
			// Steering canceled calls that may be waiting here; take it so
			// they resolve now.
			l.durable.takeSteering(SteeringOpen)
			continue
		}
		if selected != 0 {
			continue
		}
		done := value.Interface().(toolCompletion)
		active--
		if tasks[done.index].options.Serial {
			delete(busy, tasks[done.index].pending.call.Name)
		}
		publish(done)
	}
	if firstErr != nil {
		return firstErr
	}
	for index, task := range tasks {
		result := iteration.Parts[task.pending.partIndex].ToolResp
		if result == nil {
			continue
		}
		output := result.canonical(task.pending.call)
		if l.durable != nil {
			if saved := l.durable.state.Pending.Invocations[index].Result; saved != nil {
				output = *saved
				output.Parts = ai.CloneParts(saved.Parts)
			}
		}
		iteration.Conversation = append(iteration.Conversation, ai.Message{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: &output}}})
	}
	return nil
}

// processUninvoked filters synthetic results without invoking a handler.
func processUninvoked(ctx context.Context, task scheduledTool, processor ToolResultProcessor) (response *ToolResult, processErr error) {
	defer func() {
		if recover() != nil {
			response = nil
			processErr = ErrToolPanic
		}
	}()
	result := *task.result
	// The same processor as for invoked tools, so media a processor adds
	// is adapted for the model too.
	if processor != nil {
		processed, err := processor.Process(ctx, ToolPolicyInput{Call: task.pending.call.Clone(), Traits: task.options.Traits}, result)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", ErrToolResultProcess, err)
		}
		result = processed.normalized()
		if err := validateMedia(result.Media); err != nil {
			return nil, fmt.Errorf("%w: %w", ErrToolResultProcess, err)
		}
	}
	result = preserveToolRefusal(*task.result, result)
	return &result, nil
}

func (l *Loop) preflightToolPolicies(ctx context.Context, tasks []scheduledTool, events chan<- Event, iteration, attempt, retry int) error {
	for i := range tasks {
		task := &tasks[i]
		if err := ctx.Err(); err != nil {
			return err
		}
		// A detached handoff keeps its saved decision: re-evaluating policy
		// could run a call whose approval request is still open.
		if task.result != nil || task.restored || task.detached != nil {
			continue
		}
		decision := ToolDecision{Action: ToolAllow}
		if l.ToolPolicy != nil {
			var err error
			decision, err = evaluateToolPolicy(ctx, l.ToolPolicy, ToolPolicyInput{Call: task.pending.call, Traits: task.options.Traits})
			if err != nil {
				return err
			}
		}
		task.execution.Decision = decision
		if l.ToolPolicy != nil && events != nil {
			event := Event{Type: EventToolDecision, IterationCount: iteration, AttemptID: attempt, RetryCount: retry, ToolCall: &task.pending.call, ToolExecution: cloneToolExecution(&task.execution)}
			if err := sendEvent(ctx, events, event); err != nil {
				return err
			}
		}
		switch decision.Action {
		case ToolDeny:
			task.result = &ToolResult{Err: decisionError(decision, ErrToolDenied)}
		case ToolRequireApproval:
			task.result = &ToolResult{Err: decisionError(decision, ErrToolApprovalRequired)}
		}
	}
	return nil
}
func decisionError(decision ToolDecision, kind error) error {
	if decision.Reason == "" {
		return kind
	}
	return safeToolError{text: decision.Reason, kind: kind}
}
