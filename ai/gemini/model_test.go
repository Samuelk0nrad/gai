package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Samuelk0nrad/gai"
	"github.com/Samuelk0nrad/gai/ai"
	"github.com/Samuelk0nrad/gai/internal/obstest"
	"google.golang.org/genai"
)

func TestModelDescriptorRejectsUnknownReasoningEffortBeforeTransport(t *testing.T) {
	requests := 0
	ts := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { requests++ }))
	defer ts.Close()
	p := New("test-key", nil)
	p.baseURL = ts.URL
	m, err := p.Model(Gemini2_5Flash)
	if err != nil {
		t.Fatal(err)
	}
	_, err = any(m).(ai.ModelGenerator).Generate(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "")}, Reasoning: ai.ReasoningConfig{Effort: ai.ReasoningEffort("maximum")}})
	if !errors.Is(err, ai.ErrUnsupportedCapability) || requests != 0 {
		t.Fatalf("Generate error = %v, requests = %d; want local unsupported error and no request", err, requests)
	}
}

func TestModelGenerateStreamEmitsCompletionForIdentityMetadata(t *testing.T) {
	recorder := obstest.Install(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Fatalf("method = %s, want POST", r.Method)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"responseId\":\"resp_1\",\"modelVersion\":\"gemini-test\"}\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hello\"}]}}]}\n\n"))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatal(err)
	}

	var completion *ai.Completion
	for token := range model.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		if token.Err != nil {
			t.Fatalf("unexpected stream error: %v", token.Err)
		}
		if token.Type() == ai.TokenTypeCompletion {
			completion = token.Completion
		}
	}
	if completion == nil || completion.Provider != "gemini" || completion.RequestID != "resp_1" || completion.Model != "gemini-test" || !json.Valid(completion.Raw) {
		t.Fatalf("completion = %#v", completion)
	}
	var raw struct {
		ResponseID string `json:"responseId"`
	}
	if err := json.Unmarshal(completion.Raw, &raw); err != nil {
		t.Fatalf("unmarshal completion raw: %v", err)
	}
	if raw.ResponseID != "resp_1" {
		t.Fatalf("completion raw responseId = %q, want resp_1", raw.ResponseID)
	}
	attrs := obstest.Attributes(obstest.RequireGenerationSpans(t, recorder, 1)[0])
	if attrs["gen_ai.provider.name"].AsString() != "gcp.gemini" || attrs["ai.provider"].AsString() != "gemini" || !attrs["gai.gen_ai.streaming"].AsBool() || attrs["gen_ai.response.id"].AsString() != "resp_1" {
		t.Fatalf("generation attrs = %#v", attrs)
	}
}

func TestGenerateAndStreamRejectMaxTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		response := `{"responseId":"resp_limited","modelVersion":"gemini-test","candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3}}`
		if strings.Contains(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: " + response + "\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(response))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatal(err)
	}
	response, err := any(model).(ai.ModelGenerator).Generate(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}})
	var terminal *ai.TerminalError
	if response != nil || !errors.As(err, &terminal) || terminal.Provider != "gemini" || terminal.Reason != "MAX_TOKENS" {
		t.Fatalf("Generate response = %#v, error = %#v", response, err)
	}

	var tokens []ai.Token
	for token := range model.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		tokens = append(tokens, token)
	}
	if len(tokens) != 3 || tokens[0].Text() != "partial" || tokens[1].Type() != ai.TokenTypeCompletion || tokens[1].Completion.FinishReason != "MAX_TOKENS" || tokens[1].Completion.Usage.OutputTokens != 3 || tokens[2].Type() != ai.TokenTypeErr {
		t.Fatalf("tokens = %#v", tokens)
	}
	terminal = nil
	if !errors.As(tokens[2].Err, &terminal) || terminal.Provider != "gemini" || terminal.Reason != "MAX_TOKENS" {
		t.Fatalf("stream error = %#v", tokens[2].Err)
	}
}

func TestGenerateAndStreamRejectBlockedPrompt(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		response := `{"responseId":"resp_blocked","modelVersion":"gemini-test","promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":5,"totalTokenCount":5}}`
		if strings.Contains(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: " + response + "\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(response))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatal(err)
	}
	response, err := any(model).(ai.ModelGenerator).Generate(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}})
	var terminal *ai.TerminalError
	if response != nil || !errors.As(err, &terminal) || terminal.Provider != "gemini" || terminal.Reason != "SAFETY" {
		t.Fatalf("Generate response = %#v, error = %#v", response, err)
	}

	var tokens []ai.Token
	for token := range model.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		tokens = append(tokens, token)
	}
	if len(tokens) != 2 || tokens[0].Type() != ai.TokenTypeCompletion || tokens[0].Completion.FinishReason != "SAFETY" || tokens[0].Completion.Usage.InputTokens != 5 || tokens[1].Type() != ai.TokenTypeErr {
		t.Fatalf("tokens = %#v", tokens)
	}
	terminal = nil
	if !errors.As(tokens[1].Err, &terminal) || terminal.Provider != "gemini" || terminal.Reason != "SAFETY" {
		t.Fatalf("stream error = %#v", tokens[1].Err)
	}
}

func TestModelGenerateStreamPreservesCompletionBeforeError(t *testing.T) {
	recorder := obstest.Install(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"responseId\":\"resp_before_error\",\"modelVersion\":\"gemini-resolved\"}\n\n"))
		_, _ = w.Write([]byte("data: {not-json}\n\n"))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatal(err)
	}

	var completionCount int
	var streamError error
	for token := range model.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		if token.Type() == ai.TokenTypeCompletion {
			completionCount++
		}
		if token.Type() == ai.TokenTypeErr {
			streamError = token.Err
		}
	}
	if streamError == nil || completionCount != 0 {
		t.Fatalf("stream error = %v, completion count = %d", streamError, completionCount)
	}
	span := obstest.RequireGenerationSpans(t, recorder, 1)[0]
	attrs := obstest.Attributes(span)
	if span.Status().Code.String() != "Error" || attrs["gen_ai.response.id"].AsString() != "resp_before_error" || attrs["gen_ai.response.model"].AsString() != "gemini-resolved" {
		t.Fatalf("generation status = %s, attrs = %#v", span.Status().Code, attrs)
	}
}

func TestMapFunctionCall(t *testing.T) {
	got, err := mapFunctionCall(&genai.FunctionCall{
		ID:   "call_1",
		Name: "echo_tool",
		Args: map[string]any{
			"query": "hello",
		},
	})
	if err != nil {
		t.Fatalf("mapFunctionCall error: %v", err)
	}

	if got.ID != "call_1" {
		t.Fatalf("expected provider tool id, got %q", got.ID)
	}
	if got.Type != "function" {
		t.Fatalf("expected tool call type=function, got %q", got.Type)
	}
	if got.Name != "echo_tool" {
		t.Fatalf("expected tool name to be function name, got %q", got.Name)
	}

	var args map[string]any
	if err := json.Unmarshal(got.Args, &args); err != nil {
		t.Fatalf("unmarshal args: %v", err)
	}
	if args["query"] != "hello" {
		t.Fatalf("unexpected args: %#v", args)
	}
}

func TestNativeContentsMapUserPayload(t *testing.T) {
	contents, err := nativeContents(ai.AIRequest{Messages: []ai.Message{{Role: ai.RoleUser, Parts: []ai.ContentPart{{Kind: ai.ContentText, Text: "initial request"}}}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(contents) != 1 || contents[0].Role != genai.RoleUser || len(contents[0].Parts) != 1 || contents[0].Parts[0].Text != "initial request" {
		t.Fatalf("contents = %#v", contents)
	}
}

func TestNativeContentsAllowsFunctionNameAfterResult(t *testing.T) {
	contents, err := nativeContents(ai.AIRequest{Messages: []ai.Message{
		{Role: ai.RoleAssistant, Parts: []ai.ContentPart{{Kind: ai.ContentToolCall, ToolCall: &ai.ToolCall{Type: "function", ID: "call_1", Name: "echo", Args: json.RawMessage(`{"message":"first"}`)}}}},
		{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: &ai.ToolResult{ToolCallID: "call_1", Name: "echo", Parts: []ai.ContentPart{{Kind: ai.ContentText, Text: "first"}}}}}},
		{Role: ai.RoleAssistant, Parts: []ai.ContentPart{{Kind: ai.ContentToolCall, ToolCall: &ai.ToolCall{Type: "function", ID: "call_2", Name: "echo", Args: json.RawMessage(`{"message":"second"}`)}}}},
	}})
	if err != nil {
		t.Fatalf("nativeContents error: %v", err)
	}
	if len(contents) != 3 {
		t.Fatalf("expected three contents, got %#v", contents)
	}
}

func TestNativeContentsPreservesThoughtSignatureOnFunctionCall(t *testing.T) {
	signature := []byte("opaque-thought-signature")
	contents, err := nativeContents(ai.AIRequest{Messages: []ai.Message{
		{Role: ai.RoleAssistant, Parts: []ai.ContentPart{{Kind: ai.ContentToolCall, ToolCall: &ai.ToolCall{Type: "function",
			ID:   "call_1",
			Name: "echo", Args: json.RawMessage(`{"message":"hello"}`), Extensions: thoughtExtensions(signature),
		}}}},
		{Role: ai.RoleTool, Parts: []ai.ContentPart{{Kind: ai.ContentToolResult, ToolResult: &ai.ToolResult{ToolCallID: "call_1", Name: "echo", Parts: []ai.ContentPart{{Kind: ai.ContentText, Text: "hello"}}}}}},
	}})
	if err != nil {
		t.Fatalf("nativeContents error: %v", err)
	}
	if got := contents[0].Parts[0].ThoughtSignature; string(got) != string(signature) {
		t.Fatalf("thought signature = %q, want %q", got, signature)
	}
}

func TestGenerateEmitsObservationOnGenerationFailure(t *testing.T) {
	recorder := obstest.Install(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, `{"error":{"code":429,"message":"generation failed"}}`, http.StatusTooManyRequests)
	}))
	defer server.Close()

	var events []gai.Observation
	provider := New("test-api-key", gai.ObservationSinkFunc(func(_ context.Context, event gai.Observation) {
		events = append(events, event)
	}))
	provider.httpClient = server.Client()
	provider.baseURL = server.URL
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatalf("Model error: %v", err)
	}

	_, err = any(model).(ai.ModelGenerator).Generate(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}})
	if err == nil {
		t.Fatal("Generate error = nil, want API error")
	}
	found := false
	for _, event := range events {
		if event.Name == "gemini_generate_content_failed" && event.Err == nil && event.Fields["outcome"] == "error" {
			found = true
		}
	}
	if !found {
		t.Fatalf("gemini_generate_content_failed event not emitted: %#v", events)
	}
	spans := obstest.RequireGenerationSpans(t, recorder, 1)
	if spans[0].Status().Code.String() != "Error" {
		t.Fatalf("generation status = %s", spans[0].Status().Code)
	}
	attrs := obstest.Attributes(spans[0])
	if attrs["http.response.status_code"].AsInt64() != http.StatusTooManyRequests {
		t.Fatalf("HTTP status attribute = %d, want %d", attrs["http.response.status_code"].AsInt64(), http.StatusTooManyRequests)
	}
}

func TestModelGenerateStreamRecordsAPIErrorStatus(t *testing.T) {
	recorder := obstest.Install(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, `{"error":{"code":429,"message":"rate limited"}}`, http.StatusTooManyRequests)
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.httpClient = server.Client()
	provider.baseURL = server.URL
	model, err := provider.Model("gemini-test")
	if err != nil {
		t.Fatalf("Model error: %v", err)
	}

	var streamErr error
	for token := range model.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		if token.Type() == ai.TokenTypeErr {
			streamErr = token.Err
		}
	}
	if streamErr == nil {
		t.Fatal("stream error = nil, want API error")
	}
	var providerErr *ai.ProviderError
	if !errors.As(streamErr, &providerErr) || providerErr.Kind != ai.ProviderErrorRateLimited || providerErr.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("stream error = %#v, want classified rate-limit error", streamErr)
	}
	span := obstest.RequireGenerationSpans(t, recorder, 1)[0]
	attrs := obstest.Attributes(span)
	if attrs["http.response.status_code"].AsInt64() != http.StatusTooManyRequests {
		t.Fatalf("HTTP status attribute = %d, want %d", attrs["http.response.status_code"].AsInt64(), http.StatusTooManyRequests)
	}
}

func TestMapFunctionCallEmptyName(t *testing.T) {
	if _, err := mapFunctionCall(&genai.FunctionCall{ID: "call_1"}); err == nil {
		t.Fatal("expected error for empty function name")
	}
}

func TestMarshalArgsNilDefaultsToObject(t *testing.T) {
	raw, err := marshalArgs(nil)
	if err != nil {
		t.Fatalf("marshalArgs error: %v", err)
	}
	if string(raw) != "{}" {
		t.Fatalf("expected {}, got %s", string(raw))
	}
}

func TestBuildTextToken(t *testing.T) {
	tok := buildTextToken(&genai.Part{Text: "hello"})
	if tok.Type() != ai.TokenTypeText {
		t.Fatalf("expected text token, got %s", tok.Type())
	}
	if err := tok.Validate(); err != nil {
		t.Fatal(err)
	}
	if tok.Text() != "hello" {
		t.Fatalf("expected canonical text, got %q", tok.Text())
	}
}

func TestBuildThoughtToken(t *testing.T) {
	tok := buildTextToken(&genai.Part{Text: "thinking", Thought: true})
	if tok.Type() != ai.TokenTypeThought {
		t.Fatalf("expected thought token, got %s", tok.Type())
	}
	if tok.Text() != "thinking" {
		t.Fatalf("expected canonical reasoning, got %q", tok.Text())
	}
}

func TestBuildGenerateContentConfigMapsCapabilities(t *testing.T) {
	cfg, err := buildGenerateContentConfig(ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "")}, MaxTokens: 64,
		Tools: []ai.ToolDefinition{
			{
				Type:        "function",
				Name:        "search",
				Description: "Searches documents.",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`),
			},
		},
		ToolChoice: ai.ToolChoice{
			Mode:  ai.ToolChoiceRequired,
			Names: []string{"search"},
		},
		ResponseFormat: ai.ResponseFormat{
			Type:   ai.ResponseFormatJSONSchema,
			Name:   "answer",
			Schema: json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`),
		},
		Reasoning: ai.ReasoningConfig{
			Enabled:         true,
			IncludeThoughts: true,
			BudgetTokens:    128,
			Effort:          ai.ReasoningEffortHigh,
		},
	})
	if err != nil {
		t.Fatalf("buildGenerateContentConfig error: %v", err)
	}

	if cfg.MaxOutputTokens != 64 {
		t.Fatalf("unexpected max output tokens: %d", cfg.MaxOutputTokens)
	}
	if len(cfg.Tools) != 1 || len(cfg.Tools[0].FunctionDeclarations) != 1 {
		t.Fatalf("expected one function declaration, got %#v", cfg.Tools)
	}
	if cfg.Tools[0].FunctionDeclarations[0].Name != "search" {
		t.Fatalf("unexpected function declaration: %#v", cfg.Tools[0].FunctionDeclarations[0])
	}
	if cfg.ToolConfig == nil || cfg.ToolConfig.FunctionCallingConfig == nil {
		t.Fatal("expected function calling config")
	}
	if cfg.ToolConfig.FunctionCallingConfig.Mode != genai.FunctionCallingConfigModeAny {
		t.Fatalf("unexpected function calling mode: %s", cfg.ToolConfig.FunctionCallingConfig.Mode)
	}
	if len(cfg.ToolConfig.FunctionCallingConfig.AllowedFunctionNames) != 1 || cfg.ToolConfig.FunctionCallingConfig.AllowedFunctionNames[0] != "search" {
		t.Fatalf("unexpected allowed functions: %#v", cfg.ToolConfig.FunctionCallingConfig.AllowedFunctionNames)
	}
	if cfg.ResponseMIMEType != "application/json" || cfg.ResponseJsonSchema == nil {
		t.Fatalf("expected JSON response schema, got mime=%q schema=%#v", cfg.ResponseMIMEType, cfg.ResponseJsonSchema)
	}
	if cfg.ThinkingConfig == nil || !cfg.ThinkingConfig.IncludeThoughts {
		t.Fatalf("expected thinking config with included thoughts, got %#v", cfg.ThinkingConfig)
	}
	if cfg.ThinkingConfig.ThinkingBudget == nil || *cfg.ThinkingConfig.ThinkingBudget != 128 {
		t.Fatalf("unexpected thinking budget: %#v", cfg.ThinkingConfig.ThinkingBudget)
	}
	if cfg.ThinkingConfig.ThinkingLevel != genai.ThinkingLevelHigh {
		t.Fatalf("unexpected thinking level: %s", cfg.ThinkingConfig.ThinkingLevel)
	}
}

func TestBuildGenerateContentConfigRejectsUnsupportedToolChoices(t *testing.T) {
	tool := ai.ToolDefinition{
		Type:        "function",
		Name:        "search",
		Description: "Searches documents.",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`),
	}

	tests := []struct {
		name    string
		choice  ai.ToolChoice
		wantErr string
	}{
		{
			name: "auto names unsupported",
			choice: ai.ToolChoice{
				Mode:  ai.ToolChoiceAuto,
				Names: []string{"search"},
			},
			wantErr: "tool choice names require mode",
		},
		{
			name: "none names invalid",
			choice: ai.ToolChoice{
				Mode:  ai.ToolChoiceNone,
				Names: []string{"search"},
			},
			wantErr: "tool choice names require mode",
		},
		{
			name: "unknown mode",
			choice: ai.ToolChoice{
				Mode: "sometimes",
			},
			wantErr: `unsupported tool choice mode "sometimes"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := buildGenerateContentConfig(ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "")}, Tools: []ai.ToolDefinition{tool},
				ToolChoice: tt.choice,
			})
			if err == nil {
				t.Fatal("expected error")
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("expected error containing %q, got %q", tt.wantErr, err.Error())
			}
		})
	}
}

func TestCanonicalResponseProjectsTextReasoningAndToolCalls(t *testing.T) {
	message, err := mapCanonicalResponse(&genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{Text: "visible"},
						{Text: "private", Thought: true},
						{FunctionCall: &genai.FunctionCall{Name: "search", Args: map[string]any{"query": "x"}}},
					},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("mapCanonicalResponse error: %v", err)
	}
	text, reasoning, toolCalls := message.Text(), message.Reasoning(), message.ToolCalls()
	if len(message.Parts) != 3 {
		t.Fatalf("message parts = %#v", message.Parts)
	}
	if text != "visible" {
		t.Fatalf("unexpected text: %q", text)
	}
	if reasoning != "private" {
		t.Fatalf("unexpected reasoning: %q", reasoning)
	}
	if len(toolCalls) != 1 || toolCalls[0].Name != "search" {
		t.Fatalf("unexpected tool calls: %#v", toolCalls)
	}
}

func TestGenerateContentConfigCopiesSharedHTTPOptionsBeforeWrapping(t *testing.T) {
	customized := 0
	shared := &genai.HTTPOptions{
		ExtrasRequestProvider: func(body map[string]any) map[string]any {
			customized++
			body["customized"] = true
			return body
		},
	}
	model := &Model{configHooks: []func(*genai.GenerateContentConfig) error{
		func(config *genai.GenerateContentConfig) error {
			config.HTTPOptions = shared
			return nil
		},
	}}

	configs := make([]*genai.GenerateContentConfig, 2)
	for i, maximum := range []string{"1", "2"} {
		var err error
		configs[i], err = model.generateContentConfig(ai.AIRequest{
			Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "answer")},
			ResponseFormat: ai.ResponseFormat{
				Type:   ai.ResponseFormatJSONSchema,
				Name:   "answer",
				Schema: json.RawMessage(`{"type":"integer","maximum":` + maximum + `}`),
			},
		})
		if err != nil {
			t.Fatalf("generate config %d: %v", i, err)
		}
	}

	if configs[0].HTTPOptions == shared || configs[1].HTTPOptions == shared {
		t.Error("request config retained the caller's shared HTTPOptions pointer")
	}
	if configs[0].HTTPOptions == configs[1].HTTPOptions {
		t.Error("requests share an HTTPOptions pointer")
	}
	for i, config := range configs {
		body := config.HTTPOptions.ExtrasRequestProvider(map[string]any{
			"generationConfig": map[string]any{},
		})
		encoded, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal customized body %d: %v", i, err)
		}
		want := `"maximum":` + []string{"1", "2"}[i]
		if !strings.Contains(string(encoded), want) {
			t.Errorf("request %d did not retain its schema %q: %s", i, want, encoded)
		}
		if body["customized"] != true {
			t.Errorf("request %d did not invoke the caller's customizer: %#v", i, body)
		}
	}
	if customized != 2 {
		t.Fatalf("caller customizer calls = %d, want 2", customized)
	}
}

func TestGenerateContentConfigDoesNotMutateSharedResponseSchema(t *testing.T) {
	sharedMaximum := map[string]any{"maximum": json.Number("10")}
	sharedSchema := map[string]any{
		"properties": map[string]any{"value": sharedMaximum},
	}
	model := &Model{configHooks: []func(*genai.GenerateContentConfig) error{
		func(config *genai.GenerateContentConfig) error {
			config.ResponseJsonSchema = sharedSchema
			config.HTTPOptions = &genai.HTTPOptions{
				ExtraBody: map[string]any{
					"generationConfig": map[string]any{
						"responseJsonSchema": map[string]any{
							"properties": map[string]any{
								"value": map[string]any{"maximum": json.Number("20")},
							},
						},
					},
				},
			}
			return nil
		},
	}}

	config, err := model.generateContentConfig(ai.AIRequest{
		Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "answer")},
	})
	if err != nil {
		t.Fatalf("generate config: %v", err)
	}
	body := config.HTTPOptions.ExtrasRequestProvider(map[string]any{
		"generationConfig": map[string]any{},
	})
	generationConfig := body["generationConfig"].(map[string]any)
	responseSchema := generationConfig["responseJsonSchema"].(map[string]any)
	properties := responseSchema["properties"].(map[string]any)
	value := properties["value"].(map[string]any)
	if got := value["maximum"]; got != json.Number("20") {
		t.Fatalf("request schema maximum = %v, want 20", got)
	}
	if got := sharedMaximum["maximum"]; got != json.Number("10") {
		t.Fatalf("shared schema maximum = %v, want 10", got)
	}
}

func TestCloneJSONValuePreservesNilAndEmptySlices(t *testing.T) {
	tests := []struct {
		name  string
		value any
		want  string
	}{
		{name: "nil any slice", value: []any(nil), want: `{"const":null}`},
		{name: "empty any slice", value: []any{}, want: `{"const":[]}`},
		{name: "nil map slice", value: []map[string]any(nil), want: `{"const":null}`},
		{name: "empty map slice", value: []map[string]any{}, want: `{"const":[]}`},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			encoded, err := json.Marshal(map[string]any{"const": cloneJSONValue(test.value)})
			if err != nil {
				t.Fatalf("marshal clone: %v", err)
			}
			if got := string(encoded); got != test.want {
				t.Fatalf("clone encoded as %s, want %s", got, test.want)
			}
		})
	}
}

func TestGenerateContentConfigDoesNotMutateSharedToolSchema(t *testing.T) {
	sharedMaximum := map[string]any{"maximum": json.Number("10")}
	sharedSchema := map[string]any{
		"properties": map[string]any{"value": sharedMaximum},
	}
	config := &genai.GenerateContentConfig{
		Tools: []*genai.Tool{{
			FunctionDeclarations: []*genai.FunctionDeclaration{{
				ParametersJsonSchema: sharedSchema,
			}},
		}},
		HTTPOptions: &genai.HTTPOptions{
			ExtrasRequestProvider: func(body map[string]any) map[string]any {
				tools := body["tools"].([]any)
				tool := tools[0].(map[string]any)
				declarations := tool["functionDeclarations"].([]any)
				declaration := declarations[0].(map[string]any)
				schema := declaration["parametersJsonSchema"].(map[string]any)
				properties := schema["properties"].(map[string]any)
				value := properties["value"].(map[string]any)
				value["maximum"] = json.Number("20")
				return body
			},
		},
	}

	preserveGenerateContentSchemaNumbers(config)
	body := config.HTTPOptions.ExtrasRequestProvider(map[string]any{
		"tools": []any{map[string]any{
			"functionDeclarations": []any{map[string]any{}},
		}},
	})
	tools := body["tools"].([]any)
	tool := tools[0].(map[string]any)
	declarations := tool["functionDeclarations"].([]any)
	declaration := declarations[0].(map[string]any)
	schema := declaration["parametersJsonSchema"].(map[string]any)
	properties := schema["properties"].(map[string]any)
	value := properties["value"].(map[string]any)
	if got := value["maximum"]; got != json.Number("20") {
		t.Fatalf("request schema maximum = %v, want 20", got)
	}
	if got := sharedMaximum["maximum"]; got != json.Number("10") {
		t.Fatalf("shared schema maximum = %v, want 10", got)
	}
}

func TestSchemaNumbersRetainPrecisionAcrossGeminiTransports(t *testing.T) {
	const exact = "9007199254740993"
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			return
		}
		if got := strings.Count(string(body), exact); got != 2 {
			t.Errorf("exact numeric bound count = %d, want 2; payload: %s", got, body)
		}
		if !strings.Contains(string(body), `"customized":true`) {
			t.Errorf("existing request customizer was not applied; payload: %s", body)
		}
		if strings.Contains(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {}\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte("{}"))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.TypedModel("gemini-test", WithGenerateContentConfig(func(config *genai.GenerateContentConfig) error {
		if config.HTTPOptions == nil {
			config.HTTPOptions = &genai.HTTPOptions{}
		}
		config.HTTPOptions.ExtrasRequestProvider = func(body map[string]any) map[string]any {
			body["customized"] = true
			return body
		}
		return nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	req := ai.AIRequest{
		Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "answer")},
		Tools: []ai.ToolDefinition{{
			Type: "function", Name: "bounded", Description: "Bounded input.",
			Parameters: json.RawMessage(`{"type":"object","properties":{"value":{"type":"integer","maximum":` + exact + `}}}`),
		}},
		ResponseFormat: ai.ResponseFormat{
			Type: ai.ResponseFormatJSONSchema, Name: "answer",
			Schema: json.RawMessage(`{"type":"object","properties":{"value":{"type":"integer","maximum":` + exact + `}}}`),
		},
	}

	if _, err := any(model).(ai.ModelGenerator).Generate(t.Context(), req); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	for token := range model.GenerateStream(t.Context(), req) {
		if token.Err != nil {
			t.Fatalf("GenerateStream: %v", token.Err)
		}
	}
	if requests != 2 {
		t.Fatalf("requests = %d, want 2", requests)
	}
}

func TestSchemaExtraBodyOverridesReachGeminiTransport(t *testing.T) {
	const exact = "9007199254740993"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			return
		}
		payload := string(body)
		if got := strings.Count(payload, exact); got != 2 {
			t.Errorf("exact numeric bound count = %d, want 2; payload: %s", got, payload)
		}
		for _, override := range []string{`"maximum":20`, `"maximum":30`} {
			if !strings.Contains(payload, override) {
				t.Errorf("ExtraBody override %s is missing; payload: %s", override, payload)
			}
		}
		if strings.Contains(payload, `"maximum":10`) {
			t.Errorf("original schema value replaced an ExtraBody override; payload: %s", payload)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte("{}"))
	}))
	defer server.Close()

	provider := New("test-api-key", nil)
	provider.baseURL = server.URL
	provider.httpClient = server.Client()
	model, err := provider.TypedModel("gemini-test", WithGenerateContentConfig(func(config *genai.GenerateContentConfig) error {
		if config.HTTPOptions == nil {
			config.HTTPOptions = &genai.HTTPOptions{}
		}
		config.HTTPOptions.ExtraBody = map[string]any{
			"generationConfig": map[string]any{
				"responseJsonSchema": map[string]any{
					"properties": map[string]any{
						"responseValue": map[string]any{"maximum": json.Number("20")},
					},
				},
			},
			"tools": []any{
				map[string]any{
					"functionDeclarations": []any{
						map[string]any{
							"name": "bounded",
							"parametersJsonSchema": map[string]any{
								"type": "object",
								"properties": map[string]any{
									"exact":     map[string]any{"type": "integer", "maximum": json.Number(exact)},
									"toolValue": map[string]any{"type": "integer", "maximum": json.Number("30")},
								},
							},
						},
					},
				},
			},
		}
		return nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	req := ai.AIRequest{
		Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "answer")},
		Tools: []ai.ToolDefinition{{
			Type: "function", Name: "bounded", Description: "Bounded input.",
			Parameters: json.RawMessage(`{"type":"object","properties":{"exact":{"type":"integer","maximum":` + exact + `},"toolValue":{"type":"integer","maximum":10}}}`),
		}},
		ResponseFormat: ai.ResponseFormat{
			Type: ai.ResponseFormatJSONSchema, Name: "answer",
			Schema: json.RawMessage(`{"type":"object","properties":{"exact":{"type":"integer","maximum":` + exact + `},"responseValue":{"type":"integer","maximum":10}}}`),
		},
	}

	if _, err := any(model).(ai.ModelGenerator).Generate(t.Context(), req); err != nil {
		t.Fatalf("Generate: %v", err)
	}
}
