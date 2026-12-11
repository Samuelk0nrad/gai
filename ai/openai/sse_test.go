package openai

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/Samuelk0nrad/gai/ai"
)

func TestFilterSSECommentsDropsCommentOnlyBlocks(t *testing.T) {
	in := ": keep-alive\n\nevent: a\ndata: {\"x\":1}\n\n: keep-alive\r\n\r\n: another\nevent: b\r\ndata: {}\r\n\r\ndata: tail"
	var out bytes.Buffer
	if err := filterSSEComments(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	want := "event: a\ndata: {\"x\":1}\n\nevent: b\r\ndata: {}\r\n\r\ndata: tail"
	if out.String() != want {
		t.Fatalf("got %q\nwant %q", out.String(), want)
	}
}

func TestFilterSSECommentsKeepsLargeEvents(t *testing.T) {
	data := "data: " + strings.Repeat("x", 1<<20) + "\n\n"
	var out bytes.Buffer
	if err := filterSSEComments(strings.NewReader(": keep-alive\n\n"+data), &out); err != nil {
		t.Fatal(err)
	}
	if out.String() != data {
		t.Fatalf("large event changed: got %d bytes, want %d", out.Len(), len(data))
	}
}

// keepAliveResponsesServer streams a Responses API answer with comment-only
// blocks before, between, and after its events.
func keepAliveResponsesServer(t *testing.T) *httptest.Server {
	t.Helper()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/responses" {
			t.Errorf("unexpected path %q", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, ": keep-alive\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello \"}\n\n")
		_, _ = io.WriteString(w, ": keep-alive\n\n: keep-alive\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"world\"}\n\n")
		_, _ = io.WriteString(w, ": keep-alive\n\n")
		_, _ = io.WriteString(w, `data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":2}}}`+"\n\n")
		_, _ = io.WriteString(w, ": keep-alive\n\n")
	}))
	t.Cleanup(ts.Close)
	return ts
}

func streamText(t *testing.T, p *Provider) string {
	t.Helper()
	m, err := p.Model("gpt-test")
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for token := range m.GenerateStream(t.Context(), ai.AIRequest{Messages: []ai.Message{ai.TextMessage(ai.RoleUser, "hello")}}) {
		switch token.Type() {
		case ai.TokenTypeErr:
			t.Fatalf("stream error: %v", token.Err)
		case ai.TokenTypeText:
			text.WriteString(token.Text())
		}
	}
	return text.String()
}

func TestResponsesStreamIgnoresSSEKeepAliveComments(t *testing.T) {
	ts := keepAliveResponsesServer(t)
	p := New("test-key", nil, WithResponsesTransport(), WithBaseURL(ts.URL))
	if got := streamText(t, p); got != "hello world" {
		t.Fatalf("streamed text = %q, want %q", got, "hello world")
	}
}

type countingTransport struct{ calls atomic.Int32 }

func (c *countingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	c.calls.Add(1)
	return http.DefaultTransport.RoundTrip(req)
}

func TestCallerHTTPClientIsWrappedNotMutated(t *testing.T) {
	ts := keepAliveResponsesServer(t)
	transport := &countingTransport{}
	client := &http.Client{Transport: transport}
	p := New("test-key", nil, WithResponsesTransport(), WithBaseURL(ts.URL), WithHTTPClient(client))
	if got := streamText(t, p); got != "hello world" {
		t.Fatalf("streamed text = %q, want %q", got, "hello world")
	}
	if transport.calls.Load() != 1 {
		t.Fatalf("caller transport calls = %d, want 1", transport.calls.Load())
	}
	if client.Transport != transport {
		t.Fatalf("caller client transport was replaced: %#v", client.Transport)
	}
}

func TestChatCompletionsStreamIgnoresSSEKeepAliveComments(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path %q", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, ": keep-alive\n\n")
		_, _ = io.WriteString(w, `data: {"id":"chatcmpl_1","model":"gpt-test","choices":[{"index":0,"delta":{"content":"hello "}}]}`+"\n\n")
		_, _ = io.WriteString(w, ": keep-alive\n\n")
		_, _ = io.WriteString(w, `data: {"id":"chatcmpl_1","model":"gpt-test","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2}}`+"\n\n")
		_, _ = io.WriteString(w, ": keep-alive\n\ndata: [DONE]\n\n")
	}))
	defer ts.Close()

	p := New("test-key", nil, WithBaseURL(ts.URL))
	if got := streamText(t, p); got != "hello world" {
		t.Fatalf("streamed text = %q, want %q", got, "hello world")
	}
}

type closeRecorder struct {
	io.Reader
	closes atomic.Int32
}

func (c *closeRecorder) Close() error {
	if c.closes.Add(1) > 1 {
		return io.ErrClosedPipe
	}
	return nil
}

func TestSSECommentFilterLeavesOtherResponsesAndClosesBodyOnce(t *testing.T) {
	jsonBody := &closeRecorder{Reader: strings.NewReader(": not a comment\n\n")}
	prefixBody := &closeRecorder{Reader: strings.NewReader(": not a comment\n\n")}
	sseBody := &closeRecorder{Reader: strings.NewReader(": keep-alive\n\ndata: {}\n\n")}
	earlyBody := &closeRecorder{Reader: strings.NewReader(": keep-alive\n\ndata: {\"a\":1}\n\ndata: {\"b\":2}\n\n")}
	responses := map[string]*http.Response{
		"/json":   {Header: http.Header{"Content-Type": {"application/json"}}, Body: jsonBody},
		"/prefix": {Header: http.Header{"Content-Type": {"text/event-stream-extra"}}, Body: prefixBody},
		"/sse":    {Header: http.Header{"Content-Type": {"Text/Event-Stream; charset=utf-8"}}, Body: sseBody},
		"/early":  {Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: earlyBody},
	}
	filter := sseCommentFilter{next: handlerRoundTripper(func(r *http.Request) (*http.Response, error) {
		return responses[r.URL.Path], nil
	})}

	resp, err := filter.RoundTrip(httptest.NewRequest(http.MethodGet, "http://example.test/json", nil))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Body != jsonBody {
		t.Fatal("non-event-stream body was wrapped")
	}

	resp, err = filter.RoundTrip(httptest.NewRequest(http.MethodGet, "http://example.test/prefix", nil))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Body != prefixBody {
		t.Fatal("prefix-matching non-event-stream body was wrapped")
	}

	resp, err = filter.RoundTrip(httptest.NewRequest(http.MethodGet, "http://example.test/sse", nil))
	if err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "data: {}\n\n" {
		t.Fatalf("filtered body = %q", got)
	}
	if err := resp.Body.Close(); err != nil {
		t.Fatal(err)
	}
	if got := sseBody.closes.Load(); got != 1 {
		t.Fatalf("original body closed %d times, want 1", got)
	}

	resp, err = filter.RoundTrip(httptest.NewRequest(http.MethodGet, "http://example.test/early", nil))
	if err != nil {
		t.Fatal(err)
	}
	if err := resp.Body.Close(); err != nil {
		t.Fatal(err)
	}
	if got := earlyBody.closes.Load(); got != 1 {
		t.Fatalf("early-closed body closed %d times, want 1", got)
	}
}
