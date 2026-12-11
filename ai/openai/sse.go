package openai

import (
	"bufio"
	"bytes"
	"io"
	"mime"
	"net/http"
	"sync"
)

// maxSSELine bounds one event-stream line, so large events still pass through.
const maxSSELine = 64 << 20

// sseCommentFilter drops comment lines (": keep-alive") from event-stream
// responses, together with the blank line that ends a block of only comments.
// OpenAI sends such blocks while a model thinks, and openai-go v1 turns each
// one into an empty event that fails with "unexpected end of JSON input"
// (issue #259). Every other line and every other response passes unchanged.
type sseCommentFilter struct{ next http.RoundTripper }

// withSSECommentFilter returns a shallow copy of client whose transport
// filters event streams. A nil transport means http.DefaultTransport.
func withSSECommentFilter(client *http.Client) *http.Client {
	filtered := *client
	next := client.Transport
	if next == nil {
		next = http.DefaultTransport
	}
	filtered.Transport = sseCommentFilter{next: next}
	return &filtered
}

func isEventStream(contentType string) bool {
	mediaType, _, err := mime.ParseMediaType(contentType)
	return err == nil && mediaType == "text/event-stream"
}

func (f sseCommentFilter) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := f.next.RoundTrip(req)
	if err != nil || resp.Body == nil || !isEventStream(resp.Header.Get("Content-Type")) {
		return resp, err
	}
	pr, pw := io.Pipe()
	body := resp.Body
	var closeOnce sync.Once
	var closeErr error
	closeBody := func() error {
		closeOnce.Do(func() {
			closeErr = body.Close()
		})
		return closeErr
	}
	go func() {
		err := filterSSEComments(body, pw)
		_ = closeBody()
		pw.CloseWithError(err)
	}()
	resp.Body = filteredBody{Reader: pr, close: func() error {
		_ = pr.Close()
		return closeBody()
	}}
	resp.ContentLength = -1
	resp.Header.Del("Content-Length")
	return resp, nil
}

type filteredBody struct {
	io.Reader
	close func() error
}

func (b filteredBody) Close() error { return b.close() }

// filterSSEComments copies an event stream, leaving out comment lines and the
// blank line that ends a block made only of comments. Kept lines are written
// byte for byte, including their line endings.
func filterSSEComments(r io.Reader, w io.Writer) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64<<10), maxSSELine)
	scanner.Split(scanLinesWithEnd)
	fields := false // the current block has a non-comment line
	for scanner.Scan() {
		line := scanner.Bytes()
		content := bytes.TrimSuffix(bytes.TrimSuffix(line, []byte("\n")), []byte("\r"))
		switch {
		case len(content) == 0:
			if !fields {
				continue
			}
			fields = false
		case content[0] == ':':
			continue
		default:
			fields = true
		}
		if _, err := w.Write(line); err != nil {
			return err
		}
	}
	return scanner.Err()
}

// scanLinesWithEnd is bufio.ScanLines without dropping the line ending.
func scanLinesWithEnd(data []byte, atEOF bool) (int, []byte, error) {
	if i := bytes.IndexByte(data, '\n'); i >= 0 {
		return i + 1, data[:i+1], nil
	}
	if atEOF && len(data) > 0 {
		return len(data), data, nil
	}
	return 0, nil, nil
}
