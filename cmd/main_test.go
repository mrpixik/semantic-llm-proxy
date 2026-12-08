package main

import (
	"context"
	"io"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/config"
)

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

func startServer(t *testing.T, h http.Handler, maxConns int) (*http.Server, context.CancelFunc, string) {
	t.Helper()
	srv, cancel := newHTTPServer(config.HTTPServer{
		ReadTimeout:  5 * time.Second,
		WriteTimeout: 10 * time.Second,
		IdleTimeout:  10 * time.Second,
	}, h)
	ln, err := listen("127.0.0.1:0", maxConns)
	require.NoError(t, err)
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() {
		cancel()
		_ = srv.Close()
	})
	return srv, cancel, "http://" + ln.Addr().String()
}

type response struct {
	status int
	body   string
	err    error
}

func get(client *http.Client, url string) <-chan response {
	ch := make(chan response, 1)
	go func() {
		resp, err := client.Get(url)
		if err != nil {
			ch <- response{err: err}
			return
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		ch <- response{status: resp.StatusCode, body: string(body), err: err}
	}()
	return ch
}

func TestShutdownLetsInFlightRequestFinish(t *testing.T) {
	entered := make(chan struct{})
	var ctxErr atomic.Value
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		time.Sleep(300 * time.Millisecond) // идёт обращение к LLM
		if err := r.Context().Err(); err != nil {
			ctxErr.Store(err)
		}
		_, _ = w.Write([]byte("answer"))
	})
	srv, cancel, url := startServer(t, h, 0)

	res := get(http.DefaultClient, url)
	<-entered
	require.NoError(t, shutdownHTTP(srv, cancel, 5*time.Second, func() int64 { return 1 }, noopLogger{}))

	r := <-res
	require.NoError(t, r.err)
	assert.Equal(t, http.StatusOK, r.status)
	assert.Equal(t, "answer", r.body)
	assert.Nil(t, ctxErr.Load(), "the shutdown signal must not cancel requests in progress")

	_, err := http.Get(url)
	require.Error(t, err, "no new connections after shutdown")
}

func TestShutdownTimeoutCancelsRemainingRequests(t *testing.T) {
	entered := make(chan struct{})
	canceled := make(chan error, 1)
	h := http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		close(entered)
		<-r.Context().Done() // запрос, который не успевает закончиться
		canceled <- r.Context().Err()
	})
	srv, cancel, url := startServer(t, h, 0)

	_ = get(http.DefaultClient, url)
	<-entered
	start := time.Now()
	_ = shutdownHTTP(srv, cancel, 100*time.Millisecond, func() int64 { return 1 }, noopLogger{})

	select {
	case err := <-canceled:
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(2 * time.Second):
		t.Fatal("request context was not cancelled after the shutdown timeout")
	}
	assert.Less(t, time.Since(start), 2*time.Second)
}

func TestListenLimitsConcurrentConnections(t *testing.T) {
	gate := make(chan struct{})
	var active, peak, served atomic.Int64
	h := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		n := active.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		served.Add(1)
		<-gate
		active.Add(-1)
		_, _ = w.Write([]byte("ok"))
	})
	_, _, url := startServer(t, h, 1)

	// Отдельные клиенты без keep-alive: каждый запрос — своё соединение, которое сервер
	// закрывает после ответа.
	client := func() *http.Client {
		return &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	}
	first := get(client(), url)
	require.Eventually(t, func() bool { return served.Load() == 1 }, 2*time.Second, 5*time.Millisecond)
	second := get(client(), url)

	time.Sleep(150 * time.Millisecond)
	assert.Equal(t, int64(1), served.Load(), "the second connection waits until the first one closes")

	close(gate)
	for _, ch := range []<-chan response{first, second} {
		r := <-ch
		require.NoError(t, r.err)
		assert.Equal(t, http.StatusOK, r.status)
	}
	assert.Equal(t, int64(2), served.Load())
	assert.Equal(t, int64(1), peak.Load())
}
