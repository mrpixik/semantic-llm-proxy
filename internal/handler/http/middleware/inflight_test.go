package middleware_test

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/handler/http/middleware"
	"semantic-llm-proxy/internal/observability"
)

func TestWithInFlight_CountsRequestWhileHandlerRuns(t *testing.T) {
	m := observability.NewMetrics()
	var during int64
	h := middleware.WithInFlight(m)(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		during = m.InFlight()
		w.WriteHeader(http.StatusNoContent)
	}))

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil))

	assert.Equal(t, http.StatusNoContent, w.Code)
	assert.Equal(t, int64(1), during)
	assert.Equal(t, int64(0), m.InFlight())
	assert.Equal(t, int64(1), m.Snapshot().Concurrency.Peak)
}

func TestWithInFlight_PeakOfParallelRequests(t *testing.T) {
	const n = 10
	m := observability.NewMetrics()

	var entered sync.WaitGroup
	entered.Add(n)
	release := make(chan struct{})
	h := middleware.WithInFlight(m)(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		entered.Done()
		<-release
	}))

	var done sync.WaitGroup
	done.Add(n)
	for range n {
		go func() {
			defer done.Done()
			h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/", nil))
		}()
	}
	entered.Wait()
	assert.Equal(t, int64(n), m.InFlight())
	close(release)
	done.Wait()

	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(0), s.InFlight)
	assert.Equal(t, int64(n), s.Peak)
}

func TestWithInFlight_FinishesOnPanic(t *testing.T) {
	m := observability.NewMetrics()
	h := middleware.WithInFlight(m)(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic("boom")
	}))

	require.Panics(t, func() {
		h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/", nil))
	})
	assert.Equal(t, int64(0), m.InFlight())
}
