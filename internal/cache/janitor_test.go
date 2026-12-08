package cache_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/cache"
)

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

type fakePurger struct {
	calls atomic.Int32
	fail  bool
}

func (f *fakePurger) PurgeExpired(context.Context) (int, error) {
	f.calls.Add(1)
	if f.fail {
		return 0, errors.New("qdrant down")
	}
	return 1, nil
}

func TestRunJanitor_PurgesPeriodicallyAndStopsOnCancel(t *testing.T) {
	p := &fakePurger{}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})

	go func() {
		cache.RunJanitor(ctx, p, 5*time.Millisecond, noopLogger{})
		close(done)
	}()

	assert.Eventually(t, func() bool { return p.calls.Load() >= 3 }, time.Second, time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("janitor must stop when the context is cancelled")
	}
}

func TestRunJanitor_KeepsRunningAfterErrors(t *testing.T) {
	p := &fakePurger{fail: true}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	go cache.RunJanitor(ctx, p, 5*time.Millisecond, noopLogger{})

	assert.Eventually(t, func() bool { return p.calls.Load() >= 3 }, time.Second, time.Millisecond,
		"a failed purge must not stop the janitor")
}
