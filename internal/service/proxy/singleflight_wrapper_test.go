package proxy_test

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/service/proxy"
)

// blockingCompleter — обёрнутый сервис: каждый вызов ждёт release, считает вызовы
// и запоминает, был ли его контекст отменён к моменту ответа.
type blockingCompleter struct {
	release chan struct{}
	res     model.CompletionResult
	err     error

	calls       atomic.Int64
	ctxCanceled atomic.Bool
}

func newBlockingCompleter(res model.CompletionResult, err error) *blockingCompleter {
	return &blockingCompleter{release: make(chan struct{}), res: res, err: err}
}

func (b *blockingCompleter) Complete(ctx context.Context, _ *dto.ChatCompletionRequest) (*model.CompletionResult, error) {
	b.calls.Add(1)
	<-b.release
	if ctx.Err() != nil {
		b.ctxCanceled.Store(true)
	}
	if b.err != nil {
		return nil, b.err
	}
	res := b.res
	resp := *res.Response
	res.Response = &resp
	return &res, nil
}

func missResult() model.CompletionResult {
	return model.CompletionResult{
		Response: &dto.ChatCompletionResponse{Id: "llm", Choices: []dto.Choice{{Message: dto.Message{Content: "answer"}}}},
		EntryID:  "entry-new",
	}
}

func chatReq(model, prompt string) *dto.ChatCompletionRequest {
	return &dto.ChatCompletionRequest{Model: model, Messages: []dto.Message{{Role: "user", Content: prompt}}}
}

type callResult struct {
	res *model.CompletionResult
	err error
}

// runConcurrently запускает запросы одновременно и возвращает функцию, которая дожидается их результатов.
func runConcurrently(svc interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*model.CompletionResult, error)
}, ctxs []context.Context, reqs []*dto.ChatCompletionRequest) func() []callResult {
	out := make([]callResult, len(reqs))
	var wg sync.WaitGroup
	for i := range reqs {
		wg.Go(func() {
			out[i].res, out[i].err = svc.Complete(ctxs[i], reqs[i])
		})
	}
	return func() []callResult {
		wg.Wait()
		return out
	}
}

func sameCtx(n int) []context.Context {
	ctxs := make([]context.Context, n)
	for i := range ctxs {
		ctxs[i] = context.Background()
	}
	return ctxs
}

func TestSingleflight_IdenticalConcurrentRequestsShareOneCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const n = 16
		inner := newBlockingCompleter(missResult(), nil)
		m := &fakeMetrics{}
		sf := proxy.NewSingleflightService(inner, m, time.Minute)

		reqs := make([]*dto.ChatCompletionRequest, n)
		for i := range reqs {
			reqs[i] = chatReq("llama3.2", "What is a semantic cache?")
		}
		wait := runConcurrently(sf, sameCtx(n), reqs)

		synctest.Wait() // ведущий ждёт LLM, ведомые — ведущего
		assert.Equal(t, int64(1), inner.calls.Load(), "only the leader reaches the service")
		close(inner.release)
		results := wait()

		leaders := 0
		for _, r := range results {
			require.NoError(t, r.err)
			assert.Equal(t, "answer", r.res.Response.Choices[0].Message.Content)
			assert.Equal(t, "entry-new", r.res.EntryID)
			assert.False(t, r.res.CacheHit)
			if !r.res.Shared {
				leaders++
			}
		}
		assert.Equal(t, 1, leaders)
		assert.Equal(t, int64(1), inner.calls.Load())
		assert.Equal(t, int64(n-1), m.exact.Load())
		assert.Equal(t, int64(n-1), m.shared.Load(), "followers of a miss are counted as shared")
		assert.Zero(t, m.hits.Load())
	})
}

func TestSingleflight_KeyNormalizesWhitespaceAndSeparatesModels(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), nil)
		sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

		reqs := []*dto.ChatCompletionRequest{
			chatReq("llama3.2", "What is  a semantic\tcache?"),
			chatReq("llama3.2", "  What is a semantic cache?\n"),
			chatReq("other-model", "What is a semantic cache?"),
			chatReq("llama3.2", "What is a vector database?"),
		}
		wait := runConcurrently(sf, sameCtx(len(reqs)), reqs)

		synctest.Wait()
		assert.Equal(t, int64(3), inner.calls.Load(), "whitespace variants share a key; model and text separate keys")
		close(inner.release)
		for _, r := range wait() {
			require.NoError(t, r.err)
		}
	})
}

func TestSingleflight_LeaderDisconnectDoesNotCancelFollowers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), nil)
		sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

		leaderCtx, cancelLeader := context.WithCancel(context.Background())
		waitLeader := runConcurrently(sf, []context.Context{leaderCtx}, []*dto.ChatCompletionRequest{chatReq("m", "q")})
		synctest.Wait() // ведущий внутри сервиса
		waitFollower := runConcurrently(sf, sameCtx(1), []*dto.ChatCompletionRequest{chatReq("m", "q")})
		synctest.Wait()

		cancelLeader()
		leader := waitLeader()
		require.ErrorIs(t, leader[0].err, context.Canceled, "the disconnected client gets its own context error")

		close(inner.release)
		follower := waitFollower()
		require.NoError(t, follower[0].err)
		assert.True(t, follower[0].res.Shared)
		assert.False(t, inner.ctxCanceled.Load(), "the shared call runs in a context detached from the leader's request")
		assert.Equal(t, int64(1), inner.calls.Load())
	})
}

func TestSingleflight_ErrorIsSharedAndNotRemembered(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), service.ErrLLMUnavailable)
		m := &fakeMetrics{}
		sf := proxy.NewSingleflightService(inner, m, time.Minute)

		wait := runConcurrently(sf, sameCtx(3), []*dto.ChatCompletionRequest{chatReq("m", "q"), chatReq("m", "q"), chatReq("m", "q")})
		synctest.Wait()
		close(inner.release)
		for _, r := range wait() {
			require.ErrorIs(t, r.err, service.ErrLLMUnavailable)
		}
		assert.Equal(t, int64(1), inner.calls.Load())
		assert.Zero(t, m.shared.Load(), "failed requests are not counted as served")

		// Ошибка не кэшируется: следующий запрос начинает новое вычисление.
		_, err := sf.Complete(context.Background(), chatReq("m", "q"))
		require.ErrorIs(t, err, service.ErrLLMUnavailable)
		assert.Equal(t, int64(2), inner.calls.Load())
	})
}

func TestSingleflight_FollowersOfHitAreCountedAsHits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		hit := missResult()
		hit.CacheHit = true
		hit.EntryID = "entry-old"
		hit.Similarity = 0.97
		inner := newBlockingCompleter(hit, nil)
		m := &fakeMetrics{}
		sf := proxy.NewSingleflightService(inner, m, time.Minute)

		wait := runConcurrently(sf, sameCtx(4), []*dto.ChatCompletionRequest{
			chatReq("m", "q"), chatReq("m", "q"), chatReq("m", "q"), chatReq("m", "q"),
		})
		synctest.Wait()
		close(inner.release)
		results := wait()

		for _, r := range results {
			require.NoError(t, r.err)
			assert.True(t, r.res.CacheHit)
			assert.InDelta(t, 0.97, r.res.Similarity, 1e-6)
		}
		assert.Equal(t, int64(3), m.hits.Load(), "the leader's hit is recorded by the wrapped service")
		assert.Equal(t, int64(3), m.exact.Load())
		assert.Zero(t, m.shared.Load())
	})
}

func TestSingleflight_FollowerGetsCopyOfResponse(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), nil)
		sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

		wait := runConcurrently(sf, sameCtx(2), []*dto.ChatCompletionRequest{chatReq("m", "q"), chatReq("m", "q")})
		synctest.Wait()
		close(inner.release)
		results := wait()

		var leader, follower *model.CompletionResult
		for _, r := range results {
			require.NoError(t, r.err)
			if r.res.Shared {
				follower = r.res
			} else {
				leader = r.res
			}
		}
		require.NotNil(t, leader)
		require.NotNil(t, follower)
		follower.Response.Id = "changed by follower"
		assert.Equal(t, "llm", leader.Response.Id)
	})
}

func TestSingleflight_StreamAndInvalidRequestsBypassGroup(t *testing.T) {
	inner := &countingCompleter{err: service.ErrStreamingNotSupported}
	sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

	_, err := sf.Complete(context.Background(), &dto.ChatCompletionRequest{Stream: true, Messages: userMessages()})
	require.ErrorIs(t, err, service.ErrStreamingNotSupported)
	_, err = sf.Complete(context.Background(), &dto.ChatCompletionRequest{})
	require.Error(t, err)
	assert.Equal(t, int64(2), inner.calls.Load(), "requests without a key go straight to the service")
}

func TestSingleflight_WaitCoversAbandonedCalls(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), nil)
		sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

		ctx, cancel := context.WithCancel(context.Background())
		wait := runConcurrently(sf, []context.Context{ctx}, []*dto.ChatCompletionRequest{chatReq("m", "q")})
		synctest.Wait()
		cancel()
		require.ErrorIs(t, wait()[0].err, context.Canceled)

		var waitErr atomic.Value
		var waited atomic.Bool
		go func() {
			if err := sf.Wait(context.Background()); err != nil {
				waitErr.Store(err)
			}
			waited.Store(true)
		}()
		synctest.Wait()
		assert.False(t, waited.Load(), "Wait must block while the abandoned call is still running")

		close(inner.release)
		synctest.Wait()
		assert.True(t, waited.Load())
		assert.Nil(t, waitErr.Load())
	})
}

func TestSingleflight_WaitRespectsDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		inner := newBlockingCompleter(missResult(), nil)
		sf := proxy.NewSingleflightService(inner, &fakeMetrics{}, time.Minute)

		ctx, cancel := context.WithCancel(context.Background())
		wait := runConcurrently(sf, []context.Context{ctx}, []*dto.ChatCompletionRequest{chatReq("m", "q")})
		synctest.Wait()
		cancel()
		wait()

		deadline, stop := context.WithTimeout(context.Background(), time.Second)
		defer stop()
		require.ErrorIs(t, sf.Wait(deadline), context.DeadlineExceeded)

		close(inner.release)
		synctest.Wait()
	})
}

// countingCompleter отвечает сразу и считает вызовы.
type countingCompleter struct {
	err   error
	calls atomic.Int64
}

func (c *countingCompleter) Complete(context.Context, *dto.ChatCompletionRequest) (*model.CompletionResult, error) {
	c.calls.Add(1)
	if c.err != nil {
		return nil, c.err
	}
	return &model.CompletionResult{Response: &dto.ChatCompletionResponse{Id: "r"}}, nil
}
