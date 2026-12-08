package proxy_test

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/service/proxy"
)

// Эмбеддинги тестовых запросов: перефразировки близки (cos = 0,96 и 0,92), другой вопрос ортогонален.
var testVectors = vecEmbedder{
	"what is a semantic cache?":         {1, 0},
	"explain semantic caching":          {0.96, 0.28},
	"how does a semantic cache work?":   {0.92, 0.392},
	"what is the capital of australia?": {0, 1},
}

// vecEmbedder возвращает эмбеддинги из таблицы; только читает её, поэтому безопасен для горутин.
type vecEmbedder map[string][]float32

func (e vecEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	if v, ok := e[text]; ok {
		return v, nil
	}
	return nil, fmt.Errorf("no test vector for %q", text)
}

// gatedLLM ждёт release на каждом вызове и считает вызовы.
type gatedLLM struct {
	release     chan struct{}
	err         error
	calls       atomic.Int64
	ctxCanceled atomic.Bool
}

func newGatedLLM(err error) *gatedLLM { return &gatedLLM{release: make(chan struct{}), err: err} }

func (l *gatedLLM) Complete(ctx context.Context, _ *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	n := l.calls.Add(1)
	<-l.release
	if ctx.Err() != nil {
		l.ctxCanceled.Store(true)
	}
	if l.err != nil {
		return nil, l.err
	}
	return &dto.ChatCompletionResponse{Id: fmt.Sprintf("llm-%d", n), Model: "llama3.2"}, nil
}

func newSemanticSvc(llm *gatedLLM, cache interface {
	Lookup(context.Context, []float32, float32) (model.CacheMatch, bool, error)
	Store(context.Context, model.CacheEntry) error
}, m *fakeMetrics) interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*model.CompletionResult, error)
	Wait(context.Context) error
} {
	return proxy.NewProxyService(noopLogger{}, llm, testVectors, cache, m, 0.85, proxy.WithSemanticFlight(time.Minute))
}

func prompts(texts ...string) []*dto.ChatCompletionRequest {
	reqs := make([]*dto.ChatCompletionRequest, len(texts))
	for i, t := range texts {
		reqs[i] = chatReq("llama3.2", t)
	}
	return reqs
}

func TestSemanticFlight_ParaphrasesShareOneLLMCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(nil)
		m := &fakeMetrics{}
		cache := memory.NewStore(0)
		svc := newSemanticSvc(llm, cache, m)

		wait := runConcurrently(svc, sameCtx(3), prompts(
			"what is a semantic cache?", "explain semantic caching", "how does a semantic cache work?",
		))
		synctest.Wait()
		assert.Equal(t, int64(1), llm.calls.Load(), "paraphrases join the in-flight LLM call")
		close(llm.release)
		results := wait()

		leaders := 0
		for _, r := range results {
			require.NoError(t, r.err)
			assert.False(t, r.res.CacheHit)
			assert.Equal(t, "llm-1", r.res.Response.Id)
			assert.Equal(t, results[0].res.EntryID, r.res.EntryID, "all point at the one stored entry")
			if r.res.Shared {
				assert.GreaterOrEqual(t, r.res.Similarity, float32(0.85))
			} else {
				leaders++
			}
		}
		assert.Equal(t, 1, leaders)
		n, _ := cache.Len(context.Background())
		assert.Equal(t, int64(1), n, "no duplicate entries")
		assert.Equal(t, int64(1), m.misses.Load())
		assert.Equal(t, int64(2), m.shared.Load())
		assert.Equal(t, int64(2), m.semantic.Load())
	})
}

func TestSemanticFlight_DistantPromptsDoNotShare(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(nil)
		m := &fakeMetrics{}
		svc := newSemanticSvc(llm, memory.NewStore(0), m)

		wait := runConcurrently(svc, sameCtx(2), prompts("what is a semantic cache?", "what is the capital of australia?"))
		synctest.Wait()
		assert.Equal(t, int64(2), llm.calls.Load())
		close(llm.release)
		for _, r := range wait() {
			require.NoError(t, r.err)
			assert.False(t, r.res.Shared)
		}
		assert.Equal(t, int64(2), m.misses.Load())
		assert.Zero(t, m.semantic.Load())
	})
}

// recheckCache промахивается на первом поиске и попадает на втором: так выглядит запрос,
// который промахнулся до того, как ведущий близкого запроса сохранил ответ.
type recheckCache struct {
	lookups atomic.Int64
	stored  atomic.Int64
}

func (c *recheckCache) Lookup(context.Context, []float32, float32) (model.CacheMatch, bool, error) {
	if c.lookups.Add(1) == 1 {
		return model.CacheMatch{}, false, nil
	}
	return cachedMatch("stored meanwhile"), true, nil
}

func (c *recheckCache) Store(context.Context, model.CacheEntry) error {
	c.stored.Add(1)
	return nil
}

func TestSemanticFlight_LeaderRechecksCacheBeforeLLM(t *testing.T) {
	llm := newGatedLLM(nil)
	close(llm.release)
	m := &fakeMetrics{}
	cache := &recheckCache{}
	svc := newSemanticSvc(llm, cache, m)

	res, err := svc.Complete(context.Background(), chatReq("llama3.2", "what is a semantic cache?"))

	require.NoError(t, err)
	assert.True(t, res.CacheHit)
	assert.Equal(t, "entry-1", res.EntryID)
	assert.Zero(t, llm.calls.Load(), "the second lookup found the answer, LLM is not called")
	assert.Equal(t, int64(2), cache.lookups.Load())
	assert.Zero(t, cache.stored.Load())
	assert.Equal(t, int64(1), m.hits.Load())
	assert.Zero(t, m.misses.Load())
}

func TestSemanticFlight_LeaderDisconnectDoesNotCancelFollower(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(nil)
		svc := newSemanticSvc(llm, memory.NewStore(0), &fakeMetrics{})

		leaderCtx, cancel := context.WithCancel(context.Background())
		waitLeader := runConcurrently(svc, []context.Context{leaderCtx}, prompts("what is a semantic cache?"))
		synctest.Wait()
		waitFollower := runConcurrently(svc, sameCtx(1), prompts("explain semantic caching"))
		synctest.Wait()

		cancel()
		require.ErrorIs(t, waitLeader()[0].err, context.Canceled)

		close(llm.release)
		follower := waitFollower()[0]
		require.NoError(t, follower.err)
		assert.True(t, follower.res.Shared)
		assert.False(t, llm.ctxCanceled.Load(), "the shared LLM call is detached from the leader's request")
		assert.Equal(t, int64(1), llm.calls.Load())
	})
}

func TestSemanticFlight_ErrorPropagatesToFollowers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(service.ErrLLMTimeout)
		m := &fakeMetrics{}
		svc := newSemanticSvc(llm, memory.NewStore(0), m)

		wait := runConcurrently(svc, sameCtx(2), prompts("what is a semantic cache?", "explain semantic caching"))
		synctest.Wait()
		close(llm.release)
		for _, r := range wait() {
			require.ErrorIs(t, r.err, service.ErrLLMTimeout)
		}
		assert.Equal(t, int64(1), llm.calls.Load())
		assert.Zero(t, m.shared.Load())
	})
}

func TestSemanticFlight_WaitCoversAbandonedLeader(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(nil)
		cache := memory.NewStore(0)
		svc := newSemanticSvc(llm, cache, &fakeMetrics{})

		ctx, cancel := context.WithCancel(context.Background())
		wait := runConcurrently(svc, []context.Context{ctx}, prompts("what is a semantic cache?"))
		synctest.Wait()
		cancel()
		require.ErrorIs(t, wait()[0].err, context.Canceled)

		var waited atomic.Bool
		go func() {
			_ = svc.Wait(context.Background())
			waited.Store(true)
		}()
		synctest.Wait()
		assert.False(t, waited.Load())

		close(llm.release)
		synctest.Wait()
		assert.True(t, waited.Load())
		n, _ := cache.Len(context.Background())
		assert.Equal(t, int64(1), n, "the abandoned call still fills the cache")
	})
}

func TestSemanticFlight_BothLevelsTogether(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		llm := newGatedLLM(nil)
		m := &fakeMetrics{}
		cache := memory.NewStore(0)
		inner := newSemanticSvc(llm, cache, m)
		sf := proxy.NewSingleflightService(inner, m, time.Minute)

		wait := runConcurrently(sf, sameCtx(5), prompts(
			"what is a semantic cache?", "what is a semantic cache?", "what is a semantic cache?",
			"explain semantic caching", "how does a semantic cache work?",
		))
		synctest.Wait()
		assert.Equal(t, int64(1), llm.calls.Load())
		close(llm.release)
		for _, r := range wait() {
			require.NoError(t, r.err)
			assert.Equal(t, "llm-1", r.res.Response.Id)
		}

		assert.Equal(t, int64(2), m.exact.Load(), "two copies of the same text join at the first level")
		assert.Equal(t, int64(2), m.semantic.Load(), "two paraphrases join at the second level")
		assert.Equal(t, int64(1), m.misses.Load())
		assert.Equal(t, int64(4), m.shared.Load())
		assert.Equal(t, int64(5), m.misses.Load()+m.shared.Load()+m.hits.Load(), "every request counted once")
	})
}

func TestSemanticFlight_SequentialRequestsUseCache(t *testing.T) {
	llm := newGatedLLM(nil)
	close(llm.release)
	m := &fakeMetrics{}
	svc := newSemanticSvc(llm, memory.NewStore(0), m)

	first, err := svc.Complete(context.Background(), chatReq("llama3.2", "what is a semantic cache?"))
	require.NoError(t, err)
	second, err := svc.Complete(context.Background(), chatReq("llama3.2", "explain semantic caching"))
	require.NoError(t, err)

	assert.False(t, first.CacheHit)
	assert.True(t, second.CacheHit, "after the leader finished, a paraphrase is an ordinary cache hit")
	assert.False(t, second.Shared)
	assert.Equal(t, int64(1), llm.calls.Load())
}
