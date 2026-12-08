package proxy_test

import (
	"context"
	"fmt"
	"math/rand/v2"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/proxy"
)

// Сквозной тест всей связки под конкурентной нагрузкой: пул эмбеддингов, воркеры поиска,
// in-memory кэш, семантический и точный single-flight. Запросы — перефразировки нескольких
// «намерений»: внутри намерения эмбеддинги близки (сходство выше порога), между намерениями
// ортогональны.

const (
	stackIntents     = 8
	stackParaphrases = 5
	stackDim         = stackIntents + stackParaphrases
)

// stackText — текст j-й перефразировки i-го намерения.
func stackText(intent, para int) string {
	return fmt.Sprintf("intent %d, wording %d", intent, para)
}

// stackVector — эмбеддинг перефразировки: ось намерения плюс небольшая добавка по оси
// формулировки. Сходство внутри намерения не ниже 1/(1+0,3²) ≈ 0,92, между намерениями — 0.
func stackVector(intent, para int) []float32 {
	v := make([]float32, stackDim)
	v[intent] = 1
	v[stackIntents+para] = 0.3
	return v
}

// stackEmbedder строит эмбеддинги по тексту запроса; поддерживает пакеты.
type stackEmbedder struct{ batches atomic.Int64 }

func (e *stackEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	e.batches.Add(1)
	out := make([][]float32, len(texts))
	for i, t := range texts {
		var intent, para int
		if _, err := fmt.Sscanf(t, "intent %d, wording %d", &intent, &para); err != nil {
			return nil, err
		}
		out[i] = stackVector(intent, para)
	}
	return out, nil
}

// stackLLM отвечает текстом запроса и считает вызовы по намерениям.
type stackLLM struct {
	mu    sync.Mutex
	calls map[int]int
}

func (l *stackLLM) Complete(_ context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	prompt := req.Messages[len(req.Messages)-1].Content
	var intent int
	_, _ = fmt.Sscanf(prompt, "intent %d,", &intent)
	l.mu.Lock()
	l.calls[intent]++
	l.mu.Unlock()
	time.Sleep(20 * time.Millisecond) // генерация ответа
	return &dto.ChatCompletionResponse{
		Model:   "llama3.2",
		Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: "answer to " + prompt}}},
	}, nil
}

func TestStack_ConcurrentParaphrasesCallLLMOncePerIntent(t *testing.T) {
	const (
		clients  = 32
		requests = 600
	)
	metrics := observability.NewMetrics()
	emb := &stackEmbedder{}
	pool := proxy.NewEmbeddingPool(emb, metrics, proxy.EmbeddingPoolConfig{Workers: 2, Queue: 256, MaxBatch: 16})
	defer pool.Close()
	// Кэш эмбеддингов меньше числа разных текстов (40), чтобы работало и вытеснение.
	embCache := proxy.NewEmbeddingCache(pool, 24, metrics)
	workers := proxy.NewCacheWorkers(memory.NewStore(0), metrics, 4, 256)
	defer workers.Close()
	llm := &stackLLM{calls: map[int]int{}}

	core := proxy.NewProxyService(noopLogger{}, llm, embCache, workers, metrics, 0.85, proxy.WithSemanticFlight(time.Minute))
	svc := proxy.NewSingleflightService(core, metrics, time.Minute)

	type outcome struct {
		intent int
		answer string
		err    error
	}
	outcomes := make(chan outcome, requests)
	jobs := make(chan [2]int)
	var wg sync.WaitGroup
	for range clients {
		wg.Go(func() {
			for j := range jobs {
				res, err := svc.Complete(context.Background(), chatReq("llama3.2", stackText(j[0], j[1])))
				o := outcome{intent: j[0], err: err}
				if err == nil {
					o.answer = res.Response.Choices[0].Message.Content
				}
				outcomes <- o
			}
		})
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range requests {
		jobs <- [2]int{rng.IntN(stackIntents), rng.IntN(stackParaphrases)}
	}
	close(jobs)
	wg.Wait()
	close(outcomes)

	for o := range outcomes {
		require.NoError(t, o.err)
		assert.True(t, strings.HasPrefix(o.answer, fmt.Sprintf("answer to intent %d,", o.intent)),
			"request of intent %d got %q: answers must never cross intents", o.intent, o.answer)
	}

	llm.mu.Lock()
	for intent := range stackIntents {
		assert.Equal(t, 1, llm.calls[intent], "intent %d: one LLM call, the rest join it or hit the cache", intent)
	}
	llm.mu.Unlock()

	s := metrics.Snapshot()
	assert.Equal(t, int64(requests), s.Requests, "every request is counted exactly once")
	assert.Equal(t, int64(stackIntents), s.Misses)
	assert.Equal(t, int64(requests-stackIntents), s.Hits+s.Shared)
	assert.Equal(t, int64(0), s.Concurrency.PendingEmbeddings)
	assert.Equal(t, int64(0), s.Concurrency.PendingLookups)
	assert.Positive(t, s.Concurrency.EmbeddingBatches)
	assert.Positive(t, s.EmbeddingCache.Hits, "repeated texts are served by the embedding cache")
	assert.Equal(t, s.EmbeddingCache.Misses, int64(s.Concurrency.EmbeddingAvgBatch*float64(s.Concurrency.EmbeddingBatches)+0.5),
		"every embedding cache miss and only a miss reaches the pool")
	t.Logf("hits %d, shared %d, followers exact %d / semantic %d, embedding cache %d/%d, batches %d (avg %.2f)",
		s.Hits, s.Shared, s.Concurrency.Singleflight.Exact, s.Concurrency.Singleflight.Semantic,
		s.EmbeddingCache.Hits, s.EmbeddingCache.Misses, s.Concurrency.EmbeddingBatches, s.Concurrency.EmbeddingAvgBatch)
}
