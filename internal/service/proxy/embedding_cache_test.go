package proxy_test

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/proxy"
)

// countingEmbedder возвращает для текста вектор {длина текста, 1} и считает вызовы.
type countingEmbedder struct {
	err   error
	calls atomic.Int64
}

func (e *countingEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	e.calls.Add(1)
	if e.err != nil {
		return nil, e.err
	}
	return []float32{float32(len(text)), 1}, nil
}

func TestEmbeddingCache_RepeatedTextSkipsModel(t *testing.T) {
	emb := &countingEmbedder{}
	m := observability.NewMetrics()
	c := proxy.NewEmbeddingCache(emb, 8, m)

	first, err := c.Embed(context.Background(), "hello")
	require.NoError(t, err)
	second, err := c.Embed(context.Background(), "hello")
	require.NoError(t, err)

	assert.Equal(t, []float32{5, 1}, first)
	assert.Equal(t, first, second)
	assert.Equal(t, int64(1), emb.calls.Load(), "the model computes the text once")
	s := m.Snapshot().EmbeddingCache
	assert.Equal(t, int64(1), s.Hits)
	assert.Equal(t, int64(1), s.Misses)
}

func TestEmbeddingCache_WhitespaceVariantsShareEntry(t *testing.T) {
	emb := &countingEmbedder{}
	c := proxy.NewEmbeddingCache(emb, 8, nil)

	_, err := c.Embed(context.Background(), "What  is\tGo?")
	require.NoError(t, err)
	_, err = c.Embed(context.Background(), "  What is Go?\n")
	require.NoError(t, err)

	assert.Equal(t, int64(1), emb.calls.Load())
	assert.Equal(t, 1, c.Len())
}

func TestEmbeddingCache_EvictsLeastRecentlyUsed(t *testing.T) {
	emb := &countingEmbedder{}
	c := proxy.NewEmbeddingCache(emb, 2, nil)
	embed := func(text string) {
		t.Helper()
		_, err := c.Embed(context.Background(), text)
		require.NoError(t, err)
	}

	embed("a")
	embed("bb")
	embed("a")   // a — самый свежий
	embed("ccc") // вытесняет bb
	require.Equal(t, int64(3), emb.calls.Load())
	assert.Equal(t, 2, c.Len())

	embed("a")
	assert.Equal(t, int64(3), emb.calls.Load(), "a survived as recently used")
	embed("bb")
	assert.Equal(t, int64(4), emb.calls.Load(), "bb was least recently used and had to be recomputed")
}

func TestEmbeddingCache_ErrorsAreNotCached(t *testing.T) {
	emb := &countingEmbedder{err: service.ErrEmbeddingUnavailable}
	m := observability.NewMetrics()
	c := proxy.NewEmbeddingCache(emb, 8, m)

	_, err := c.Embed(context.Background(), "q")
	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
	_, err = c.Embed(context.Background(), "q")
	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
	assert.Equal(t, int64(2), emb.calls.Load())
	assert.Equal(t, 0, c.Len())

	emb.err = nil
	vec, err := c.Embed(context.Background(), "q")
	require.NoError(t, err)
	assert.Equal(t, []float32{1, 1}, vec)
	assert.Equal(t, int64(3), m.Snapshot().EmbeddingCache.Misses)
}

// aliasingEmbedder отдаёт один и тот же срез на каждый вызов.
type aliasingEmbedder struct{ vec []float32 }

func (e *aliasingEmbedder) Embed(context.Context, string) ([]float32, error) { return e.vec, nil }

func TestEmbeddingCache_ValuesAreIsolated(t *testing.T) {
	emb := &aliasingEmbedder{vec: []float32{1, 2, 3}}
	c := proxy.NewEmbeddingCache(emb, 8, nil)

	first, err := c.Embed(context.Background(), "q")
	require.NoError(t, err)
	first[0] = 100   // вызывающий портит свой вектор
	emb.vec[1] = 200 // модель переиспользует свой буфер

	second, err := c.Embed(context.Background(), "q")
	require.NoError(t, err)
	assert.Equal(t, []float32{1, 2, 3}, second, "the cache keeps its own copy and hands out copies")
	second[2] = 300
	third, err := c.Embed(context.Background(), "q")
	require.NoError(t, err)
	assert.Equal(t, []float32{1, 2, 3}, third)
}

func TestEmbeddingCache_ConcurrentAccess(t *testing.T) {
	emb := &countingEmbedder{}
	m := observability.NewMetrics()
	c := proxy.NewEmbeddingCache(emb, 16, m)

	const goroutines, calls, texts = 32, 200, 40
	var wg sync.WaitGroup
	for g := range goroutines {
		wg.Go(func() {
			for i := range calls {
				text := fmt.Sprintf("text-%d", (g*7+i)%texts)
				vec, err := c.Embed(context.Background(), text)
				if !assert.NoError(t, err) {
					return
				}
				assert.Equal(t, float32(len(text)), vec[0])
			}
		})
	}
	wg.Wait()

	assert.LessOrEqual(t, c.Len(), 16)
	s := m.Snapshot().EmbeddingCache
	assert.Equal(t, int64(goroutines*calls), s.Hits+s.Misses)
	assert.Equal(t, s.Misses, emb.calls.Load(), "every miss and only a miss reaches the model")
}
