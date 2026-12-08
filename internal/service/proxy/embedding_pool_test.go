package proxy_test

import (
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/proxy"
)

// fakeBatchEmbedder записывает пакеты и возвращает для текста вектор {длина текста}.
// Пока gate не закрыт, каждый вызов ждёт его.
type fakeBatchEmbedder struct {
	gate chan struct{}
	err  error

	mu      sync.Mutex
	batches [][]string
}

func (f *fakeBatchEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	f.mu.Lock()
	f.batches = append(f.batches, append([]string(nil), texts...))
	f.mu.Unlock()
	if f.gate != nil {
		<-f.gate
	}
	if f.err != nil {
		return nil, f.err
	}
	for _, t := range texts {
		if strings.HasPrefix(t, "bad") {
			return nil, service.ErrInvalidRequest
		}
	}
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = []float32{float32(len(t))}
	}
	return out, nil
}

func (f *fakeBatchEmbedder) sizes() []int {
	f.mu.Lock()
	defer f.mu.Unlock()
	s := make([]int, len(f.batches))
	for i, b := range f.batches {
		s[i] = len(b)
	}
	return s
}

type embedOut struct {
	vec []float32
	err error
}

// embedAsync запускает Embed в горутине; результат придёт в возвращённый канал.
func embedAsync(ctx context.Context, p *proxy.EmbeddingPool, text string) <-chan embedOut {
	ch := make(chan embedOut, 1)
	go func() {
		v, err := p.Embed(ctx, text)
		ch <- embedOut{v, err}
	}()
	return ch
}

func TestEmbeddingPool_SingleRequestGoesImmediately(t *testing.T) {
	emb := &fakeBatchEmbedder{}
	m := observability.NewMetrics()
	p := proxy.NewEmbeddingPool(emb, m, proxy.EmbeddingPoolConfig{Workers: 2, Queue: 8, MaxBatch: 16})
	defer p.Close()

	vec, err := p.Embed(context.Background(), "hello")

	require.NoError(t, err)
	assert.Equal(t, []float32{5}, vec)
	assert.Equal(t, []int{1}, emb.sizes())
	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(1), s.EmbeddingBatches)
	assert.Equal(t, int64(0), s.PendingEmbeddings)
}

func TestEmbeddingPool_QueuedRequestsFormOneBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{})}
		m := observability.NewMetrics()
		p := proxy.NewEmbeddingPool(emb, m, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 16})

		first := embedAsync(context.Background(), p, "a")
		synctest.Wait() // воркер занят первым пакетом
		texts := []string{"bb", "ccc", "dddd", "eeeee"}
		outs := make([]<-chan embedOut, len(texts))
		for i, txt := range texts {
			outs[i] = embedAsync(context.Background(), p, txt)
		}
		synctest.Wait()
		assert.Equal(t, int64(len(texts)), m.Snapshot().Concurrency.PendingEmbeddings)

		close(emb.gate)
		require.NoError(t, (<-first).err)
		for i, ch := range outs {
			r := <-ch
			require.NoError(t, r.err)
			assert.Equal(t, []float32{float32(len(texts[i]))}, r.vec, "each request gets its own vector")
		}
		assert.Equal(t, []int{1, 4}, emb.sizes(), "requests that queued up while the worker was busy go in one batch")
		s := m.Snapshot().Concurrency
		assert.InDelta(t, 2.5, s.EmbeddingAvgBatch, 1e-9)
		assert.Equal(t, int64(0), s.PendingEmbeddings)
		p.Close()
	})
}

func TestEmbeddingPool_MaxBatchLimitsBatchSize(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{})}
		p := proxy.NewEmbeddingPool(emb, nil, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 2})

		outs := []<-chan embedOut{embedAsync(context.Background(), p, "first")}
		synctest.Wait()
		for range 5 {
			outs = append(outs, embedAsync(context.Background(), p, "x"))
		}
		synctest.Wait()
		close(emb.gate)
		for _, ch := range outs {
			require.NoError(t, (<-ch).err)
		}
		assert.Equal(t, []int{1, 2, 2, 1}, emb.sizes())
		p.Close()
	})
}

func TestEmbeddingPool_MaxWaitCollectsLateArrivals(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{}
		p := proxy.NewEmbeddingPool(emb, nil, proxy.EmbeddingPoolConfig{
			Workers: 1, Queue: 16, MaxBatch: 16, MaxWait: 10 * time.Millisecond,
		})

		start := time.Now()
		first := embedAsync(context.Background(), p, "a")
		time.Sleep(3 * time.Millisecond)
		second := embedAsync(context.Background(), p, "bb")
		time.Sleep(3 * time.Millisecond)
		third := embedAsync(context.Background(), p, "ccc")

		for _, ch := range []<-chan embedOut{first, second, third} {
			require.NoError(t, (<-ch).err)
		}
		assert.Equal(t, []int{3}, emb.sizes(), "requests within MaxWait of the first one share its batch")
		assert.Equal(t, 10*time.Millisecond, time.Since(start), "the batch leaves when MaxWait expires")
		p.Close()
	})
}

func TestEmbeddingPool_SkipsCanceledRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{})}
		m := observability.NewMetrics()
		p := proxy.NewEmbeddingPool(emb, m, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 16})

		first := embedAsync(context.Background(), p, "first")
		synctest.Wait()
		ctx, cancel := context.WithCancel(context.Background())
		gone := embedAsync(ctx, p, "client left")
		kept := embedAsync(context.Background(), p, "kept")
		synctest.Wait()
		cancel()
		require.ErrorIs(t, (<-gone).err, context.Canceled)

		close(emb.gate)
		require.NoError(t, (<-first).err)
		require.NoError(t, (<-kept).err)
		emb.mu.Lock()
		assert.Equal(t, [][]string{{"first"}, {"kept"}}, emb.batches, "a canceled request is not sent to the model")
		emb.mu.Unlock()
		assert.Equal(t, int64(0), m.Snapshot().Concurrency.PendingEmbeddings)
		p.Close()
	})
}

func TestEmbeddingPool_BatchErrorReachesEveryRequest(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{}), err: service.ErrEmbeddingUnavailable}
		p := proxy.NewEmbeddingPool(emb, nil, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 16})

		outs := []<-chan embedOut{embedAsync(context.Background(), p, "a")}
		synctest.Wait()
		outs = append(outs, embedAsync(context.Background(), p, "b"), embedAsync(context.Background(), p, "c"))
		synctest.Wait()
		close(emb.gate)
		for _, ch := range outs {
			require.ErrorIs(t, (<-ch).err, service.ErrEmbeddingUnavailable)
		}
		assert.Equal(t, []int{1, 2}, emb.sizes(), "unavailability is not retried text by text")
		p.Close()
	})
}

func TestEmbeddingPool_RejectedBatchIsRetriedPerText(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{})}
		p := proxy.NewEmbeddingPool(emb, nil, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 16})

		first := embedAsync(context.Background(), p, "first")
		synctest.Wait()
		good1 := embedAsync(context.Background(), p, "good")
		bad := embedAsync(context.Background(), p, "bad input")
		good2 := embedAsync(context.Background(), p, "fine")
		synctest.Wait()
		close(emb.gate)

		require.NoError(t, (<-first).err)
		r := <-good1
		require.NoError(t, r.err)
		assert.Equal(t, []float32{4}, r.vec)
		require.ErrorIs(t, (<-bad).err, service.ErrInvalidRequest, "only the offending request fails")
		require.NoError(t, (<-good2).err)
		assert.Equal(t, []int{1, 3, 1, 1, 1}, emb.sizes())
		p.Close()
	})
}

func TestEmbeddingPool_CloseDrainsQueueAndRejectsNewRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		emb := &fakeBatchEmbedder{gate: make(chan struct{})}
		p := proxy.NewEmbeddingPool(emb, nil, proxy.EmbeddingPoolConfig{Workers: 1, Queue: 16, MaxBatch: 2})

		outs := []<-chan embedOut{embedAsync(context.Background(), p, "a")}
		synctest.Wait()
		for range 3 {
			outs = append(outs, embedAsync(context.Background(), p, "q"))
		}
		synctest.Wait()

		var closed atomic.Bool
		go func() {
			p.Close()
			closed.Store(true)
		}()
		synctest.Wait()
		assert.False(t, closed.Load(), "Close waits for queued requests")

		close(emb.gate)
		for _, ch := range outs {
			require.NoError(t, (<-ch).err, "requests accepted before Close are served")
		}
		synctest.Wait()
		assert.True(t, closed.Load())

		_, err := p.Embed(context.Background(), "late")
		require.ErrorIs(t, err, proxy.ErrPoolClosed)
	})
}
