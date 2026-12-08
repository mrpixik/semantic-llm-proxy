package proxy_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/proxy"
)

// gatedStore — хранилище, поиск в котором ждёт gate; считает одновременные поиски.
type gatedStore struct {
	gate      chan struct{}
	lookupErr error

	active  atomic.Int64
	peak    atomic.Int64
	lookups atomic.Int64
	stores  atomic.Int64
}

func (s *gatedStore) Lookup(context.Context, []float32, float32) (model.CacheMatch, bool, error) {
	s.lookups.Add(1)
	n := s.active.Add(1)
	for {
		p := s.peak.Load()
		if n <= p || s.peak.CompareAndSwap(p, n) {
			break
		}
	}
	if s.gate != nil {
		<-s.gate
	}
	s.active.Add(-1)
	if s.lookupErr != nil {
		return model.CacheMatch{}, false, s.lookupErr
	}
	return cachedMatch("from store"), true, nil
}

func (s *gatedStore) Store(context.Context, model.CacheEntry) error {
	s.stores.Add(1)
	return nil
}

type lookupOut struct {
	match model.CacheMatch
	hit   bool
	err   error
}

func lookupAsync(ctx context.Context, w *proxy.CacheWorkers) <-chan lookupOut {
	ch := make(chan lookupOut, 1)
	go func() {
		m, hit, err := w.Lookup(ctx, []float32{1}, 0.8)
		ch <- lookupOut{m, hit, err}
	}()
	return ch
}

func TestCacheWorkers_ReturnsStoreResult(t *testing.T) {
	w := proxy.NewCacheWorkers(&gatedStore{}, nil, 2, 4)
	defer w.Close()

	m, hit, err := w.Lookup(context.Background(), []float32{1}, 0.8)

	require.NoError(t, err)
	assert.True(t, hit)
	assert.Equal(t, "entry-1", m.Entry.ID)
}

func TestCacheWorkers_PropagatesLookupError(t *testing.T) {
	storeErr := errors.New("qdrant: connection refused")
	w := proxy.NewCacheWorkers(&gatedStore{lookupErr: storeErr}, nil, 1, 1)
	defer w.Close()

	_, hit, err := w.Lookup(context.Background(), []float32{1}, 0.8)

	require.ErrorIs(t, err, storeErr)
	assert.False(t, hit)
}

func TestCacheWorkers_LimitConcurrentLookups(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := &gatedStore{gate: make(chan struct{})}
		m := observability.NewMetrics()
		w := proxy.NewCacheWorkers(store, m, 2, 16)

		outs := make([]<-chan lookupOut, 5)
		for i := range outs {
			outs[i] = lookupAsync(context.Background(), w)
		}
		synctest.Wait()
		assert.Equal(t, int64(2), store.active.Load(), "no more lookups than workers run at once")
		assert.Equal(t, int64(3), m.Snapshot().Concurrency.PendingLookups)

		close(store.gate)
		for _, ch := range outs {
			r := <-ch
			require.NoError(t, r.err)
			assert.True(t, r.hit)
		}
		assert.Equal(t, int64(2), store.peak.Load())
		assert.Equal(t, int64(0), m.Snapshot().Concurrency.PendingLookups)
		w.Close()
	})
}

func TestCacheWorkers_CanceledRequestIsNotLookedUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := &gatedStore{gate: make(chan struct{})}
		m := observability.NewMetrics()
		w := proxy.NewCacheWorkers(store, m, 1, 16)

		first := lookupAsync(context.Background(), w)
		synctest.Wait()
		ctx, cancel := context.WithCancel(context.Background())
		gone := lookupAsync(ctx, w)
		synctest.Wait()
		cancel()
		require.ErrorIs(t, (<-gone).err, context.Canceled)

		close(store.gate)
		require.NoError(t, (<-first).err)
		w.Close()
		assert.Equal(t, int64(1), store.lookups.Load(), "the queued lookup of a gone client is skipped")
		assert.Equal(t, int64(0), m.Snapshot().Concurrency.PendingLookups)
	})
}

func TestCacheWorkers_StoreBypassesQueue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := &gatedStore{gate: make(chan struct{})}
		w := proxy.NewCacheWorkers(store, nil, 1, 16)

		busy := lookupAsync(context.Background(), w)
		synctest.Wait()
		require.NoError(t, w.Store(context.Background(), model.CacheEntry{ID: "x"}), "store does not wait for busy workers")
		assert.Equal(t, int64(1), store.stores.Load())

		close(store.gate)
		require.NoError(t, (<-busy).err)
		w.Close()
	})
}

func TestCacheWorkers_CloseDrainsQueueAndRejectsNewLookups(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := &gatedStore{gate: make(chan struct{})}
		w := proxy.NewCacheWorkers(store, nil, 1, 16)

		outs := []<-chan lookupOut{lookupAsync(context.Background(), w)}
		synctest.Wait()
		outs = append(outs, lookupAsync(context.Background(), w), lookupAsync(context.Background(), w))
		synctest.Wait()

		var closed atomic.Bool
		go func() {
			w.Close()
			closed.Store(true)
		}()
		synctest.Wait()
		assert.False(t, closed.Load())

		close(store.gate)
		for _, ch := range outs {
			require.NoError(t, (<-ch).err)
		}
		synctest.Wait()
		assert.True(t, closed.Load())

		_, _, err := w.Lookup(context.Background(), []float32{1}, 0.8)
		require.ErrorIs(t, err, proxy.ErrPoolClosed)
	})
}
