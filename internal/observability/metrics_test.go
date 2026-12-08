package observability_test

import (
	"encoding/json"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/observability"
)

func TestMetrics_EmptySnapshot(t *testing.T) {
	m := observability.NewMetrics()
	s := m.Snapshot()
	assert.Equal(t, int64(0), s.Requests)
	assert.Equal(t, int64(0), s.Hits)
	assert.Equal(t, int64(0), s.Misses)
	assert.Equal(t, 0.0, s.HitRate)
	assert.Equal(t, 0, s.HitLatency.Count)
	assert.Equal(t, 0, s.MissLatency.Count)
}

func TestMetrics_RecordsCounts(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordHit(10 * time.Millisecond)
	m.RecordHit(20 * time.Millisecond)
	m.RecordMiss(1000 * time.Millisecond)

	s := m.Snapshot()
	assert.Equal(t, int64(3), s.Requests)
	assert.Equal(t, int64(2), s.Hits)
	assert.Equal(t, int64(1), s.Misses)
	assert.InDelta(t, 2.0/3.0, s.HitRate, 1e-9)
	assert.Equal(t, 2, s.HitLatency.Count)
	assert.Equal(t, 1, s.MissLatency.Count)
}

func TestMetrics_PercentilesOnKnownData(t *testing.T) {
	m := observability.NewMetrics()
	// 10 точек: 10, 20, 30, ..., 100 ms
	for i := 1; i <= 10; i++ {
		m.RecordHit(time.Duration(i*10) * time.Millisecond)
	}
	s := m.Snapshot()

	// p50 у nearest-rank на 10 точках = индекс ceil(0.5*10)-1 = 4 → 50 ms
	assert.InDelta(t, 50.0, s.HitLatency.P50Ms, 0.001)
	// p95 = ceil(0.95*10)-1 = 9 → 100 ms
	assert.InDelta(t, 100.0, s.HitLatency.P95Ms, 0.001)
	// p99 = ceil(0.99*10)-1 = 9 → 100 ms
	assert.InDelta(t, 100.0, s.HitLatency.P99Ms, 0.001)
}

func TestMetrics_P99DiffersFromP95OnLargeSample(t *testing.T) {
	m := observability.NewMetrics()
	// 100 точек: 1, 2, ..., 100 ms — на такой выборке p95 и p99 различимы
	for i := 1; i <= 100; i++ {
		m.RecordMiss(time.Duration(i) * time.Millisecond)
	}
	s := m.Snapshot()

	assert.Equal(t, 100, s.MissLatency.Count)
	assert.InDelta(t, 50.0, s.MissLatency.P50Ms, 0.001)
	assert.InDelta(t, 95.0, s.MissLatency.P95Ms, 0.001)
	assert.InDelta(t, 99.0, s.MissLatency.P99Ms, 0.001)
}

func TestMetrics_HitRateZeroWhenNoRequests(t *testing.T) {
	m := observability.NewMetrics()
	s := m.Snapshot()
	assert.Equal(t, 0.0, s.HitRate, "hit rate must be 0 when no requests, not NaN")
}

func TestMetrics_SnapshotIsImmutableCopy(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordHit(10 * time.Millisecond)

	s1 := m.Snapshot()
	m.RecordHit(20 * time.Millisecond)
	s2 := m.Snapshot()

	assert.Equal(t, int64(1), s1.Hits, "earlier snapshot must not change retroactively")
	assert.Equal(t, int64(2), s2.Hits)
}

func TestMetrics_RecordsEvictionsByReason(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordEviction("capacity", 3)
	m.RecordEviction("expired", 2)
	m.RecordEviction("capacity", 1)
	m.RecordEviction("unknown", 5) // игнорируется

	s := m.Snapshot()
	assert.Equal(t, int64(4), s.Evictions.Capacity)
	assert.Equal(t, int64(2), s.Evictions.Expired)
}

func TestSnapshot_JSONShape(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordHit(15 * time.Millisecond)
	m.RecordMiss(1500 * time.Millisecond)

	raw, err := json.Marshal(m.Snapshot())
	require.NoError(t, err)

	// проверяем, что ключи именно те, что ждёт фронт/потребитель
	var asMap map[string]any
	require.NoError(t, json.Unmarshal(raw, &asMap))
	for _, k := range []string{"requests", "hits", "misses", "shared", "hit_rate", "hit_latency", "miss_latency", "shared_latency", "evictions", "concurrency", "embedding_cache"} {
		_, ok := asMap[k]
		assert.True(t, ok, "missing key %q in snapshot JSON", k)
	}
	ev, ok := asMap["evictions"].(map[string]any)
	require.True(t, ok, "evictions must be a JSON object")
	assert.Contains(t, ev, "capacity")
	assert.Contains(t, ev, "expired")

	conc, ok := asMap["concurrency"].(map[string]any)
	require.True(t, ok, "concurrency must be a JSON object")
	for _, k := range []string{"current_in_flight_requests", "peak_concurrency", "pending_cache_lookups",
		"pending_embeddings", "singleflight", "embedding_batches", "embedding_avg_batch_size"} {
		assert.Contains(t, conc, k)
	}
	sf, ok := conc["singleflight"].(map[string]any)
	require.True(t, ok, "singleflight must be a JSON object")
	assert.Contains(t, sf, "exact")
	assert.Contains(t, sf, "semantic")

	ec, ok := asMap["embedding_cache"].(map[string]any)
	require.True(t, ok, "embedding_cache must be a JSON object")
	for _, k := range []string{"hits", "misses", "hit_rate"} {
		assert.Contains(t, ec, k)
	}

	for _, lat := range []string{"hit_latency", "miss_latency", "shared_latency"} {
		latMap, ok := asMap[lat].(map[string]any)
		require.True(t, ok, "%q must be a JSON object", lat)
		for _, k := range []string{"count", "p50_ms", "p95_ms", "p99_ms"} {
			_, ok := latMap[k]
			assert.True(t, ok, "missing key %q in %q", k, lat)
		}
	}
}

func TestMetrics_SharedRequestsCountedSeparately(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordHit(10 * time.Millisecond)
	m.RecordMiss(1500 * time.Millisecond)
	m.RecordShared(1400 * time.Millisecond)
	m.RecordShared(1450 * time.Millisecond)

	s := m.Snapshot()
	assert.Equal(t, int64(4), s.Requests)
	assert.Equal(t, int64(2), s.Shared)
	assert.InDelta(t, 0.25, s.HitRate, 1e-9, "общие ответы не считаются попаданиями")
	assert.Equal(t, 2, s.SharedLatency.Count)
	assert.InDelta(t, 1450.0, s.SharedLatency.P95Ms, 1e-9)
}

func TestMetrics_InFlightAndPeak(t *testing.T) {
	m := observability.NewMetrics()
	m.RequestStarted()
	m.RequestStarted()
	m.RequestStarted()
	m.RequestFinished()
	m.RequestFinished()
	m.RequestStarted()

	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(2), s.InFlight)
	assert.Equal(t, int64(2), m.InFlight())
	assert.Equal(t, int64(3), s.Peak, "пик не уменьшается после завершения запросов")
}

func TestMetrics_PeakUnderConcurrentStarts(t *testing.T) {
	const n = 64
	m := observability.NewMetrics()

	var started, finished sync.WaitGroup
	release := make(chan struct{})
	started.Add(n)
	finished.Add(n)
	for range n {
		go func() {
			defer finished.Done()
			m.RequestStarted()
			started.Done()
			<-release // все n запросов одновременно «в работе»
			m.RequestFinished()
		}()
	}
	started.Wait()
	assert.Equal(t, int64(n), m.InFlight())
	close(release)
	finished.Wait()

	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(0), s.InFlight)
	assert.Equal(t, int64(n), s.Peak)
}

func TestMetrics_QueueGauges(t *testing.T) {
	m := observability.NewMetrics()
	m.AddPendingLookups(3)
	m.AddPendingLookups(-1)
	m.AddPendingEmbeddings(5)
	m.AddPendingEmbeddings(-5)

	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(2), s.PendingLookups)
	assert.Equal(t, int64(0), s.PendingEmbeddings)
}

func TestMetrics_EmbeddingBatches(t *testing.T) {
	m := observability.NewMetrics()
	assert.Equal(t, 0.0, m.Snapshot().Concurrency.EmbeddingAvgBatch, "нет пакетов — нет деления на ноль")

	m.RecordEmbeddingBatch(3)
	m.RecordEmbeddingBatch(5)
	s := m.Snapshot().Concurrency
	assert.Equal(t, int64(2), s.EmbeddingBatches)
	assert.InDelta(t, 4.0, s.EmbeddingAvgBatch, 1e-9)
}

func TestMetrics_CoalescedByKind(t *testing.T) {
	m := observability.NewMetrics()
	m.RecordCoalesced(observability.CoalescedExact)
	m.RecordCoalesced(observability.CoalescedExact)
	m.RecordCoalesced(observability.CoalescedSemantic)
	m.RecordCoalesced("unknown")

	s := m.Snapshot().Concurrency.Singleflight
	assert.Equal(t, int64(2), s.Exact)
	assert.Equal(t, int64(1), s.Semantic)
}

func TestMetrics_EmbeddingCache(t *testing.T) {
	m := observability.NewMetrics()
	assert.Equal(t, 0.0, m.Snapshot().EmbeddingCache.HitRate, "нет обращений — нет деления на ноль")

	m.RecordEmbeddingCache(false)
	m.RecordEmbeddingCache(true)
	m.RecordEmbeddingCache(true)
	m.RecordEmbeddingCache(true)

	s := m.Snapshot().EmbeddingCache
	assert.Equal(t, int64(3), s.Hits)
	assert.Equal(t, int64(1), s.Misses)
	assert.InDelta(t, 0.75, s.HitRate, 1e-9)
}
