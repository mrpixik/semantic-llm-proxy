package observability

import (
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// Metrics — in-memory сборщик статистики работы прокси.
// Считает количество cache hit/miss и латентности отдельно по обоим случаям,
// чтобы можно было сравнить ускорение от кэша.
type Metrics struct {
	hits   atomic.Int64
	misses atomic.Int64

	evictedCapacity atomic.Int64
	evictedExpired  atomic.Int64

	mu            sync.Mutex
	hitLatencies  []time.Duration
	missLatencies []time.Duration
}

func NewMetrics() *Metrics {
	return &Metrics{}
}

// RecordEviction учитывает вытесненные записи: reason — "capacity" (кэш переполнен)
// или "expired" (истёк TTL). Прочие причины игнорируются.
func (m *Metrics) RecordEviction(reason string, n int) {
	switch reason {
	case "capacity":
		m.evictedCapacity.Add(int64(n))
	case "expired":
		m.evictedExpired.Add(int64(n))
	}
}

func (m *Metrics) RecordHit(d time.Duration) {
	m.hits.Add(1)
	m.mu.Lock()
	m.hitLatencies = append(m.hitLatencies, d)
	m.mu.Unlock()
}

func (m *Metrics) RecordMiss(d time.Duration) {
	m.misses.Add(1)
	m.mu.Lock()
	m.missLatencies = append(m.missLatencies, d)
	m.mu.Unlock()
}

// Snapshot возвращает мгновенный срез метрик. Безопасен для конкурентного вызова.
func (m *Metrics) Snapshot() Snapshot {
	hits := m.hits.Load()
	misses := m.misses.Load()
	total := hits + misses

	var hitRate float64
	if total > 0 {
		hitRate = float64(hits) / float64(total)
	}

	m.mu.Lock()
	hitLat := append([]time.Duration(nil), m.hitLatencies...)
	missLat := append([]time.Duration(nil), m.missLatencies...)
	m.mu.Unlock()

	return Snapshot{
		Requests:    total,
		Hits:        hits,
		Misses:      misses,
		HitRate:     hitRate,
		HitLatency:  latencyStats(hitLat),
		MissLatency: latencyStats(missLat),
		Evictions: EvictionStats{
			Capacity: m.evictedCapacity.Load(),
			Expired:  m.evictedExpired.Load(),
		},
	}
}

type Snapshot struct {
	Requests    int64         `json:"requests"`
	Hits        int64         `json:"hits"`
	Misses      int64         `json:"misses"`
	HitRate     float64       `json:"hit_rate"`
	HitLatency  LatencyStats  `json:"hit_latency"`
	MissLatency LatencyStats  `json:"miss_latency"`
	Evictions   EvictionStats `json:"evictions"`
}

// EvictionStats — сколько записей удалено из кэша и почему.
type EvictionStats struct {
	Capacity int64 `json:"capacity"` // вытеснены при переполнении
	Expired  int64 `json:"expired"`  // удалены по истечении TTL
}

type LatencyStats struct {
	Count int     `json:"count"`
	P50Ms float64 `json:"p50_ms"`
	P95Ms float64 `json:"p95_ms"`
	P99Ms float64 `json:"p99_ms"`
}

func latencyStats(samples []time.Duration) LatencyStats {
	if len(samples) == 0 {
		return LatencyStats{}
	}
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	return LatencyStats{
		Count: len(samples),
		P50Ms: percentileMs(samples, 50),
		P95Ms: percentileMs(samples, 95),
		P99Ms: percentileMs(samples, 99),
	}
}

// percentileMs возвращает p-й процентиль (nearest-rank) в миллисекундах.
// samples должен быть отсортирован по возрастанию.
func percentileMs(sorted []time.Duration, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return float64(sorted[idx].Microseconds()) / 1000.0
}
