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
//
// Каждый успешно обслуженный запрос учитывается ровно в одной из трёх групп:
//   - hit — ответ взят из кэша (в том числе запросом, присоединившимся к чужому поиску);
//   - miss — запрос сам обратился к LLM;
//   - shared — ответ получен от параллельного запроса, который обратился к LLM (single-flight).
type Metrics struct {
	hits   atomic.Int64
	misses atomic.Int64
	shared atomic.Int64

	evictedCapacity atomic.Int64
	evictedExpired  atomic.Int64

	// Конкурентность.
	inFlight          atomic.Int64 // запросы к /v1, которые обрабатываются сейчас
	peak              atomic.Int64 // максимум inFlight за время работы
	pendingLookups    atomic.Int64 // поиски в кэше, ждущие свободного воркера
	pendingEmbeddings atomic.Int64 // тексты, ждущие отправки в модель эмбеддингов
	followersExact    atomic.Int64 // запросы, присоединившиеся к вычислению с тем же ключом
	followersSemantic atomic.Int64 // запросы, присоединившиеся к вычислению близкого запроса
	embeddingBatches  atomic.Int64 // пакетов отправлено в модель эмбеддингов
	embeddingTexts    atomic.Int64 // текстов в этих пакетах

	// Кэш «точный текст → эмбеддинг».
	embeddingCacheHits   atomic.Int64
	embeddingCacheMisses atomic.Int64

	mu              sync.Mutex
	hitLatencies    []time.Duration
	missLatencies   []time.Duration
	sharedLatencies []time.Duration
}

// Виды присоединения к чужому вычислению (RecordCoalesced).
const (
	CoalescedExact    = "exact"    // тот же ключ single-flight: та же модель и тот же текст
	CoalescedSemantic = "semantic" // близкий эмбеддинг к запросу, который сейчас обращается к LLM
)

func NewMetrics() *Metrics {
	return &Metrics{}
}

// RequestStarted отмечает начало обработки запроса и обновляет пик одновременных запросов.
func (m *Metrics) RequestStarted() {
	n := m.inFlight.Add(1)
	for {
		p := m.peak.Load()
		if n <= p || m.peak.CompareAndSwap(p, n) {
			return
		}
	}
}

// RequestFinished отмечает завершение обработки запроса.
func (m *Metrics) RequestFinished() {
	m.inFlight.Add(-1)
}

// InFlight — число запросов, которые обрабатываются сейчас.
func (m *Metrics) InFlight() int64 {
	return m.inFlight.Load()
}

// AddPendingLookups меняет число поисков в кэше, ждущих воркера.
func (m *Metrics) AddPendingLookups(delta int) {
	m.pendingLookups.Add(int64(delta))
}

// AddPendingEmbeddings меняет число текстов, ждущих отправки в модель эмбеддингов.
func (m *Metrics) AddPendingEmbeddings(delta int) {
	m.pendingEmbeddings.Add(int64(delta))
}

// RecordEmbeddingBatch учитывает пакет из size текстов, отправленный в модель эмбеддингов.
func (m *Metrics) RecordEmbeddingBatch(size int) {
	m.embeddingBatches.Add(1)
	m.embeddingTexts.Add(int64(size))
}

// RecordEmbeddingCache учитывает обращение к кэшу эмбеддингов: hit — эмбеддинг текста
// уже был в кэше и модель не вызывалась.
func (m *Metrics) RecordEmbeddingCache(hit bool) {
	if hit {
		m.embeddingCacheHits.Add(1)
	} else {
		m.embeddingCacheMisses.Add(1)
	}
}

// RecordCoalesced учитывает запрос, который не стал вычислять ответ сам, а присоединился
// к уже выполняющемуся вычислению: kind — CoalescedExact или CoalescedSemantic.
func (m *Metrics) RecordCoalesced(kind string) {
	switch kind {
	case CoalescedExact:
		m.followersExact.Add(1)
	case CoalescedSemantic:
		m.followersSemantic.Add(1)
	}
}

// RecordShared учитывает запрос, получивший ответ параллельного запроса, который обратился к LLM.
func (m *Metrics) RecordShared(d time.Duration) {
	m.shared.Add(1)
	m.mu.Lock()
	m.sharedLatencies = append(m.sharedLatencies, d)
	m.mu.Unlock()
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
	shared := m.shared.Load()
	total := hits + misses + shared

	var hitRate float64
	if total > 0 {
		hitRate = float64(hits) / float64(total)
	}

	m.mu.Lock()
	hitLat := append([]time.Duration(nil), m.hitLatencies...)
	missLat := append([]time.Duration(nil), m.missLatencies...)
	sharedLat := append([]time.Duration(nil), m.sharedLatencies...)
	m.mu.Unlock()

	batches := m.embeddingBatches.Load()
	var avgBatch float64
	if batches > 0 {
		avgBatch = float64(m.embeddingTexts.Load()) / float64(batches)
	}

	ecHits, ecMisses := m.embeddingCacheHits.Load(), m.embeddingCacheMisses.Load()
	var ecHitRate float64
	if ecHits+ecMisses > 0 {
		ecHitRate = float64(ecHits) / float64(ecHits+ecMisses)
	}

	return Snapshot{
		Requests:      total,
		Hits:          hits,
		Misses:        misses,
		Shared:        shared,
		HitRate:       hitRate,
		HitLatency:    latencyStats(hitLat),
		MissLatency:   latencyStats(missLat),
		SharedLatency: latencyStats(sharedLat),
		Evictions: EvictionStats{
			Capacity: m.evictedCapacity.Load(),
			Expired:  m.evictedExpired.Load(),
		},
		Concurrency: ConcurrencyStats{
			InFlight:          m.inFlight.Load(),
			Peak:              m.peak.Load(),
			PendingLookups:    m.pendingLookups.Load(),
			PendingEmbeddings: m.pendingEmbeddings.Load(),
			Singleflight: FollowerStats{
				Exact:    m.followersExact.Load(),
				Semantic: m.followersSemantic.Load(),
			},
			EmbeddingBatches:  batches,
			EmbeddingAvgBatch: avgBatch,
		},
		EmbeddingCache: EmbeddingCacheStats{
			Hits:    ecHits,
			Misses:  ecMisses,
			HitRate: ecHitRate,
		},
	}
}

type Snapshot struct {
	Requests int64 `json:"requests"` // hits + misses + shared
	Hits     int64 `json:"hits"`
	Misses   int64 `json:"misses"` // столько же было обращений к LLM
	// Shared — запросы, получившие ответ параллельного запроса вместо своего обращения к LLM.
	Shared        int64            `json:"shared"`
	HitRate       float64          `json:"hit_rate"` // hits / requests
	HitLatency    LatencyStats     `json:"hit_latency"`
	MissLatency   LatencyStats     `json:"miss_latency"`
	SharedLatency LatencyStats     `json:"shared_latency"`
	Evictions     EvictionStats    `json:"evictions"`
	Concurrency   ConcurrencyStats `json:"concurrency"`
	// EmbeddingCache — кэш «точный текст → эмбеддинг»: при попадании модель не вызывается.
	EmbeddingCache EmbeddingCacheStats `json:"embedding_cache"`
}

// EmbeddingCacheStats — обращения к кэшу эмбеддингов.
type EmbeddingCacheStats struct {
	Hits    int64   `json:"hits"`     // эмбеддинг взят из кэша
	Misses  int64   `json:"misses"`   // эмбеддинг вычислила модель
	HitRate float64 `json:"hit_rate"` // hits / (hits + misses)
}

// ConcurrencyStats — нагрузка на прокси и работа механизмов параллельной обработки.
type ConcurrencyStats struct {
	InFlight          int64 `json:"current_in_flight_requests"` // обрабатываются сейчас
	Peak              int64 `json:"peak_concurrency"`           // максимум одновременных запросов
	PendingLookups    int64 `json:"pending_cache_lookups"`      // очередь к воркерам поиска в кэше
	PendingEmbeddings int64 `json:"pending_embeddings"`         // очередь к пулу эмбеддингов
	// Singleflight — сколько запросов присоединилось к чужому вычислению вместо своего.
	Singleflight      FollowerStats `json:"singleflight"`
	EmbeddingBatches  int64         `json:"embedding_batches"`        // пакетов отправлено в модель
	EmbeddingAvgBatch float64       `json:"embedding_avg_batch_size"` // текстов в среднем пакете
}

// FollowerStats — ведомые запросы single-flight по виду совпадения с ведущим.
type FollowerStats struct {
	Exact    int64 `json:"exact"`    // та же модель и тот же текст запроса
	Semantic int64 `json:"semantic"` // эмбеддинг близок к запросу, который сейчас обращается к LLM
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
