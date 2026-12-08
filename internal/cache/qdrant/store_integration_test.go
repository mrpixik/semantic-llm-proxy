//go:build integration

// Интеграционные тесты на живом Qdrant. Запуск:
//
//	docker compose up -d qdrant
//	go test -tags=integration ./internal/cache/qdrant/
//
// Адрес берётся из QDRANT_HOST и QDRANT_PORT (по умолчанию 127.0.0.1:6334).
// Каждый тест работает в своей временной коллекции и удаляет её в конце.
package qdrant_test

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"
	"uuid"

	qc "github.com/qdrant/go-client/qdrant"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/cache/eviction"
	qdrantcache "semantic-llm-proxy/internal/cache/qdrant"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

func integrationConfig(t *testing.T) qdrantcache.Config {
	t.Helper()
	host := os.Getenv("QDRANT_HOST")
	if host == "" {
		host = "127.0.0.1" // не localhost: см. комментарий к config.Qdrant.Host
	}
	port := 6334
	if p := os.Getenv("QDRANT_PORT"); p != "" {
		var err error
		port, err = strconv.Atoi(p)
		require.NoError(t, err)
	}
	return qdrantcache.Config{
		Host:       host,
		Port:       port,
		Collection: "it_" + uuid.New().String()[:8],
		VectorSize: 4,
		Timeout:    5 * time.Second,
	}
}

// dropCollection удаляет временную коллекцию напрямую через клиент.
func dropCollection(t *testing.T, cfg qdrantcache.Config) {
	t.Helper()
	c, err := qc.NewClient(&qc.Config{Host: cfg.Host, Port: cfg.Port, SkipCompatibilityCheck: true})
	require.NoError(t, err)
	defer c.Close()
	require.NoError(t, c.DeleteCollection(context.Background(), cfg.Collection))
}

func newEntry(vec []float32, answer string) model.CacheEntry {
	now := time.Now()
	return model.CacheEntry{
		ID:        uuid.New().String(),
		Embedding: vec,
		Prompt:    "question about " + answer,
		Model:     "llama3.2",
		Response: dto.ChatCompletionResponse{
			Id:      "cmpl-" + answer,
			Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: answer}}},
		},
		CreatedAt:    now,
		LastAccessAt: now,
	}
}

func TestIntegration_StoreLookupCount(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err, "is Qdrant running? docker compose up -d qdrant")
	t.Cleanup(func() {
		_ = s.Close()
		dropCollection(t, cfg)
	})

	require.NoError(t, s.Ping(ctx))

	// пустая коллекция → промах
	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)
	require.NoError(t, err)
	assert.False(t, hit)

	paris := newEntry([]float32{1, 0, 0, 0}, "Paris")
	tokyo := newEntry([]float32{0, 1, 0, 0}, "Tokyo")
	require.NoError(t, s.Store(ctx, paris))
	require.NoError(t, s.Store(ctx, tokyo))

	n, err := s.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(2), n)

	// близкий к Paris вектор: cos([1,0.1,0,0], [1,0,0,0]) ≈ 0.995
	match, hit, err := s.Lookup(ctx, []float32{1, 0.1, 0, 0}, 0.75)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, paris.ID, match.Entry.ID)
	assert.Equal(t, "Paris", match.Entry.Response.Choices[0].Message.Content)
	assert.Equal(t, paris.Prompt, match.Entry.Prompt)
	assert.InDelta(t, 0.995, match.Similarity, 1e-3)

	// ортогональный вектор → сходство 0, ниже порога
	_, hit, err = s.Lookup(ctx, []float32{0, 0, 1, 0}, 0.75)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestIntegration_ThresholdIsRespected(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = s.Close()
		dropCollection(t, cfg)
	})

	require.NoError(t, s.Store(ctx, newEntry([]float32{1, 0, 0, 0}, "a")))

	// cos([1,1,0,0], [1,0,0,0]) = 1/√2 ≈ 0.7071
	query := []float32{1, 1, 0, 0}

	_, hit, err := s.Lookup(ctx, query, 0.70)
	require.NoError(t, err)
	assert.True(t, hit, "0.7071 >= 0.70 must be a hit")

	_, hit, err = s.Lookup(ctx, query, 0.75)
	require.NoError(t, err)
	assert.False(t, hit, "0.7071 < 0.75 must be a miss")
}

func TestIntegration_DataSurvivesReconnect(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	first, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	t.Cleanup(func() { dropCollection(t, cfg) })

	stored := newEntry([]float32{0, 0, 0, 1}, "persisted")
	require.NoError(t, first.Store(ctx, stored))
	require.NoError(t, first.Close())

	// Новое подключение к той же коллекции, как после перезапуска прокси.
	second, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	defer second.Close()

	n, err := second.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(1), n)

	match, hit, err := second.Lookup(ctx, []float32{0, 0, 0, 1}, 0.99)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, stored.ID, match.Entry.ID)
}

func TestIntegration_RejectsDimensionMismatch(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	require.NoError(t, s.Close())
	t.Cleanup(func() { dropCollection(t, cfg) })

	cfg.VectorSize = 8
	_, err = qdrantcache.New(ctx, cfg, noopLogger{})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "vector size 4")
}

// ---- вытеснение ----

// testClock — управляемые часы: время в payload задаётся явно, поэтому порядок записей детерминирован.
type testClock struct{ t time.Time }

func (c *testClock) now() time.Time { return c.t }

func newEvictionStore(t *testing.T, policy string, ttl time.Duration, maxEntries int, clk *testClock, rec eviction.Recorder, touchQueue ...int) (*qdrantcache.Store, qdrantcache.Config) {
	t.Helper()
	cfg := integrationConfig(t)
	cfg.MaxEntries = maxEntries
	cfg.Eviction = eviction.Config{Policy: policy, TTL: ttl, Weights: eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5}}
	cfg.Now = clk.now
	cfg.Recorder = rec
	if len(touchQueue) > 0 {
		cfg.TouchQueue = touchQueue[0]
	}

	s, err := qdrantcache.New(context.Background(), cfg, noopLogger{})
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = s.Close()
		dropCollection(t, cfg)
	})
	return s, cfg
}

func entryAt(vec []float32, answer string, created time.Time) model.CacheEntry {
	e := newEntry(vec, answer)
	e.CreatedAt = created
	e.LastAccessAt = created
	return e
}

type countingRecorder struct{ byReason map[string]int }

func (r *countingRecorder) RecordEviction(reason string, n int) {
	if r.byReason == nil {
		r.byReason = map[string]int{}
	}
	r.byReason[reason] += n
}

// touchModes — статистика обращений пишется синхронно при поиске или фоновым воркером.
// В фоновом режиме перед выбором жертвы вызывается Flush, чтобы обновления были применены.
var touchModes = []struct {
	name  string
	queue int
}{
	{"sync", 0},
	{"async", 16},
}

func flushIfAsync(t *testing.T, s *qdrantcache.Store) {
	t.Helper()
	require.NoError(t, s.Flush(context.Background()))
}

func TestIntegration_LRUEvictsLeastRecentlyUsed(t *testing.T) {
	for _, mode := range touchModes {
		t.Run(mode.name, func(t *testing.T) {
			ctx := context.Background()
			t0 := time.Now().Add(-time.Minute).Truncate(time.Millisecond)
			clk := &testClock{t: t0}
			rec := &countingRecorder{}
			s, _ := newEvictionStore(t, eviction.LRU, 0, 3, clk, rec, mode.queue)

			a := entryAt([]float32{1, 0, 0, 0}, "a", t0)
			b := entryAt([]float32{0, 1, 0, 0}, "b", t0.Add(time.Second))
			c := entryAt([]float32{0, 0, 1, 0}, "c", t0.Add(2*time.Second))
			for _, e := range []model.CacheEntry{a, b, c} {
				require.NoError(t, s.Store(ctx, e))
			}

			clk.t = t0.Add(3 * time.Second)
			_, hit, err := s.Lookup(ctx, a.Embedding, 0.99) // a становится самой свежей
			require.NoError(t, err)
			require.True(t, hit)
			flushIfAsync(t, s)

			clk.t = t0.Add(4 * time.Second)
			require.NoError(t, s.Store(ctx, entryAt([]float32{0, 0, 0, 1}, "d", clk.t)))

			n, err := s.Len(ctx)
			require.NoError(t, err)
			assert.Equal(t, int64(3), n, "collection must shrink back to MaxEntries")

			_, hitB, _ := s.Lookup(ctx, b.Embedding, 0.99)
			_, hitA, _ := s.Lookup(ctx, a.Embedding, 0.99)
			assert.False(t, hitB, "b was least recently used and must be evicted")
			assert.True(t, hitA, "a was touched and must survive")
			assert.Equal(t, 1, rec.byReason[eviction.ReasonCapacity])
		})
	}
}

func TestIntegration_HybridKeepsFrequentEntry(t *testing.T) {
	for _, mode := range touchModes {
		t.Run(mode.name, func(t *testing.T) {
			ctx := context.Background()
			t0 := time.Now().Add(-time.Minute).Truncate(time.Millisecond)
			clk := &testClock{t: t0}
			s, _ := newEvictionStore(t, eviction.Hybrid, time.Hour, 2, clk, nil, mode.queue)

			popular := entryAt([]float32{1, 0, 0, 0}, "popular", t0)
			rare := entryAt([]float32{0, 1, 0, 0}, "rare", t0.Add(time.Second))
			require.NoError(t, s.Store(ctx, popular))
			require.NoError(t, s.Store(ctx, rare))

			for i := 1; i <= 5; i++ {
				clk.t = t0.Add(time.Duration(1+i) * time.Second)
				_, hit, err := s.Lookup(ctx, popular.Embedding, 0.99)
				require.NoError(t, err)
				require.True(t, hit)
			}
			flushIfAsync(t, s)

			clk.t = t0.Add(10 * time.Second)
			require.NoError(t, s.Store(ctx, entryAt([]float32{0, 0, 1, 0}, "new", clk.t)))

			_, hitPopular, _ := s.Lookup(ctx, popular.Embedding, 0.99)
			_, hitRare, _ := s.Lookup(ctx, rare.Embedding, 0.99)
			assert.True(t, hitPopular, "frequently used entry must survive under hybrid")
			assert.False(t, hitRare, "entry without hits has the highest eviction score")
		})
	}
}

func TestIntegration_TTLExpiredEntriesAreSkippedAndPurged(t *testing.T) {
	ctx := context.Background()
	now := time.Now().Truncate(time.Millisecond)
	clk := &testClock{t: now}
	rec := &countingRecorder{}
	s, _ := newEvictionStore(t, eviction.TTL, time.Hour, 0, clk, rec)

	old := entryAt([]float32{1, 0, 0, 0}, "old", now.Add(-2*time.Hour))
	fresh := entryAt([]float32{0, 1, 0, 0}, "fresh", now.Add(-time.Minute))
	require.NoError(t, s.Store(ctx, old))
	require.NoError(t, s.Store(ctx, fresh))

	_, hitOld, err := s.Lookup(ctx, old.Embedding, 0.99)
	require.NoError(t, err)
	assert.False(t, hitOld, "expired entry must not be served even before purge")
	_, hitFresh, _ := s.Lookup(ctx, fresh.Embedding, 0.99)
	assert.True(t, hitFresh)

	removed, err := s.PurgeExpired(ctx)
	require.NoError(t, err)
	assert.Equal(t, 1, removed)

	n, err := s.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(1), n)
	assert.Equal(t, 1, rec.byReason[eviction.ReasonExpired])
}
