package memory_test

import (
	"context"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/eviction"
	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

var ctx = context.Background()

func resp(content string) dto.ChatCompletionResponse {
	return dto.ChatCompletionResponse{
		Id: content,
		Choices: []dto.Choice{
			{Message: dto.Message{Role: "assistant", Content: content}},
		},
	}
}

func entry(vec []float32, content string) model.CacheEntry {
	return model.CacheEntry{
		ID:        "id-" + content,
		Embedding: vec,
		Prompt:    "prompt " + content,
		Response:  resp(content),
	}
}

func length(t *testing.T, s *memory.Store) int64 {
	t.Helper()
	n, err := s.Len(ctx)
	require.NoError(t, err)
	return n
}

// clock — управляемые часы для тестов TTL.
type clock struct{ t time.Time }

func (c *clock) now() time.Time          { return c.t }
func (c *clock) advance(d time.Duration) { c.t = c.t.Add(d) }

func newClock() *clock { return &clock{t: time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)} }

func policy(t *testing.T, cfg eviction.Config) eviction.Policy {
	t.Helper()
	p, err := eviction.New(cfg)
	require.NoError(t, err)
	return p
}

type recorder struct{ byReason map[string]int }

func (r *recorder) RecordEviction(reason string, n int) {
	if r.byReason == nil {
		r.byReason = map[string]int{}
	}
	r.byReason[reason] += n
}

func TestStore_LookupEmptyStore(t *testing.T) {
	s := memory.NewStore(10)
	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0}, 0.85)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestStore_LookupIdenticalVector_Hit(t *testing.T) {
	s := memory.NewStore(10)
	vec := []float32{0.6, 0.8}
	require.NoError(t, s.Store(ctx, entry(vec, "paris")))

	match, hit, err := s.Lookup(ctx, vec, 0.85)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, "paris", match.Entry.Response.Id)
}

func TestStore_LookupReturnsSimilarityAndMetadata(t *testing.T) {
	s := memory.NewStore(10)
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0}, "a")))

	// cos([1,0], [1,1]) = 1/√2 ≈ 0.7071
	match, hit, err := s.Lookup(ctx, []float32{1, 1}, 0.7)
	require.NoError(t, err)
	require.True(t, hit)
	assert.InDelta(t, 0.7071, match.Similarity, 1e-4)
	assert.Equal(t, "id-a", match.Entry.ID)
	assert.Equal(t, "prompt a", match.Entry.Prompt)
}

func TestStore_LookupUpdatesAccessStats(t *testing.T) {
	clk := newClock()
	s := memory.NewStore(10, memory.WithClock(clk.now))
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0}, "a")))

	clk.advance(5 * time.Second)
	first, _, _ := s.Lookup(ctx, []float32{1, 0}, 0.9)
	clk.advance(5 * time.Second)
	second, hit, err := s.Lookup(ctx, []float32{1, 0}, 0.9)

	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, int64(1), first.Entry.AccessCount)
	assert.Equal(t, int64(2), second.Entry.AccessCount)
	assert.Equal(t, clk.now(), second.Entry.LastAccessAt)
	assert.Equal(t, clk.now().Add(-10*time.Second), second.Entry.CreatedAt, "store fills CreatedAt when empty")
}

func TestStore_LookupBelowThreshold_Miss(t *testing.T) {
	s := memory.NewStore(10)
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0}, "a")))

	// Orthogonal vector → similarity = 0, below any positive threshold
	_, hit, err := s.Lookup(ctx, []float32{0, 1}, 0.85)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestStore_LookupReturnsBestMatch(t *testing.T) {
	s := memory.NewStore(10)

	// entry A: close to query
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0.1}, "A")))
	// entry B: almost identical to query
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0.01}, "B")))

	// query vector closest to B
	match, hit, err := s.Lookup(ctx, []float32{1, 0}, 0.85)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, "B", match.Entry.Response.Id)
}

func TestStore_StoreSameIDReplacesEntry(t *testing.T) {
	s := memory.NewStore(10)
	require.NoError(t, s.Store(ctx, entry([]float32{1, 0}, "a")))
	updated := entry([]float32{0, 1}, "a")
	updated.Response = resp("new answer")
	require.NoError(t, s.Store(ctx, updated))

	assert.Equal(t, int64(1), length(t, s))
	match, hit, _ := s.Lookup(ctx, []float32{0, 1}, 0.9)
	require.True(t, hit)
	assert.Equal(t, "new answer", match.Entry.Response.Id)
}

func TestStore_RejectsEmptyID(t *testing.T) {
	s := memory.NewStore(10)
	e := entry([]float32{1, 0}, "a")
	e.ID = ""
	require.Error(t, s.Store(ctx, e))
}

func TestStore_FIFOEviction(t *testing.T) {
	maxEntries := 3
	s := memory.NewStore(maxEntries)

	// Fill to capacity
	for i := range maxEntries {
		_ = s.Store(ctx, entry([]float32{float32(i + 1), 0}, "entry-"+strconv.Itoa(i)))
	}
	assert.Equal(t, int64(maxEntries), length(t, s))

	// Store one more → oldest evicted
	_ = s.Store(ctx, entry([]float32{99, 0}, "new"))
	assert.Equal(t, int64(maxEntries), length(t, s), "len must stay at maxEntries after eviction")
}

func TestStore_FIFOEviction_OldestActuallyRemoved(t *testing.T) {
	s := memory.NewStore(2)

	// Сохраняем 3 различных вектора с порогом 0 чтобы Lookup всегда находил
	// (порог 0 = вернёт любую запись с неотрицательной similarity).
	_ = s.Store(ctx, entry([]float32{1, 0}, "oldest"))
	_ = s.Store(ctx, entry([]float32{0, 1}, "middle"))
	_ = s.Store(ctx, entry([]float32{-1, 0}, "newest")) // вытеснит "oldest"

	// "oldest" имел вектор [1,0]; ищем именно его — теперь должна вернуться
	// либо "middle" либо "newest", но НЕ "oldest".
	match, hit, err := s.Lookup(ctx, []float32{1, 0}, 0)
	require.NoError(t, err)
	require.True(t, hit)
	assert.NotEqual(t, "oldest", match.Entry.Response.Id, "oldest entry must be evicted by FIFO")
}

func TestStore_LRUKeepsRecentlyUsedEntry(t *testing.T) {
	rec := &recorder{}
	s := memory.NewStore(2,
		memory.WithPolicy(policy(t, eviction.Config{Policy: eviction.LRU})),
		memory.WithEvictionRecorder(rec))

	require.NoError(t, s.Store(ctx, entry([]float32{1, 0, 0}, "a")))
	require.NoError(t, s.Store(ctx, entry([]float32{0, 1, 0}, "b")))
	_, hit, _ := s.Lookup(ctx, []float32{1, 0, 0}, 0.9) // a — недавно использованная
	require.True(t, hit)

	require.NoError(t, s.Store(ctx, entry([]float32{0, 0, 1}, "c"))) // вытеснит b, а не a

	_, hitA, _ := s.Lookup(ctx, []float32{1, 0, 0}, 0.9)
	_, hitB, _ := s.Lookup(ctx, []float32{0, 1, 0}, 0.9)
	assert.True(t, hitA, "recently used entry must survive under LRU")
	assert.False(t, hitB, "least recently used entry must be evicted")
	assert.Equal(t, 1, rec.byReason[eviction.ReasonCapacity])
}

func TestStore_TTLExpiredEntryIsNotReturnedAndIsPurged(t *testing.T) {
	clk := newClock()
	rec := &recorder{}
	s := memory.NewStore(10,
		memory.WithPolicy(policy(t, eviction.Config{Policy: eviction.TTL, TTL: 10 * time.Second})),
		memory.WithClock(clk.now),
		memory.WithEvictionRecorder(rec))

	require.NoError(t, s.Store(ctx, entry([]float32{1, 0}, "a")))
	clk.advance(9 * time.Second)
	_, hit, _ := s.Lookup(ctx, []float32{1, 0}, 0.9)
	assert.True(t, hit, "entry is alive before TTL")

	clk.advance(time.Second)
	_, hit, _ = s.Lookup(ctx, []float32{1, 0}, 0.9)
	assert.False(t, hit, "expired entry must not be served")
	assert.Equal(t, int64(1), length(t, s), "expired entry stays until purge")

	n, err := s.PurgeExpired(ctx)
	require.NoError(t, err)
	assert.Equal(t, 1, n)
	assert.Equal(t, int64(0), length(t, s))
	assert.Equal(t, 1, rec.byReason[eviction.ReasonExpired])
}

func TestStore_StorePurgesExpiredBeforeEvicting(t *testing.T) {
	clk := newClock()
	rec := &recorder{}
	s := memory.NewStore(2,
		memory.WithPolicy(policy(t, eviction.Config{Policy: eviction.TTL, TTL: 10 * time.Second})),
		memory.WithClock(clk.now),
		memory.WithEvictionRecorder(rec))

	require.NoError(t, s.Store(ctx, entry([]float32{1, 0, 0}, "old")))
	clk.advance(8 * time.Second)
	require.NoError(t, s.Store(ctx, entry([]float32{0, 1, 0}, "young")))
	clk.advance(3 * time.Second) // old истекла, young — нет

	require.NoError(t, s.Store(ctx, entry([]float32{0, 0, 1}, "new")))

	assert.Equal(t, int64(2), length(t, s))
	_, hitYoung, _ := s.Lookup(ctx, []float32{0, 1, 0}, 0.9)
	assert.True(t, hitYoung, "expired entry must be removed first, so the live one survives")
	assert.Equal(t, 1, rec.byReason[eviction.ReasonExpired])
	assert.Zero(t, rec.byReason[eviction.ReasonCapacity])
}

func TestStore_UnlimitedWhenMaxEntriesIsZero(t *testing.T) {
	s := memory.NewStore(0)
	for i := range 50 {
		require.NoError(t, s.Store(ctx, entry([]float32{float32(i), 1}, strconv.Itoa(i))))
	}
	assert.Equal(t, int64(50), length(t, s))
}

func TestStore_LookupLeavesThresholdEdge(t *testing.T) {
	s := memory.NewStore(10)
	vec := []float32{1, 0}
	_ = s.Store(ctx, entry(vec, "x"))

	// similarity с самим собой = 1.0; threshold = 1.0 → должен быть hit (sim >= threshold)
	_, hit, err := s.Lookup(ctx, vec, 1.0)
	require.NoError(t, err)
	assert.True(t, hit, "similarity exactly equal to threshold must count as hit")
}

func TestStore_ConcurrentAccessIsRaceSafe(t *testing.T) {
	s := memory.NewStore(100, memory.WithPolicy(policy(t, eviction.Config{
		Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5},
	})))
	var wg sync.WaitGroup

	for i := range 200 {
		wg.Add(2)
		go func(i int) {
			defer wg.Done()
			_ = s.Store(ctx, entry([]float32{float32(i), 1}, strconv.Itoa(i)))
		}(i)
		go func(i int) {
			defer wg.Done()
			_, _, _ = s.Lookup(ctx, []float32{float32(i), 1}, 0.85)
		}(i)
	}

	wg.Wait()
	// Если запустить с `go test -race ./...`, гонок быть не должно.
	assert.LessOrEqual(t, length(t, s), int64(100))
}

func TestStore_StoreAndLen(t *testing.T) {
	s := memory.NewStore(100)
	assert.Equal(t, int64(0), length(t, s))

	_ = s.Store(ctx, entry([]float32{1, 0}, "x"))
	assert.Equal(t, int64(1), length(t, s))

	_ = s.Store(ctx, entry([]float32{0, 1}, "y"))
	assert.Equal(t, int64(2), length(t, s))
}

func TestStore_PingAndCloseAreNoops(t *testing.T) {
	s := memory.NewStore(1)
	assert.NoError(t, s.Ping(ctx))
	assert.NoError(t, s.Close())
}
