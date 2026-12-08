package memory_test

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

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

func TestStore_FIFOEviction(t *testing.T) {
	maxEntries := 3
	s := memory.NewStore(maxEntries)

	// Fill to capacity
	for i := range maxEntries {
		_ = s.Store(ctx, entry([]float32{float32(i + 1), 0}, "entry"))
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

func TestStore_LookupThresholdEdge(t *testing.T) {
	s := memory.NewStore(10)
	vec := []float32{1, 0}
	_ = s.Store(ctx, entry(vec, "x"))

	// similarity с самим собой = 1.0; threshold = 1.0 → должен быть hit (sim >= threshold)
	_, hit, err := s.Lookup(ctx, vec, 1.0)
	require.NoError(t, err)
	assert.True(t, hit, "similarity exactly equal to threshold must count as hit")
}

func TestStore_ConcurrentAccessIsRaceSafe(t *testing.T) {
	s := memory.NewStore(100)
	var wg sync.WaitGroup

	for i := range 50 {
		wg.Add(2)
		go func(i int) {
			defer wg.Done()
			_ = s.Store(ctx, entry([]float32{float32(i), 1}, "x"))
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
