package memory_test

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/domain/dto"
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

func TestStore_LookupEmptyStore(t *testing.T) {
	s := memory.NewStore(10)
	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0}, 0.85)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestStore_LookupIdenticalVector_Hit(t *testing.T) {
	s := memory.NewStore(10)
	vec := []float32{0.6, 0.8}
	require.NoError(t, s.Store(ctx, vec, resp("paris")))

	entry, hit, err := s.Lookup(ctx, vec, 0.85)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, "paris", entry.Response.Id)
}

func TestStore_LookupBelowThreshold_Miss(t *testing.T) {
	s := memory.NewStore(10)
	require.NoError(t, s.Store(ctx, []float32{1, 0}, resp("a")))

	// Orthogonal vector → similarity = 0, below any positive threshold
	_, hit, err := s.Lookup(ctx, []float32{0, 1}, 0.85)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestStore_LookupReturnsBestMatch(t *testing.T) {
	s := memory.NewStore(10)

	// entry A: close to query
	require.NoError(t, s.Store(ctx, []float32{1, 0.1}, resp("A")))
	// entry B: almost identical to query
	require.NoError(t, s.Store(ctx, []float32{1, 0.01}, resp("B")))

	// query vector closest to B
	entry, hit, err := s.Lookup(ctx, []float32{1, 0}, 0.85)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, "B", entry.Response.Id)
}

func TestStore_FIFOEviction(t *testing.T) {
	maxEntries := 3
	s := memory.NewStore(maxEntries)

	// Fill to capacity
	for i := range maxEntries {
		_ = s.Store(ctx, []float32{float32(i + 1), 0}, resp("entry"))
	}
	assert.Equal(t, maxEntries, s.Len())

	// Store one more → oldest evicted
	_ = s.Store(ctx, []float32{99, 0}, resp("new"))
	assert.Equal(t, maxEntries, s.Len(), "len must stay at maxEntries after eviction")
}

func TestStore_FIFOEviction_OldestActuallyRemoved(t *testing.T) {
	s := memory.NewStore(2)

	// Сохраняем 3 различных вектора с порогом 0 чтобы Lookup всегда находил
	// (порог 0 = вернёт любую запись с положительной similarity).
	_ = s.Store(ctx, []float32{1, 0}, resp("oldest"))
	_ = s.Store(ctx, []float32{0, 1}, resp("middle"))
	_ = s.Store(ctx, []float32{-1, 0}, resp("newest")) // вытеснит "oldest"

	// "oldest" имел вектор [1,0]; ищем именно его — теперь должна вернуться
	// либо "middle" либо "newest", но НЕ "oldest".
	entry, hit, err := s.Lookup(ctx, []float32{1, 0}, 0)
	require.NoError(t, err)
	require.True(t, hit)
	assert.NotEqual(t, "oldest", entry.Response.Id, "oldest entry must be evicted by FIFO")
}

func TestStore_LookupThresholdEdge(t *testing.T) {
	s := memory.NewStore(10)
	vec := []float32{1, 0}
	_ = s.Store(ctx, vec, resp("x"))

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
			_ = s.Store(ctx, []float32{float32(i), 1}, resp("x"))
		}(i)
		go func(i int) {
			defer wg.Done()
			_, _, _ = s.Lookup(ctx, []float32{float32(i), 1}, 0.85)
		}(i)
	}

	wg.Wait()
	// Если запустить с `go test -race ./...`, гонок быть не должно.
	assert.LessOrEqual(t, s.Len(), 100)
}

func TestStore_StoreAndLen(t *testing.T) {
	s := memory.NewStore(100)
	assert.Equal(t, 0, s.Len())

	_ = s.Store(ctx, []float32{1, 0}, resp("x"))
	assert.Equal(t, 1, s.Len())

	_ = s.Store(ctx, []float32{0, 1}, resp("y"))
	assert.Equal(t, 2, s.Len())
}
