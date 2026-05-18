package memory

import (
	"context"
	"sync"
	"time"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

type Store struct {
	mu         sync.RWMutex
	entries    []model.CacheEntry
	maxEntries int
}

func NewStore(maxEntries int) *Store {
	return &Store{
		entries:    make([]model.CacheEntry, 0, maxEntries),
		maxEntries: maxEntries,
	}
}

func (s *Store) Lookup(_ context.Context, embedding []float32, threshold float32) (model.CacheEntry, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var best model.CacheEntry
	var bestSim float32 = -1

	for _, entry := range s.entries {
		sim := cosineSimilarity(embedding, entry.Embedding)
		if sim >= threshold && sim > bestSim {
			bestSim = sim
			best = entry
		}
	}

	if bestSim < 0 {
		return model.CacheEntry{}, false, nil
	}

	return best, true, nil
}

func (s *Store) Store(_ context.Context, embedding []float32, resp dto.ChatCompletionResponse) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.entries) >= s.maxEntries {
		// FIFO eviction: удаляем самую старую запись
		s.entries = s.entries[1:]
	}

	s.entries = append(s.entries, model.CacheEntry{
		Embedding: embedding,
		Response:  resp,
		CreatedAt: time.Now(),
	})

	return nil
}

func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.entries)
}
