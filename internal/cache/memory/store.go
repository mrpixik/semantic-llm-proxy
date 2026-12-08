package memory

import (
	"context"
	"sync"

	"semantic-llm-proxy/internal/domain/model"
)

// Store — in-memory кэш из семестра 1: список записей, линейный поиск, вытеснение FIFO.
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

func (s *Store) Lookup(_ context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var best model.CacheMatch
	found := false

	for _, entry := range s.entries {
		sim := cosineSimilarity(embedding, entry.Embedding)
		if sim >= threshold && (!found || sim > best.Similarity) {
			best = model.CacheMatch{Entry: entry, Similarity: sim}
			found = true
		}
	}

	return best, found, nil
}

func (s *Store) Store(_ context.Context, entry model.CacheEntry) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.entries) >= s.maxEntries {
		// FIFO eviction: удаляем самую старую запись
		s.entries = s.entries[1:]
	}

	s.entries = append(s.entries, entry)

	return nil
}

// Len возвращает число записей в кэше.
func (s *Store) Len(_ context.Context) (int64, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return int64(len(s.entries)), nil
}

// Ping всегда успешен: хранилище живёт в памяти процесса.
func (s *Store) Ping(context.Context) error { return nil }

// Close ничего не освобождает; метод нужен для общего интерфейса с Qdrant.
func (s *Store) Close() error { return nil }
