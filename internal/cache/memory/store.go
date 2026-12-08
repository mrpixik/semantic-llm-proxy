package memory

import (
	"context"
	"errors"
	"sync"
	"time"

	"semantic-llm-proxy/internal/cache/eviction"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/vecmath"
)

// Store — in-memory кэш: линейный поиск по всем записям и подключаемая политика вытеснения.
type Store struct {
	mu         sync.RWMutex
	entries    []*model.CacheEntry
	index      map[string]int // ID → позиция в entries
	maxEntries int            // 0 — без ограничения
	policy     eviction.Policy
	now        func() time.Time
	recorder   eviction.Recorder
}

// Option настраивает Store.
type Option func(*Store)

// WithPolicy задаёт политику вытеснения (по умолчанию FIFO).
func WithPolicy(p eviction.Policy) Option { return func(s *Store) { s.policy = p } }

// WithClock подменяет часы (для тестов).
func WithClock(now func() time.Time) Option { return func(s *Store) { s.now = now } }

// WithEvictionRecorder задаёт получателя метрик вытеснения.
func WithEvictionRecorder(r eviction.Recorder) Option { return func(s *Store) { s.recorder = r } }

func NewStore(maxEntries int, opts ...Option) *Store {
	s := &Store{
		index:      make(map[string]int),
		maxEntries: maxEntries,
		now:        time.Now,
	}
	for _, opt := range opts {
		opt(s)
	}
	if s.policy == nil {
		s.policy, _ = eviction.New(eviction.Config{Policy: eviction.FIFO})
	}
	return s
}

// Lookup ищет самую похожую неистёкшую запись. При попадании обновляет её счётчики
// и сообщает политике об обращении.
func (s *Store) Lookup(_ context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error) {
	now := s.now()
	ttl := s.policy.TTL()

	s.mu.RLock()
	var bestID string
	var bestSim float32
	found := false
	for _, e := range s.entries {
		if ttl > 0 && now.Sub(e.CreatedAt) >= ttl {
			continue // истекла; удалит очистка или следующая запись в кэш
		}
		sim := vecmath.Cosine(embedding, e.Embedding)
		if sim >= threshold && (!found || sim > bestSim) {
			bestID, bestSim, found = e.ID, sim, true
		}
	}
	s.mu.RUnlock()

	if !found {
		return model.CacheMatch{}, false, nil
	}

	// Счётчики меняются под эксклюзивной блокировкой; поиск выше шёл под разделяемой.
	s.mu.Lock()
	defer s.mu.Unlock()
	i, ok := s.index[bestID]
	if !ok {
		return model.CacheMatch{}, false, nil // запись вытеснили между блокировками
	}
	e := s.entries[i]
	e.AccessCount++
	e.LastAccessAt = now
	s.policy.Touch(e.ID, now)
	return model.CacheMatch{Entry: *e, Similarity: bestSim}, true, nil
}

// Store добавляет запись (или заменяет запись с тем же ID). Сначала удаляются истёкшие
// записи, затем, если кэш полон, — жертвы политики.
func (s *Store) Store(_ context.Context, entry model.CacheEntry) error {
	if entry.ID == "" {
		return errors.New("memory: entry ID is empty")
	}
	now := s.now()
	if entry.CreatedAt.IsZero() {
		entry.CreatedAt = now
	}
	if entry.LastAccessAt.IsZero() {
		entry.LastAccessAt = entry.CreatedAt
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if _, ok := s.index[entry.ID]; ok {
		s.removeLocked(entry.ID)
	}
	s.purgeExpiredLocked(now)

	evicted := 0
	for s.maxEntries > 0 && len(s.entries) >= s.maxEntries {
		victim, ok := s.policy.Victim()
		if !ok {
			break
		}
		s.removeLocked(victim)
		evicted++
	}
	s.record(eviction.ReasonCapacity, evicted)

	e := entry
	s.entries = append(s.entries, &e)
	s.index[e.ID] = len(s.entries) - 1
	s.policy.Add(e.ID, e.CreatedAt)
	return nil
}

// PurgeExpired удаляет записи с истёкшим TTL и возвращает их число.
func (s *Store) PurgeExpired(context.Context) (int, error) {
	now := s.now()
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.purgeExpiredLocked(now), nil
}

func (s *Store) purgeExpiredLocked(now time.Time) int {
	expired := s.policy.Expired(now)
	for _, id := range expired {
		s.removeLocked(id)
	}
	s.record(eviction.ReasonExpired, len(expired))
	return len(expired)
}

// removeLocked удаляет запись за O(1): на её место переезжает последняя.
func (s *Store) removeLocked(id string) {
	i, ok := s.index[id]
	if !ok {
		return
	}
	last := len(s.entries) - 1
	if i != last {
		s.entries[i] = s.entries[last]
		s.index[s.entries[i].ID] = i
	}
	s.entries[last] = nil
	s.entries = s.entries[:last]
	delete(s.index, id)
	s.policy.Remove(id)
}

func (s *Store) record(reason string, n int) {
	if s.recorder != nil && n > 0 {
		s.recorder.RecordEviction(reason, n)
	}
}

// Len возвращает число записей в кэше (включая истёкшие, которые ещё не удалены).
func (s *Store) Len(_ context.Context) (int64, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return int64(len(s.entries)), nil
}

// Ping всегда успешен: хранилище живёт в памяти процесса.
func (s *Store) Ping(context.Context) error { return nil }

// Close ничего не освобождает; метод нужен для общего интерфейса с Qdrant.
func (s *Store) Close() error { return nil }
