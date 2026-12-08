package proxy

import (
	"container/list"
	"context"
	"strings"
	"sync"

	"semantic-llm-proxy/internal/service/dep"
)

// embeddingCacheMetrics — попадания и промахи кэша эмбеддингов.
type embeddingCacheMetrics interface {
	RecordEmbeddingCache(hit bool)
}

// EmbeddingCache — кэш «точный текст → эмбеддинг» перед моделью эмбеддингов.
//
// Путь попадания в семантический кэш упирается в вычисление эмбеддинга: модель считает
// около 170 текстов в секунду, и пакеты этот потолок не поднимают (docs/concurrency).
// Эмбеддинг текста для заданной модели не меняется, поэтому повторный текст можно не
// вычислять вовсе. Ключ — текст с нормализованными пробелами, как у single-flight:
// варианты, отличающиеся только пробелами, получают эмбеддинг первого из них. Записи
// вытесняются по LRU; срок жизни не нужен.
//
// EmbeddingCache реализует dep.EmbeddingProvider и ставится перед пулом эмбеддингов
// (или перед клиентом модели, если пул выключен). Безопасен для конкурентного использования.
type EmbeddingCache struct {
	next     dep.EmbeddingProvider
	metrics  embeddingCacheMetrics
	capacity int

	mu    sync.Mutex
	items map[string]*list.Element
	order *list.List // спереди — последние использованные
}

type embeddingCacheItem struct {
	key string
	vec []float32
}

// NewEmbeddingCache создаёт кэш на capacity текстов перед next. metrics может быть nil.
func NewEmbeddingCache(next dep.EmbeddingProvider, capacity int, metrics embeddingCacheMetrics) *EmbeddingCache {
	capacity = max(capacity, 1)
	return &EmbeddingCache{
		next:     next,
		metrics:  metrics,
		capacity: capacity,
		items:    make(map[string]*list.Element, capacity),
		order:    list.New(),
	}
}

// Embed возвращает эмбеддинг из кэша или вычисляет его и запоминает. Ошибки не кэшируются.
// Возвращается копия: вызывающий может менять вектор, не портя кэш.
func (c *EmbeddingCache) Embed(ctx context.Context, text string) ([]float32, error) {
	key := normalizeText(text)
	if vec, ok := c.get(key); ok {
		c.record(true)
		return vec, nil
	}
	c.record(false)

	vec, err := c.next.Embed(ctx, text)
	if err != nil {
		return nil, err
	}
	c.put(key, vec)
	return vec, nil
}

// Len — число текстов в кэше.
func (c *EmbeddingCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.order.Len()
}

func (c *EmbeddingCache) get(key string) ([]float32, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.items[key]
	if !ok {
		return nil, false
	}
	c.order.MoveToFront(el)
	return append([]float32(nil), el.Value.(*embeddingCacheItem).vec...), true
}

func (c *EmbeddingCache) put(key string, vec []float32) {
	stored := append([]float32(nil), vec...)
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		// Два одновременных промаха по одному тексту: запись уже добавил первый.
		c.order.MoveToFront(el)
		return
	}
	c.items[key] = c.order.PushFront(&embeddingCacheItem{key: key, vec: stored})
	for c.order.Len() > c.capacity {
		oldest := c.order.Back()
		c.order.Remove(oldest)
		delete(c.items, oldest.Value.(*embeddingCacheItem).key)
	}
}

func (c *EmbeddingCache) record(hit bool) {
	if c.metrics != nil {
		c.metrics.RecordEmbeddingCache(hit)
	}
}

// normalizeText убирает лишние пробелы: так же нормализует текст ключ single-flight.
func normalizeText(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
