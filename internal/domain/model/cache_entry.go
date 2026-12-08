package model

import (
	"time"

	"semantic-llm-proxy/internal/domain/dto"
)

// CacheEntry — запись семантического кэша.
type CacheEntry struct {
	ID        string    // UUID записи, он же ID точки в Qdrant
	Embedding []float32 // эмбеддинг промпта; хранилища не обязаны возвращать его из Lookup
	Prompt    string    // исходный текст промпта, нужен для разбора ложных попаданий
	Model     string    // модель, которая сгенерировала ответ
	Response  dto.ChatCompletionResponse

	CreatedAt    time.Time
	LastAccessAt time.Time // время последнего обращения, задел под LRU и TTL
	AccessCount  int64     // число попаданий, задел под гибридное вытеснение
}

// CacheMatch — результат поиска в кэше: найденная запись и её косинусное сходство с запросом.
type CacheMatch struct {
	Entry      CacheEntry
	Similarity float32
}

// CompletionResult — ответ прокси вместе со сведениями о работе кэша.
type CompletionResult struct {
	Response *dto.ChatCompletionResponse
	CacheHit bool
	// EntryID — запись кэша: найденная при hit или созданная при miss.
	// Пустая строка, если при miss ответ сохранить не удалось.
	EntryID string
	// Similarity — сходство запроса с найденной записью при hit или с запросом ведущего,
	// к вычислению которого запрос присоединился по близости эмбеддингов.
	Similarity float32
	// Shared — ответ получен из вычисления, которое выполнял параллельный запрос (single-flight).
	Shared bool
}
