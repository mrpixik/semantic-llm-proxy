package dep

import (
	"context"
	"time"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

// mockgen -source="internal/service/dep/interfaces.go" -destination="internal/service/dep/mocks/mock_dep.go"
type LLMProvider interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error)
}

type EmbeddingProvider interface {
	Embed(context.Context, string) ([]float32, error)
}

// CacheStore — хранилище семантического кэша (in-memory или Qdrant).
type CacheStore interface {
	// Lookup ищет самую похожую запись со сходством не ниже threshold.
	Lookup(ctx context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error)
	// Store сохраняет запись; entry.ID должен быть заполнен.
	Store(ctx context.Context, entry model.CacheEntry) error
}

type Metrics interface {
	RecordHit(time.Duration)
	RecordMiss(time.Duration)
	// RecordShared — ответ получен от параллельного запроса, который сам обратился к LLM.
	RecordShared(time.Duration)
	// RecordCoalesced — запрос присоединился к уже выполняющемуся вычислению
	// (observability.CoalescedExact или observability.CoalescedSemantic).
	RecordCoalesced(kind string)
}
