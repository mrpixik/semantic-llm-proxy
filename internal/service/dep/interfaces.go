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

type CacheStore interface {
	Lookup(ctx context.Context, embedding []float32, threshold float32) (model.CacheEntry, bool, error)
	Store(ctx context.Context, embedding []float32, resp dto.ChatCompletionResponse) error
}

type Metrics interface {
	RecordHit(time.Duration)
	RecordMiss(time.Duration)
}
