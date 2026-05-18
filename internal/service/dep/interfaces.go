package dep

import (
	"context"

	"semantic-llm-proxy/internal/domain/dto"
)

// mockgen -source="internal/service/dep/interfaces.go" -destination="internal/service/dep/mocks/mock_dep.go"
type LLMProvider interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error)
}
