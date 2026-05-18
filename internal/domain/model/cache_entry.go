package model

import (
	"time"

	"semantic-llm-proxy/internal/domain/dto"
)

type CacheEntry struct {
	Embedding []float32
	Response  dto.ChatCompletionResponse
	CreatedAt time.Time
}
