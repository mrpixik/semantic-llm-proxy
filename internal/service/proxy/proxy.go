package proxy

import (
	"context"
	"log/slog"
	"time"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/service/dep"
)

type proxyService struct {
	log       logger.LoggerAdapter
	llm       dep.LLMProvider
	embedder  dep.EmbeddingProvider
	cache     dep.CacheStore
	metrics   dep.Metrics
	threshold float32
}

func NewProxyService(
	log logger.LoggerAdapter,
	llm dep.LLMProvider,
	embedder dep.EmbeddingProvider,
	cache dep.CacheStore,
	metrics dep.Metrics,
	threshold float32,
) *proxyService {
	return &proxyService{
		log:       log.With(slog.String("component", "service/proxy")),
		llm:       llm,
		embedder:  embedder,
		cache:     cache,
		metrics:   metrics,
		threshold: threshold,
	}
}

// Complete обрабатывает запрос: embed → cache lookup → (hit) вернуть кэш / (miss) forward + store.
// Возвращает (response, cacheHit, error).
func (ps *proxyService) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, bool, error) {
	if req.Stream {
		return nil, false, service.ErrStreamingNotSupported
	}
	if len(req.Messages) == 0 {
		return nil, false, service.ErrEmptyMessages
	}

	userMsg, ok := lastUserMessage(req.Messages)
	if !ok {
		return nil, false, service.ErrEmptyUserMessage
	}

	start := time.Now()

	embedding, err := ps.embedder.Embed(ctx, userMsg)
	if err != nil {
		return nil, false, err
	}

	ps.log.Info("embedding generated",
		slog.Int("dim", len(embedding)),
		slog.Any("preview", previewVector(embedding, 4)),
	)

	entry, hit, err := ps.cache.Lookup(ctx, embedding, ps.threshold)
	if err != nil {
		return nil, false, service.ErrInternalError
	}
	if hit {
		ps.metrics.RecordHit(time.Since(start))
		ps.log.Info("cache hit")
		return &entry.Response, true, nil
	}

	resp, err := ps.llm.Complete(ctx, req)
	if err != nil {
		return nil, false, err
	}

	if storeErr := ps.cache.Store(ctx, embedding, *resp); storeErr != nil {
		ps.log.Warn("cache store failed", slog.String("err", storeErr.Error()))
	}

	ps.metrics.RecordMiss(time.Since(start))
	ps.log.Info("cache miss, response stored")

	return resp, false, nil
}

func lastUserMessage(messages []dto.Message) (string, bool) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && messages[i].Content != "" {
			return messages[i].Content, true
		}
	}
	return "", false
}

func previewVector(v []float32, n int) []float32 {
	if len(v) < n {
		return v
	}
	return v[:n]
}
