package proxy

import (
	"context"
	"log/slog"
	"time"
	"uuid"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/domain/model"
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
// Если хранилище кэша недоступно, запрос обслуживается напрямую через LLM: кэш — оптимизация,
// и его сбой не должен ронять прокси.
func (ps *proxyService) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*model.CompletionResult, error) {
	if req.Stream {
		return nil, service.ErrStreamingNotSupported
	}
	if len(req.Messages) == 0 {
		return nil, service.ErrEmptyMessages
	}

	userMsg, ok := lastUserMessage(req.Messages)
	if !ok {
		return nil, service.ErrEmptyUserMessage
	}

	start := time.Now()

	embedding, err := ps.embedder.Embed(ctx, userMsg)
	if err != nil {
		return nil, err
	}

	ps.log.Info("embedding generated",
		slog.Int("dim", len(embedding)),
		slog.Any("preview", previewVector(embedding, 4)),
	)

	match, hit, err := ps.cache.Lookup(ctx, embedding, ps.threshold)
	if err != nil {
		ps.log.Warn("cache lookup failed, falling back to LLM", slog.String("err", err.Error()))
		hit = false
	}
	if hit {
		ps.metrics.RecordHit(time.Since(start))
		ps.log.Info("cache hit",
			slog.String("entry_id", match.Entry.ID),
			slog.Float64("similarity", float64(match.Similarity)),
		)
		resp := match.Entry.Response
		return &model.CompletionResult{
			Response:   &resp,
			CacheHit:   true,
			EntryID:    match.Entry.ID,
			Similarity: match.Similarity,
		}, nil
	}

	resp, err := ps.llm.Complete(ctx, req)
	if err != nil {
		return nil, err
	}

	now := time.Now()
	entry := model.CacheEntry{
		ID:           uuid.New().String(),
		Embedding:    embedding,
		Prompt:       userMsg,
		Model:        responseModel(resp, req),
		Response:     *resp,
		CreatedAt:    now,
		LastAccessAt: now,
	}
	entryID := entry.ID
	if storeErr := ps.cache.Store(ctx, entry); storeErr != nil {
		ps.log.Warn("cache store failed", slog.String("err", storeErr.Error()))
		entryID = ""
	}

	ps.metrics.RecordMiss(time.Since(start))
	ps.log.Info("cache miss, response stored", slog.String("entry_id", entryID))

	return &model.CompletionResult{Response: resp, CacheHit: false, EntryID: entryID}, nil
}

func lastUserMessage(messages []dto.Message) (string, bool) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && messages[i].Content != "" {
			return messages[i].Content, true
		}
	}
	return "", false
}

// responseModel — модель, которая на самом деле ответила; если провайдер её не вернул, берём модель из запроса.
func responseModel(resp *dto.ChatCompletionResponse, req *dto.ChatCompletionRequest) string {
	if resp.Model != "" {
		return resp.Model
	}
	return req.Model
}

func previewVector(v []float32, n int) []float32 {
	if len(v) < n {
		return v
	}
	return v[:n]
}
