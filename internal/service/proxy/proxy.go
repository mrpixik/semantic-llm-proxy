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
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/dep"
)

type proxyService struct {
	log       logger.LoggerAdapter
	llm       dep.LLMProvider
	embedder  dep.EmbeddingProvider
	cache     dep.CacheStore
	metrics   dep.Metrics
	threshold float32
	semantic  *semanticGroup // nil — промахи по близости эмбеддингов не объединяются
}

// Option настраивает сервис.
type Option func(*proxyService)

// WithSemanticFlight включает второй уровень защиты от лавины промахов: запрос с промахом
// ждёт ответа выполняющегося обращения к LLM, если эмбеддинги запросов близки не меньше
// порога кэша. timeout ограничивает одно общее вычисление.
func WithSemanticFlight(timeout time.Duration) Option {
	return func(ps *proxyService) { ps.semantic = newSemanticGroup(timeout) }
}

func NewProxyService(
	log logger.LoggerAdapter,
	llm dep.LLMProvider,
	embedder dep.EmbeddingProvider,
	cache dep.CacheStore,
	metrics dep.Metrics,
	threshold float32,
	opts ...Option,
) *proxyService {
	ps := &proxyService{
		log:       log.With(slog.String("component", "service/proxy")),
		llm:       llm,
		embedder:  embedder,
		cache:     cache,
		metrics:   metrics,
		threshold: threshold,
	}
	for _, opt := range opts {
		opt(ps)
	}
	return ps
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

	ps.log.Debug("embedding generated",
		slog.Int("dim", len(embedding)),
		slog.Any("preview", previewVector(embedding, 4)),
	)

	if res, hit := ps.lookup(ctx, embedding, start); hit {
		return res, nil
	}

	if ps.semantic == nil {
		return ps.generate(ctx, req, userMsg, embedding, start)
	}

	res, sim, shared, err := ps.semantic.do(ctx, embedding, ps.threshold, func(fctx context.Context) (*model.CompletionResult, error) {
		// Повторный поиск закрывает гонку: ведущий близкого запроса мог сохранить ответ
		// и покинуть реестр уже после нашего первого поиска.
		if res, hit := ps.lookup(fctx, embedding, start); hit {
			return res, nil
		}
		return ps.generate(fctx, req, userMsg, embedding, start)
	})
	if err != nil {
		return nil, err
	}
	if !shared {
		return res, nil
	}
	ps.metrics.RecordCoalesced(observability.CoalescedSemantic)
	ps.log.Info("joined in-flight request with a similar embedding",
		slog.String("entry_id", res.EntryID),
		slog.Float64("similarity", float64(sim)),
	)
	return shareResult(res, sim, time.Since(start), ps.metrics), nil
}

// lookup ищет ответ в кэше. При попадании записывает метрику и возвращает результат;
// ошибка хранилища считается промахом.
func (ps *proxyService) lookup(ctx context.Context, embedding []float32, start time.Time) (*model.CompletionResult, bool) {
	match, hit, err := ps.cache.Lookup(ctx, embedding, ps.threshold)
	if err != nil {
		ps.log.Warn("cache lookup failed, falling back to LLM", slog.String("err", err.Error()))
		return nil, false
	}
	if !hit {
		return nil, false
	}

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
	}, true
}

// generate обращается к LLM и сохраняет ответ в кэш. Ошибка записи в кэш не мешает
// вернуть ответ клиенту.
func (ps *proxyService) generate(
	ctx context.Context,
	req *dto.ChatCompletionRequest,
	userMsg string,
	embedding []float32,
	start time.Time,
) (*model.CompletionResult, error) {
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

// Wait ждёт завершения вычислений, которые выполняются для объединённых по близости запросов,
// в том числе тех, чьи клиенты уже отключились. Без WithSemanticFlight сразу возвращает nil.
func (ps *proxyService) Wait(ctx context.Context) error {
	if ps.semantic == nil {
		return nil
	}
	return ps.semantic.wait(ctx)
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
