package proxy

import (
	"context"
	"log/slog"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/service/dep"
)

type proxyService struct {
	log      logger.LoggerAdapter
	llm      dep.LLMProvider
	embedder dep.EmbeddingProvider
}

func NewProxyService(log logger.LoggerAdapter, llm dep.LLMProvider, embedder dep.EmbeddingProvider) *proxyService {
	return &proxyService{
		log:      log.With(slog.String("component", "service/proxy")),
		llm:      llm,
		embedder: embedder,
	}
}

func (ps *proxyService) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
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

	embedding, err := ps.embedder.Embed(ctx, userMsg)
	if err != nil {
		return nil, err
	}

	ps.log.Info("embedding generated",
		slog.Int("dim", len(embedding)),
		slog.Any("preview", previewVector(embedding, 4)),
	)

	return ps.llm.Complete(ctx, req)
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
