package proxy

import (
	"context"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/service/dep"
)

type proxyService struct {
	llm dep.LLMProvider
}

func NewProxyService(llm dep.LLMProvider) *proxyService {
	return &proxyService{llm: llm}
}

func (ps *proxyService) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	if req.Stream {
		return nil, service.ErrStreamingNotSupported
	}
	if len(req.Messages) == 0 {
		return nil, service.ErrEmptyMessages
	}
	return ps.llm.Complete(ctx, req)
}
