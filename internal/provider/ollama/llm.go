package ollama

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"time"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
)

type LLMClient struct {
	baseURL string
	model   string
	client  *http.Client
}

func NewLLMClient(baseURL, model string, requestTimeout time.Duration) *LLMClient {
	return &LLMClient{
		baseURL: baseURL,
		model:   model,
		client:  &http.Client{Timeout: requestTimeout},
	}
}

func (c *LLMClient) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	if req.Model == "" {
		req.Model = c.model
	}

	body, err := json.Marshal(req)
	if err != nil {
		return nil, service.ErrInternalError
	}

	endpoint, err := url.JoinPath(c.baseURL, "chat", "completions")
	if err != nil {
		return nil, service.ErrInternalError
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, service.ErrInternalError
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return nil, service.ErrLLMTimeout
		}
		return nil, service.ErrLLMUnavailable
	}
	defer resp.Body.Close()

	if resp.StatusCode >= http.StatusInternalServerError {
		return nil, service.ErrLLMUnavailable
	}
	if resp.StatusCode >= http.StatusBadRequest {
		return nil, service.ErrInvalidRequest
	}

	var out dto.ChatCompletionResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, service.ErrLLMUnavailable
	}

	return &out, nil
}
