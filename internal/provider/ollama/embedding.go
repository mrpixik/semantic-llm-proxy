package ollama

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"time"

	"semantic-llm-proxy/internal/domain/errors/service"
)

type embeddingRequest struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type embeddingResponse struct {
	Data []embeddingData `json:"data"`
}

type embeddingData struct {
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

type EmbeddingClient struct {
	baseURL string
	model   string
	client  *http.Client
}

func NewEmbeddingClient(baseURL, model string, requestTimeout time.Duration) *EmbeddingClient {
	return &EmbeddingClient{
		baseURL: baseURL,
		model:   model,
		client:  &http.Client{Timeout: requestTimeout},
	}
}

func (c *EmbeddingClient) Embed(ctx context.Context, text string) ([]float32, error) {
	body, err := json.Marshal(embeddingRequest{Model: c.model, Input: text})
	if err != nil {
		return nil, service.ErrInternalError
	}

	endpoint, err := url.JoinPath(c.baseURL, "embeddings")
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
			return nil, service.ErrEmbeddingTimeout
		}
		return nil, service.ErrEmbeddingUnavailable
	}
	defer resp.Body.Close()

	if resp.StatusCode >= http.StatusInternalServerError {
		return nil, service.ErrEmbeddingUnavailable
	}
	if resp.StatusCode >= http.StatusBadRequest {
		return nil, service.ErrInvalidRequest
	}

	var out embeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, service.ErrEmbeddingUnavailable
	}

	if len(out.Data) == 0 || len(out.Data[0].Embedding) == 0 {
		return nil, service.ErrEmbeddingEmpty
	}

	return out.Data[0].Embedding, nil
}
