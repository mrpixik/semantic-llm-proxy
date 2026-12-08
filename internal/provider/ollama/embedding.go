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
	Input any    `json:"input"` // строка или массив строк (пакетный запрос)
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
	data, err := c.post(ctx, text)
	if err != nil {
		return nil, err
	}
	if len(data) == 0 || len(data[0].Embedding) == 0 {
		return nil, service.ErrEmbeddingEmpty
	}
	return data[0].Embedding, nil
}

// EmbedBatch строит эмбеддинги нескольких текстов одним запросом (input — массив строк).
// Векторы возвращаются в порядке texts: позицию каждого вектора сервер указывает в поле index.
// Векторы из пакета совпадают с векторами одиночных запросов (проверено на nomic-embed-text).
func (c *EmbeddingClient) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	data, err := c.post(ctx, texts)
	if err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, service.ErrEmbeddingEmpty
	}
	if len(data) != len(texts) {
		return nil, service.ErrEmbeddingUnavailable
	}

	out := make([][]float32, len(texts))
	for _, d := range data {
		if d.Index < 0 || d.Index >= len(texts) || out[d.Index] != nil {
			return nil, service.ErrEmbeddingUnavailable
		}
		if len(d.Embedding) == 0 {
			return nil, service.ErrEmbeddingEmpty
		}
		out[d.Index] = d.Embedding
	}
	return out, nil
}

// post отправляет запрос к /embeddings и возвращает элементы data ответа.
func (c *EmbeddingClient) post(ctx context.Context, input any) ([]embeddingData, error) {
	body, err := json.Marshal(embeddingRequest{Model: c.model, Input: input})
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
	return out.Data, nil
}
