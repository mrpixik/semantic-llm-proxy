package ollama_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/provider/ollama"
)

type ollamaEmbeddingResponse struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
		Index     int       `json:"index"`
	} `json:"data"`
	Model string `json:"model"`
}

func TestEmbeddingClient_Embed_Success(t *testing.T) {
	var seenModel, seenInput string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/embeddings", r.URL.Path)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var req struct {
			Model string `json:"model"`
			Input string `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		seenModel = req.Model
		seenInput = req.Input

		_ = json.NewEncoder(w).Encode(ollamaEmbeddingResponse{
			Data: []struct {
				Embedding []float32 `json:"embedding"`
				Index     int       `json:"index"`
			}{
				{Embedding: []float32{0.1, 0.2, 0.3, 0.4}, Index: 0},
			},
			Model: "nomic-embed-text",
		})
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	vec, err := c.Embed(context.Background(), "what is the capital of France?")

	require.NoError(t, err)
	assert.Equal(t, []float32{0.1, 0.2, 0.3, 0.4}, vec)
	assert.Equal(t, "nomic-embed-text", seenModel)
	assert.Equal(t, "what is the capital of France?", seenInput)
}

func TestEmbeddingClient_Embed_EmptyDataMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(ollamaEmbeddingResponse{Data: nil})
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrEmbeddingEmpty)
}

func TestEmbeddingClient_Embed_EmptyVectorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(ollamaEmbeddingResponse{
			Data: []struct {
				Embedding []float32 `json:"embedding"`
				Index     int       `json:"index"`
			}{
				{Embedding: []float32{}, Index: 0},
			},
		})
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrEmbeddingEmpty)
}

func TestEmbeddingClient_Embed_UpstreamServerErrorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
}

func TestEmbeddingClient_Embed_UpstreamClientErrorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrInvalidRequest)
}

func TestEmbeddingClient_Embed_TimeoutMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(2 * time.Second):
			w.WriteHeader(http.StatusOK)
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 50*time.Millisecond)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrEmbeddingTimeout)
}

func TestEmbeddingClient_Embed_UpstreamUnreachableMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 1*time.Second)
	_, err := c.Embed(context.Background(), "x")

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
}

// batchServer отвечает на пакетный запрос векторами {i, i} для каждого текста.
// mutate, если задан, меняет элементы data перед отправкой: переставляет или портит их.
func batchServer(t *testing.T, gotInput *[]string, mutate func([]embeddingItem) []embeddingItem) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req), "batch input must be a JSON array")
		*gotInput = req.Input

		items := make([]embeddingItem, len(req.Input))
		for i := range req.Input {
			items[i] = embeddingItem{Embedding: []float32{float32(i), float32(i)}, Index: i}
		}
		if mutate != nil {
			items = mutate(items)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": items})
	}))
}

type embeddingItem struct {
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

func TestEmbeddingClient_EmbedBatch_OrdersByIndex(t *testing.T) {
	var got []string
	srv := batchServer(t, &got, func(items []embeddingItem) []embeddingItem {
		// сервер вернул элементы в обратном порядке
		for i, j := 0, len(items)-1; i < j; i, j = i+1, j-1 {
			items[i], items[j] = items[j], items[i]
		}
		return items
	})
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	vecs, err := c.EmbedBatch(context.Background(), []string{"a", "b", "c"})

	require.NoError(t, err)
	assert.Equal(t, []string{"a", "b", "c"}, got)
	assert.Equal(t, [][]float32{{0, 0}, {1, 1}, {2, 2}}, vecs)
}

func TestEmbeddingClient_EmbedBatch_EmptyInputSkipsRequest(t *testing.T) {
	called := false
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { called = true }))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	vecs, err := c.EmbedBatch(context.Background(), nil)

	require.NoError(t, err)
	assert.Nil(t, vecs)
	assert.False(t, called)
}

func TestEmbeddingClient_EmbedBatch_MalformedResponses(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func([]embeddingItem) []embeddingItem
		wantErr error
	}{
		{"no data", func([]embeddingItem) []embeddingItem { return nil }, service.ErrEmbeddingEmpty},
		{"fewer vectors than texts", func(items []embeddingItem) []embeddingItem { return items[:1] }, service.ErrEmbeddingUnavailable},
		{"duplicate index", func(items []embeddingItem) []embeddingItem {
			items[1].Index = 0
			return items
		}, service.ErrEmbeddingUnavailable},
		{"index out of range", func(items []embeddingItem) []embeddingItem {
			items[1].Index = 7
			return items
		}, service.ErrEmbeddingUnavailable},
		{"empty vector", func(items []embeddingItem) []embeddingItem {
			items[1].Embedding = nil
			return items
		}, service.ErrEmbeddingEmpty},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got []string
			srv := batchServer(t, &got, tt.mutate)
			defer srv.Close()

			c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
			_, err := c.EmbedBatch(context.Background(), []string{"a", "b"})

			require.ErrorIs(t, err, tt.wantErr)
		})
	}
}

func TestEmbeddingClient_EmbedBatch_UpstreamErrorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := ollama.NewEmbeddingClient(srv.URL, "nomic-embed-text", 5*time.Second)
	_, err := c.EmbedBatch(context.Background(), []string{"a", "b"})

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
}
