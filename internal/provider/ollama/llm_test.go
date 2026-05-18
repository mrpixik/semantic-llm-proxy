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

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/provider/ollama"
)

func TestLLMClient_Complete_Success(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/chat/completions", r.URL.Path)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var got dto.ChatCompletionRequest
		require.NoError(t, json.NewDecoder(r.Body).Decode(&got))
		assert.Equal(t, "llama3.2", got.Model)
		assert.Equal(t, "hi", got.Messages[0].Content)

		_ = json.NewEncoder(w).Encode(dto.ChatCompletionResponse{
			Id:    "cmpl-1",
			Model: "llama3.2",
			Choices: []dto.Choice{
				{Index: 0, Message: dto.Message{Role: "assistant", Content: "hello"}, FinishReason: "stop"},
			},
		})
	}))
	defer srv.Close()

	c := ollama.NewLLMClient(srv.URL, "llama3.2", 5*time.Second)
	out, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.NoError(t, err)
	assert.Equal(t, "cmpl-1", out.Id)
	assert.Equal(t, "hello", out.Choices[0].Message.Content)
}

func TestLLMClient_Complete_DefaultsModelWhenEmpty(t *testing.T) {
	var seenModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req dto.ChatCompletionRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		seenModel = req.Model
		_ = json.NewEncoder(w).Encode(dto.ChatCompletionResponse{})
	}))
	defer srv.Close()

	c := ollama.NewLLMClient(srv.URL, "default-model", 5*time.Second)
	_, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.NoError(t, err)
	assert.Equal(t, "default-model", seenModel, "empty model in request must be replaced with client default")
}

func TestLLMClient_Complete_UpstreamServerErrorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := ollama.NewLLMClient(srv.URL, "llama3.2", 5*time.Second)
	_, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
}

func TestLLMClient_Complete_UpstreamClientErrorMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer srv.Close()

	c := ollama.NewLLMClient(srv.URL, "llama3.2", 5*time.Second)
	_, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.ErrorIs(t, err, service.ErrInvalidRequest)
}

func TestLLMClient_Complete_TimeoutMapped(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(2 * time.Second):
			w.WriteHeader(http.StatusOK)
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()

	c := ollama.NewLLMClient(srv.URL, "llama3.2", 50*time.Millisecond)
	_, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.ErrorIs(t, err, service.ErrLLMTimeout)
}

func TestLLMClient_Complete_UpstreamUnreachableMapped(t *testing.T) {
	// Use a port that nothing listens on by closing immediately.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	srv.Close()

	c := ollama.NewLLMClient(srv.URL, "llama3.2", 1*time.Second)
	_, err := c.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{{Role: "user", Content: "hi"}},
	})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
}
