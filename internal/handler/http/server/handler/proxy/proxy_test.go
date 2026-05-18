package proxy_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	proxyhandler "semantic-llm-proxy/internal/handler/http/server/handler/proxy"
)

type fakeProxyService struct {
	resp   *dto.ChatCompletionResponse
	hit    bool
	err    error
	gotReq *dto.ChatCompletionRequest
}

func (f *fakeProxyService) Complete(_ context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, bool, error) {
	f.gotReq = req
	return f.resp, f.hit, f.err
}

func TestProxyHandler_Post_InvalidJSON(t *testing.T) {
	h := proxyhandler.NewProxyHandler(&fakeProxyService{})

	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{not json"))
	w := httptest.NewRecorder()
	h.Post(w, r)

	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), "invalid JSON")
}

func TestProxyHandler_Post_CacheMiss_SetsHeader(t *testing.T) {
	want := &dto.ChatCompletionResponse{
		Id:    "cmpl-1",
		Model: "llama3.2",
		Choices: []dto.Choice{
			{Index: 0, Message: dto.Message{Role: "assistant", Content: "hello"}, FinishReason: "stop"},
		},
	}
	svc := &fakeProxyService{resp: want, hit: false}
	h := proxyhandler.NewProxyHandler(svc)

	body, err := json.Marshal(dto.ChatCompletionRequest{
		Model:    "llama3.2",
		Messages: []dto.Message{{Role: "user", Content: "say hi"}},
	})
	require.NoError(t, err)

	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	w := httptest.NewRecorder()
	h.Post(w, r)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Equal(t, "miss", w.Header().Get("X-Cache"))

	var got dto.ChatCompletionResponse
	require.NoError(t, json.NewDecoder(w.Body).Decode(&got))
	assert.Equal(t, want.Id, got.Id)
	assert.Equal(t, want.Choices[0].Message.Content, got.Choices[0].Message.Content)

	require.NotNil(t, svc.gotReq)
	assert.Equal(t, "llama3.2", svc.gotReq.Model)
}

func TestProxyHandler_Post_CacheHit_SetsHeader(t *testing.T) {
	want := &dto.ChatCompletionResponse{
		Id:      "cached-1",
		Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: "from cache"}}},
	}
	svc := &fakeProxyService{resp: want, hit: true}
	h := proxyhandler.NewProxyHandler(svc)

	body, err := json.Marshal(dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})
	require.NoError(t, err)

	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	w := httptest.NewRecorder()
	h.Post(w, r)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "hit", w.Header().Get("X-Cache"))
}

func TestProxyHandler_Post_ServiceErrorMapped(t *testing.T) {
	tests := []struct {
		name       string
		svcErr     error
		wantStatus int
	}{
		{"llm unavailable → 502", service.ErrLLMUnavailable, http.StatusBadGateway},
		{"llm timeout → 504", service.ErrLLMTimeout, http.StatusGatewayTimeout},
		{"empty messages → 400", service.ErrEmptyMessages, http.StatusBadRequest},
		{"empty user message → 400", service.ErrEmptyUserMessage, http.StatusBadRequest},
		{"streaming → 400", service.ErrStreamingNotSupported, http.StatusBadRequest},
		{"embedding unavailable → 502", service.ErrEmbeddingUnavailable, http.StatusBadGateway},
		{"internal → 500", service.ErrInternalError, http.StatusInternalServerError},
	}

	body, err := json.Marshal(dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})
	require.NoError(t, err)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := proxyhandler.NewProxyHandler(&fakeProxyService{err: tt.svcErr})
			r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			w := httptest.NewRecorder()
			h.Post(w, r)
			assert.Equal(t, tt.wantStatus, w.Code)
			assert.Empty(t, w.Header().Get("X-Cache"), "X-Cache must not be set on error")
		})
	}
}
