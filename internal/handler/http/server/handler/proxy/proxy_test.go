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
	"semantic-llm-proxy/internal/domain/model"
	proxyhandler "semantic-llm-proxy/internal/handler/http/server/handler/proxy"
)

type fakeProxyService struct {
	res    *model.CompletionResult
	err    error
	gotReq *dto.ChatCompletionRequest
}

func (f *fakeProxyService) Complete(_ context.Context, req *dto.ChatCompletionRequest) (*model.CompletionResult, error) {
	f.gotReq = req
	return f.res, f.err
}

func post(t *testing.T, h interface {
	Post(http.ResponseWriter, *http.Request)
}, req dto.ChatCompletionRequest) *httptest.ResponseRecorder {
	t.Helper()
	body, err := json.Marshal(req)
	require.NoError(t, err)
	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	w := httptest.NewRecorder()
	h.Post(w, r)
	return w
}

func TestProxyHandler_Post_InvalidJSON(t *testing.T) {
	h := proxyhandler.NewProxyHandler(&fakeProxyService{})

	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{not json"))
	w := httptest.NewRecorder()
	h.Post(w, r)

	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), "invalid JSON")
}

func TestProxyHandler_Post_CacheMiss_SetsHeaders(t *testing.T) {
	want := &dto.ChatCompletionResponse{
		Id:    "cmpl-1",
		Model: "llama3.2",
		Choices: []dto.Choice{
			{Index: 0, Message: dto.Message{Role: "assistant", Content: "hello"}, FinishReason: "stop"},
		},
	}
	svc := &fakeProxyService{res: &model.CompletionResult{Response: want, CacheHit: false, EntryID: "entry-new"}}
	h := proxyhandler.NewProxyHandler(svc)

	w := post(t, h, dto.ChatCompletionRequest{
		Model:    "llama3.2",
		Messages: []dto.Message{{Role: "user", Content: "say hi"}},
	})

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Equal(t, "miss", w.Header().Get(proxyhandler.HeaderCache))
	assert.Equal(t, "entry-new", w.Header().Get(proxyhandler.HeaderCacheEntryID))
	assert.Empty(t, w.Header().Get(proxyhandler.HeaderCacheSimilarity), "no similarity for an own miss")
	assert.Empty(t, w.Header().Get(proxyhandler.HeaderCacheShared), "own miss is not shared")

	var got dto.ChatCompletionResponse
	require.NoError(t, json.NewDecoder(w.Body).Decode(&got))
	assert.Equal(t, want.Id, got.Id)
	assert.Equal(t, want.Choices[0].Message.Content, got.Choices[0].Message.Content)

	require.NotNil(t, svc.gotReq)
	assert.Equal(t, "llama3.2", svc.gotReq.Model)
}

func TestProxyHandler_Post_CacheHit_SetsHeaders(t *testing.T) {
	want := &dto.ChatCompletionResponse{
		Id:      "cached-1",
		Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: "from cache"}}},
	}
	svc := &fakeProxyService{res: &model.CompletionResult{
		Response: want, CacheHit: true, EntryID: "entry-old", Similarity: 0.91234,
	}}
	h := proxyhandler.NewProxyHandler(svc)

	w := post(t, h, dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "hit", w.Header().Get(proxyhandler.HeaderCache))
	assert.Equal(t, "entry-old", w.Header().Get(proxyhandler.HeaderCacheEntryID))
	assert.Equal(t, "0.9123", w.Header().Get(proxyhandler.HeaderCacheSimilarity))
}

func TestProxyHandler_Post_SharedResult_SetsSharedHeader(t *testing.T) {
	tests := []struct {
		name           string
		res            model.CompletionResult
		wantCache      string
		wantSimilarity string
	}{
		{
			name:      "exact follower of a miss",
			res:       model.CompletionResult{CacheHit: false, EntryID: "entry-new", Shared: true},
			wantCache: "miss",
		},
		{
			name:           "semantic follower of a miss",
			res:            model.CompletionResult{CacheHit: false, EntryID: "entry-new", Similarity: 0.8312, Shared: true},
			wantCache:      "miss",
			wantSimilarity: "0.8312",
		},
		{
			name:           "follower of a hit",
			res:            model.CompletionResult{CacheHit: true, EntryID: "entry-old", Similarity: 0.95, Shared: true},
			wantCache:      "hit",
			wantSimilarity: "0.9500",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res := tt.res
			res.Response = &dto.ChatCompletionResponse{Id: "r"}
			h := proxyhandler.NewProxyHandler(&fakeProxyService{res: &res})

			w := post(t, h, dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})

			require.Equal(t, http.StatusOK, w.Code)
			assert.Equal(t, tt.wantCache, w.Header().Get(proxyhandler.HeaderCache))
			assert.Equal(t, "true", w.Header().Get(proxyhandler.HeaderCacheShared))
			assert.Equal(t, tt.wantSimilarity, w.Header().Get(proxyhandler.HeaderCacheSimilarity))
			assert.Equal(t, res.EntryID, w.Header().Get(proxyhandler.HeaderCacheEntryID))
		})
	}
}

func TestProxyHandler_Post_MissWithoutStoredEntry_NoEntryHeader(t *testing.T) {
	svc := &fakeProxyService{res: &model.CompletionResult{Response: &dto.ChatCompletionResponse{Id: "r"}}}
	h := proxyhandler.NewProxyHandler(svc)

	w := post(t, h, dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "miss", w.Header().Get(proxyhandler.HeaderCache))
	_, present := w.Header()[proxyhandler.HeaderCacheEntryID]
	assert.False(t, present, "entry header must be absent when nothing was stored")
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

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := proxyhandler.NewProxyHandler(&fakeProxyService{err: tt.svcErr})
			w := post(t, h, dto.ChatCompletionRequest{Messages: []dto.Message{{Role: "user", Content: "hi"}}})
			assert.Equal(t, tt.wantStatus, w.Code)
			assert.Empty(t, w.Header().Get(proxyhandler.HeaderCache), "X-Cache must not be set on error")
			assert.Empty(t, w.Header().Get(proxyhandler.HeaderCacheEntryID))
		})
	}
}
