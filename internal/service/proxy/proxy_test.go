package proxy_test

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/service/proxy"
)

// ---- тестовые двойники ----

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

type fakeLLMProvider struct {
	resp   *dto.ChatCompletionResponse
	err    error
	called bool
	gotReq *dto.ChatCompletionRequest
}

func (f *fakeLLMProvider) Complete(_ context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	f.called = true
	f.gotReq = req
	return f.resp, f.err
}

type fakeEmbedder struct {
	vec     []float32
	err     error
	called  bool
	gotText string
}

func (f *fakeEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	f.called = true
	f.gotText = text
	return f.vec, f.err
}

type fakeCacheStore struct {
	entry      model.CacheEntry
	hit        bool
	lookupErr  error
	storeErr   error
	storedVec  []float32
	storedResp *dto.ChatCompletionResponse
}

func (f *fakeCacheStore) Lookup(_ context.Context, _ []float32, _ float32) (model.CacheEntry, bool, error) {
	return f.entry, f.hit, f.lookupErr
}

func (f *fakeCacheStore) Store(_ context.Context, vec []float32, resp dto.ChatCompletionResponse) error {
	f.storedVec = vec
	r := resp
	f.storedResp = &r
	return f.storeErr
}

type fakeMetrics struct {
	hits   atomic.Int64
	misses atomic.Int64
}

func (f *fakeMetrics) RecordHit(time.Duration)  { f.hits.Add(1) }
func (f *fakeMetrics) RecordMiss(time.Duration) { f.misses.Add(1) }

// ---- хелперы ----

type completer interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, bool, error)
}

func newSvc(llm *fakeLLMProvider, emb *fakeEmbedder, cache *fakeCacheStore) completer {
	return proxy.NewProxyService(noopLogger{}, llm, emb, cache, &fakeMetrics{}, 0.85)
}

func newSvcWithMetrics(llm *fakeLLMProvider, emb *fakeEmbedder, cache *fakeCacheStore, m *fakeMetrics) completer {
	return proxy.NewProxyService(noopLogger{}, llm, emb, cache, m, 0.85)
}

func userMessages() []dto.Message {
	return []dto.Message{{Role: "user", Content: "hi"}}
}

func cachedResp(content string) model.CacheEntry {
	return model.CacheEntry{
		Embedding: []float32{0.1},
		Response:  dto.ChatCompletionResponse{Id: "cached", Choices: []dto.Choice{{Message: dto.Message{Content: content}}}},
		CreatedAt: time.Now(),
	}
}

// ---- тесты валидации ----

func TestProxyService_Complete_StreamingRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, &fakeCacheStore{})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Stream: true, Messages: userMessages(),
	})

	require.ErrorIs(t, err, service.ErrStreamingNotSupported)
	assert.False(t, llm.called)
	assert.False(t, emb.called)
}

func TestProxyService_Complete_EmptyMessagesRejected(t *testing.T) {
	svc := newSvc(&fakeLLMProvider{}, &fakeEmbedder{}, &fakeCacheStore{})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{})

	require.ErrorIs(t, err, service.ErrEmptyMessages)
}

func TestProxyService_Complete_NoUserMessageRejected(t *testing.T) {
	emb := &fakeEmbedder{}
	svc := newSvc(&fakeLLMProvider{}, emb, &fakeCacheStore{})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{
			{Role: "system", Content: "be helpful"},
			{Role: "assistant", Content: "ok"},
		},
	})

	require.ErrorIs(t, err, service.ErrEmptyUserMessage)
	assert.False(t, emb.called)
}

// ---- тесты embedding ----

func TestProxyService_Complete_EmbeddingErrorPropagated(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{err: service.ErrEmbeddingUnavailable}
	svc := newSvc(llm, emb, &fakeCacheStore{})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
	assert.False(t, llm.called)
}

func TestProxyService_Complete_EmbedsLastUserMessage(t *testing.T) {
	llm := &fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}
	emb := &fakeEmbedder{vec: []float32{0.1, 0.2}}
	svc := newSvc(llm, emb, &fakeCacheStore{})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{
			{Role: "system", Content: "be terse"},
			{Role: "user", Content: "first"},
			{Role: "assistant", Content: "ok"},
			{Role: "user", Content: "last user msg"},
		},
	})

	require.NoError(t, err)
	assert.Equal(t, "last user msg", emb.gotText)
}

// ---- тесты cache hit ----

func TestProxyService_Complete_CacheLookupError_MappedToInternal(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	cache := &fakeCacheStore{lookupErr: service.ErrInternalError}
	svc := newSvc(llm, emb, cache)

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrInternalError)
	assert.False(t, llm.called, "LLM must not be called if cache lookup errored")
}

func TestProxyService_Complete_CacheHit_ReturnsCachedResponse(t *testing.T) {
	cached := cachedResp("Paris")
	cache := &fakeCacheStore{entry: cached, hit: true}
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, cache)

	resp, hit, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.True(t, hit)
	assert.Equal(t, "cached", resp.Id)
	assert.False(t, llm.called, "LLM must not be called on cache hit")
}

// ---- тесты cache miss ----

func TestProxyService_Complete_CacheMiss_CallsLLMAndStores(t *testing.T) {
	llmResp := &dto.ChatCompletionResponse{Id: "llm-resp"}
	llm := &fakeLLMProvider{resp: llmResp}
	emb := &fakeEmbedder{vec: []float32{0.1, 0.2}}
	cache := &fakeCacheStore{hit: false}
	svc := newSvc(llm, emb, cache)

	resp, hit, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.False(t, hit)
	assert.Equal(t, "llm-resp", resp.Id)
	assert.True(t, llm.called)
	require.NotNil(t, cache.storedResp, "response must be stored in cache")
	assert.Equal(t, "llm-resp", cache.storedResp.Id)
	assert.Equal(t, []float32{0.1, 0.2}, cache.storedVec)
}

func TestProxyService_Complete_LLMErrorPropagated(t *testing.T) {
	llm := &fakeLLMProvider{err: service.ErrLLMUnavailable}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, &fakeCacheStore{hit: false})

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
}

func TestProxyService_Complete_RecordsHitInMetrics(t *testing.T) {
	cache := &fakeCacheStore{entry: cachedResp("Paris"), hit: true}
	m := &fakeMetrics{}
	svc := newSvcWithMetrics(&fakeLLMProvider{}, &fakeEmbedder{vec: []float32{0.1}}, cache, m)

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.Equal(t, int64(1), m.hits.Load())
	assert.Equal(t, int64(0), m.misses.Load())
}

func TestProxyService_Complete_RecordsMissInMetrics(t *testing.T) {
	m := &fakeMetrics{}
	svc := newSvcWithMetrics(
		&fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}},
		&fakeEmbedder{vec: []float32{0.1}},
		&fakeCacheStore{hit: false},
		m,
	)

	_, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.Equal(t, int64(0), m.hits.Load())
	assert.Equal(t, int64(1), m.misses.Load())
}

func TestProxyService_Complete_CacheStoreErrorIsNonFatal(t *testing.T) {
	llm := &fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	cache := &fakeCacheStore{hit: false, storeErr: service.ErrInternalError}
	svc := newSvc(llm, emb, cache)

	resp, _, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err, "cache store error must not fail the request")
	assert.Equal(t, "r", resp.Id)
}
