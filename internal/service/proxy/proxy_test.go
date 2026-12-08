package proxy_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/observability"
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
	match       model.CacheMatch
	hit         bool
	lookupErr   error
	storeErr    error
	storedEntry *model.CacheEntry
}

func (f *fakeCacheStore) Lookup(_ context.Context, _ []float32, _ float32) (model.CacheMatch, bool, error) {
	return f.match, f.hit, f.lookupErr
}

func (f *fakeCacheStore) Store(_ context.Context, entry model.CacheEntry) error {
	e := entry
	f.storedEntry = &e
	return f.storeErr
}

type fakeMetrics struct {
	hits     atomic.Int64
	misses   atomic.Int64
	shared   atomic.Int64
	exact    atomic.Int64
	semantic atomic.Int64
}

func (f *fakeMetrics) RecordHit(time.Duration)    { f.hits.Add(1) }
func (f *fakeMetrics) RecordMiss(time.Duration)   { f.misses.Add(1) }
func (f *fakeMetrics) RecordShared(time.Duration) { f.shared.Add(1) }
func (f *fakeMetrics) RecordCoalesced(kind string) {
	switch kind {
	case observability.CoalescedExact:
		f.exact.Add(1)
	case observability.CoalescedSemantic:
		f.semantic.Add(1)
	}
}

// ---- хелперы ----

type completer interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*model.CompletionResult, error)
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

func cachedMatch(content string) model.CacheMatch {
	return model.CacheMatch{
		Entry: model.CacheEntry{
			ID:        "entry-1",
			Embedding: []float32{0.1},
			Response:  dto.ChatCompletionResponse{Id: "cached", Choices: []dto.Choice{{Message: dto.Message{Content: content}}}},
			CreatedAt: time.Now(),
		},
		Similarity: 0.93,
	}
}

// ---- тесты валидации ----

func TestProxyService_Complete_StreamingRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, &fakeCacheStore{})

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Stream: true, Messages: userMessages(),
	})

	require.ErrorIs(t, err, service.ErrStreamingNotSupported)
	assert.False(t, llm.called)
	assert.False(t, emb.called)
}

func TestProxyService_Complete_EmptyMessagesRejected(t *testing.T) {
	svc := newSvc(&fakeLLMProvider{}, &fakeEmbedder{}, &fakeCacheStore{})

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{})

	require.ErrorIs(t, err, service.ErrEmptyMessages)
}

func TestProxyService_Complete_NoUserMessageRejected(t *testing.T) {
	emb := &fakeEmbedder{}
	svc := newSvc(&fakeLLMProvider{}, emb, &fakeCacheStore{})

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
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

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
	assert.False(t, llm.called)
}

func TestProxyService_Complete_EmbedsLastUserMessage(t *testing.T) {
	llm := &fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}
	emb := &fakeEmbedder{vec: []float32{0.1, 0.2}}
	svc := newSvc(llm, emb, &fakeCacheStore{})

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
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

func TestProxyService_Complete_CacheLookupError_FallsBackToLLM(t *testing.T) {
	llm := &fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "llm-resp"}}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	cache := &fakeCacheStore{lookupErr: errors.New("qdrant: connection refused")}
	m := &fakeMetrics{}
	svc := newSvcWithMetrics(llm, emb, cache, m)

	res, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err, "cache outage must not fail the request")
	assert.True(t, llm.called, "LLM must be called when cache lookup fails")
	assert.False(t, res.CacheHit)
	assert.Equal(t, "llm-resp", res.Response.Id)
	assert.Equal(t, int64(1), m.misses.Load())
}

func TestProxyService_Complete_CacheHit_ReturnsCachedResponse(t *testing.T) {
	cache := &fakeCacheStore{match: cachedMatch("Paris"), hit: true}
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, cache)

	res, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.True(t, res.CacheHit)
	assert.Equal(t, "cached", res.Response.Id)
	assert.Equal(t, "entry-1", res.EntryID)
	assert.InDelta(t, 0.93, res.Similarity, 1e-6)
	assert.False(t, llm.called, "LLM must not be called on cache hit")
	assert.Nil(t, cache.storedEntry, "nothing must be stored on cache hit")
}

// ---- тесты cache miss ----

func TestProxyService_Complete_CacheMiss_CallsLLMAndStores(t *testing.T) {
	llmResp := &dto.ChatCompletionResponse{Id: "llm-resp", Model: "llama3.2:latest"}
	llm := &fakeLLMProvider{resp: llmResp}
	emb := &fakeEmbedder{vec: []float32{0.1, 0.2}}
	cache := &fakeCacheStore{hit: false}
	svc := newSvc(llm, emb, cache)

	res, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Model: "llama3.2", Messages: userMessages()})

	require.NoError(t, err)
	assert.False(t, res.CacheHit)
	assert.Equal(t, "llm-resp", res.Response.Id)
	assert.True(t, llm.called)

	stored := cache.storedEntry
	require.NotNil(t, stored, "response must be stored in cache")
	assert.NotEmpty(t, stored.ID)
	assert.Equal(t, stored.ID, res.EntryID, "result must point at the stored entry")
	assert.Equal(t, "llm-resp", stored.Response.Id)
	assert.Equal(t, []float32{0.1, 0.2}, stored.Embedding)
	assert.Equal(t, "hi", stored.Prompt)
	assert.Equal(t, "llama3.2:latest", stored.Model, "model must come from the LLM response")
	assert.False(t, stored.CreatedAt.IsZero())
	assert.Equal(t, stored.CreatedAt, stored.LastAccessAt)
	assert.Zero(t, stored.AccessCount)
}

func TestProxyService_Complete_CacheMiss_ModelFallsBackToRequest(t *testing.T) {
	cache := &fakeCacheStore{}
	svc := newSvc(&fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}, &fakeEmbedder{vec: []float32{0.1}}, cache)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Model: "llama3.2", Messages: userMessages()})

	require.NoError(t, err)
	require.NotNil(t, cache.storedEntry)
	assert.Equal(t, "llama3.2", cache.storedEntry.Model)
}

func TestProxyService_Complete_CacheMiss_EntryIDsAreUnique(t *testing.T) {
	cache := &fakeCacheStore{}
	svc := newSvc(&fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}, &fakeEmbedder{vec: []float32{0.1}}, cache)

	first, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})
	require.NoError(t, err)
	second, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})
	require.NoError(t, err)

	assert.NotEqual(t, first.EntryID, second.EntryID)
}

func TestProxyService_Complete_LLMErrorPropagated(t *testing.T) {
	llm := &fakeLLMProvider{err: service.ErrLLMUnavailable}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newSvc(llm, emb, &fakeCacheStore{hit: false})

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
}

func TestProxyService_Complete_RecordsHitInMetrics(t *testing.T) {
	cache := &fakeCacheStore{match: cachedMatch("Paris"), hit: true}
	m := &fakeMetrics{}
	svc := newSvcWithMetrics(&fakeLLMProvider{}, &fakeEmbedder{vec: []float32{0.1}}, cache, m)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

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

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err)
	assert.Equal(t, int64(0), m.hits.Load())
	assert.Equal(t, int64(1), m.misses.Load())
}

func TestProxyService_Complete_CacheStoreErrorIsNonFatal(t *testing.T) {
	llm := &fakeLLMProvider{resp: &dto.ChatCompletionResponse{Id: "r"}}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	cache := &fakeCacheStore{hit: false, storeErr: service.ErrInternalError}
	svc := newSvc(llm, emb, cache)

	res, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.NoError(t, err, "cache store error must not fail the request")
	assert.Equal(t, "r", res.Response.Id)
	assert.Empty(t, res.EntryID, "entry ID must be empty when nothing was stored")
}
