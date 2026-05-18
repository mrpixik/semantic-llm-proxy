package proxy_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/service/proxy"
)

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

func newService(llm *fakeLLMProvider, emb *fakeEmbedder) *proxyServiceWrap {
	svc := proxy.NewProxyService(noopLogger{}, llm, emb)
	return &proxyServiceWrap{svc: svc}
}

type proxyServiceWrap struct {
	svc interface {
		Complete(context.Context, *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error)
	}
}

func (w *proxyServiceWrap) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, error) {
	return w.svc.Complete(ctx, req)
}

func userMessages() []dto.Message {
	return []dto.Message{{Role: "user", Content: "hi"}}
}

func TestProxyService_Complete_StreamingRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newService(llm, emb)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Stream:   true,
		Messages: userMessages(),
	})

	require.ErrorIs(t, err, service.ErrStreamingNotSupported)
	assert.False(t, llm.called)
	assert.False(t, emb.called)
}

func TestProxyService_Complete_EmptyMessagesRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{}
	svc := newService(llm, emb)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{})

	require.ErrorIs(t, err, service.ErrEmptyMessages)
	assert.False(t, llm.called)
	assert.False(t, emb.called)
}

func TestProxyService_Complete_NoUserMessageRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{}
	svc := newService(llm, emb)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Messages: []dto.Message{
			{Role: "system", Content: "you are a helpful assistant"},
			{Role: "assistant", Content: "ok"},
		},
	})

	require.ErrorIs(t, err, service.ErrEmptyUserMessage)
	assert.False(t, emb.called)
	assert.False(t, llm.called)
}

func TestProxyService_Complete_EmbeddingErrorPropagated(t *testing.T) {
	llm := &fakeLLMProvider{}
	emb := &fakeEmbedder{err: service.ErrEmbeddingUnavailable}
	svc := newService(llm, emb)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrEmbeddingUnavailable)
	assert.True(t, emb.called)
	assert.False(t, llm.called, "LLM must not be called if embedding failed")
}

func TestProxyService_Complete_EmbedsLastUserMessage(t *testing.T) {
	want := &dto.ChatCompletionResponse{Id: "cmpl-1", Model: "llama3.2"}
	llm := &fakeLLMProvider{resp: want}
	emb := &fakeEmbedder{vec: []float32{0.1, 0.2, 0.3}}
	svc := newService(llm, emb)

	got, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Model: "llama3.2",
		Messages: []dto.Message{
			{Role: "system", Content: "be terse"},
			{Role: "user", Content: "first user msg"},
			{Role: "assistant", Content: "ok"},
			{Role: "user", Content: "final user msg"},
		},
	})

	require.NoError(t, err)
	assert.Equal(t, want, got)
	assert.Equal(t, "final user msg", emb.gotText)
	assert.True(t, llm.called)
}

func TestProxyService_Complete_PropagatesLLMError(t *testing.T) {
	llm := &fakeLLMProvider{err: service.ErrLLMUnavailable}
	emb := &fakeEmbedder{vec: []float32{0.1}}
	svc := newService(llm, emb)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: userMessages()})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
	assert.True(t, emb.called)
	assert.True(t, llm.called)
}
