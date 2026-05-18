package proxy_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
	"semantic-llm-proxy/internal/service/proxy"
)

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

func messages() []dto.Message {
	return []dto.Message{{Role: "user", Content: "hi"}}
}

func TestProxyService_Complete_StreamingRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	svc := proxy.NewProxyService(llm)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Stream:   true,
		Messages: messages(),
	})

	require.ErrorIs(t, err, service.ErrStreamingNotSupported)
	assert.False(t, llm.called, "LLM provider must not be called when streaming is requested")
}

func TestProxyService_Complete_EmptyMessagesRejected(t *testing.T) {
	llm := &fakeLLMProvider{}
	svc := proxy.NewProxyService(llm)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{})

	require.ErrorIs(t, err, service.ErrEmptyMessages)
	assert.False(t, llm.called)
}

func TestProxyService_Complete_Success(t *testing.T) {
	want := &dto.ChatCompletionResponse{
		Id:    "cmpl-1",
		Model: "llama3.2",
		Choices: []dto.Choice{
			{Index: 0, Message: dto.Message{Role: "assistant", Content: "hi there"}, FinishReason: "stop"},
		},
	}
	llm := &fakeLLMProvider{resp: want}
	svc := proxy.NewProxyService(llm)

	got, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{
		Model:    "llama3.2",
		Messages: messages(),
	})

	require.NoError(t, err)
	assert.Equal(t, want, got)
	assert.True(t, llm.called)
	assert.Equal(t, "llama3.2", llm.gotReq.Model)
}

func TestProxyService_Complete_PropagatesLLMError(t *testing.T) {
	llm := &fakeLLMProvider{err: service.ErrLLMUnavailable}
	svc := proxy.NewProxyService(llm)

	_, err := svc.Complete(context.Background(), &dto.ChatCompletionRequest{Messages: messages()})

	require.ErrorIs(t, err, service.ErrLLMUnavailable)
}
