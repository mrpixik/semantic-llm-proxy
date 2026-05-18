package service

import "errors"

var (
	// Request validation
	ErrInvalidRequest        = errors.New("invalid request")
	ErrEmptyMessages         = errors.New("empty messages")
	ErrEmptyUserMessage      = errors.New("empty user message")
	ErrStreamingNotSupported = errors.New("streaming not supported")
	// LLM
	ErrLLMUnavailable = errors.New("llm unavailable")
	ErrLLMTimeout     = errors.New("llm timeout")
	// Embedding
	ErrEmbeddingUnavailable = errors.New("embedding unavailable")
	ErrEmbeddingTimeout     = errors.New("embedding timeout")
	ErrEmbeddingEmpty       = errors.New("embedding empty")
	// Default
	ErrInternalError = errors.New("internal error")
)
