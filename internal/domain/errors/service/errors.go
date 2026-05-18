package service

import "errors"

var (
	// Request validation
	ErrInvalidRequest        = errors.New("invalid request")
	ErrEmptyMessages         = errors.New("empty messages")
	ErrStreamingNotSupported = errors.New("streaming not supported")
	// LLM
	ErrLLMUnavailable = errors.New("llm unavailable")
	ErrLLMTimeout     = errors.New("llm timeout")
	// Default
	ErrInternalError = errors.New("internal error")
)
