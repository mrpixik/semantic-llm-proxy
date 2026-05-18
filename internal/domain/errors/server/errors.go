package server

const (
	// Request validation
	ErrInvalidJSON           = "invalid JSON"
	ErrInvalidRequest        = "invalid request"
	ErrEmptyMessages         = "empty messages"
	ErrStreamingNotSupported = "streaming not supported"
	// LLM
	ErrLLMUnavailable = "llm service unavailable"
	ErrLLMTimeout     = "llm request timed out"
	// Default
	ErrRequestCanceled = "request canceled"
	ErrInternalError   = "internal error"
)
