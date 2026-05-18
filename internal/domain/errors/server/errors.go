package server

const (
	// Request validation
	ErrInvalidJSON           = "invalid JSON"
	ErrInvalidRequest        = "invalid request"
	ErrEmptyMessages         = "empty messages"
	ErrEmptyUserMessage      = "no user message in request"
	ErrStreamingNotSupported = "streaming not supported"
	// LLM
	ErrLLMUnavailable = "llm service unavailable"
	ErrLLMTimeout     = "llm request timed out"
	// Embedding
	ErrEmbeddingUnavailable = "embedding service unavailable"
	ErrEmbeddingTimeout     = "embedding request timed out"
	ErrEmbeddingEmpty       = "embedding service returned empty vector"
	// Default
	ErrRequestCanceled = "request canceled"
	ErrInternalError   = "internal error"
)
