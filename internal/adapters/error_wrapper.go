package adapters

import (
	"encoding/json"
	"net/http"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/server"
	"semantic-llm-proxy/internal/domain/errors/service"
)

type errorMeta struct {
	Message string
	Status  int
}

var serviceErrorMap = map[error]errorMeta{
	// Request validation
	service.ErrInvalidRequest:        {server.ErrInvalidRequest, http.StatusBadRequest},
	service.ErrEmptyMessages:         {server.ErrEmptyMessages, http.StatusBadRequest},
	service.ErrEmptyUserMessage:      {server.ErrEmptyUserMessage, http.StatusBadRequest},
	service.ErrStreamingNotSupported: {server.ErrStreamingNotSupported, http.StatusBadRequest},
	// LLM
	service.ErrLLMUnavailable: {server.ErrLLMUnavailable, http.StatusBadGateway},
	service.ErrLLMTimeout:     {server.ErrLLMTimeout, http.StatusGatewayTimeout},
	// Embedding
	service.ErrEmbeddingUnavailable: {server.ErrEmbeddingUnavailable, http.StatusBadGateway},
	service.ErrEmbeddingTimeout:     {server.ErrEmbeddingTimeout, http.StatusGatewayTimeout},
	service.ErrEmbeddingEmpty:       {server.ErrEmbeddingEmpty, http.StatusBadGateway},
	// Default
	service.ErrInternalError: {server.ErrInternalError, http.StatusInternalServerError},
}

// WriteServiceError принимает ошибку уровня service и пишет ошибку уровня контроллера в ResponseWriter
func WriteServiceError(w http.ResponseWriter, err error) {
	meta, ok := serviceErrorMap[err]
	if !ok {
		meta = serviceErrorMap[service.ErrInternalError]
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(meta.Status)
	_ = json.NewEncoder(w).Encode(dto.ErrorResponse{
		Error: dto.ErrorDetail{
			Message: meta.Message,
		},
	})
}

func WriteError(w http.ResponseWriter, message string, status int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(dto.ErrorResponse{
		Error: dto.ErrorDetail{
			Message: message,
		},
	})
}
