package adapters_test

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/service"
)

func TestWriteServiceError_KnownErrorsMappedToStatuses(t *testing.T) {
	tests := []struct {
		name       string
		err        error
		wantStatus int
	}{
		{"invalid request", service.ErrInvalidRequest, http.StatusBadRequest},
		{"empty messages", service.ErrEmptyMessages, http.StatusBadRequest},
		{"empty user message", service.ErrEmptyUserMessage, http.StatusBadRequest},
		{"streaming not supported", service.ErrStreamingNotSupported, http.StatusBadRequest},
		{"llm unavailable", service.ErrLLMUnavailable, http.StatusBadGateway},
		{"llm timeout", service.ErrLLMTimeout, http.StatusGatewayTimeout},
		{"embedding unavailable", service.ErrEmbeddingUnavailable, http.StatusBadGateway},
		{"embedding timeout", service.ErrEmbeddingTimeout, http.StatusGatewayTimeout},
		{"embedding empty", service.ErrEmbeddingEmpty, http.StatusBadGateway},
		{"internal", service.ErrInternalError, http.StatusInternalServerError},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			adapters.WriteServiceError(w, tt.err)

			assert.Equal(t, tt.wantStatus, w.Code)
			assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

			var resp dto.ErrorResponse
			require.NoError(t, json.NewDecoder(w.Body).Decode(&resp))
			assert.NotEmpty(t, resp.Error.Message)
		})
	}
}

func TestWriteServiceError_UnknownErrorFallsBackTo500(t *testing.T) {
	w := httptest.NewRecorder()
	adapters.WriteServiceError(w, errors.New("totally unmapped error"))

	assert.Equal(t, http.StatusInternalServerError, w.Code)

	var resp dto.ErrorResponse
	require.NoError(t, json.NewDecoder(w.Body).Decode(&resp))
	assert.Equal(t, "internal error", resp.Error.Message)
}

func TestWriteError_WritesGivenStatusAndMessage(t *testing.T) {
	w := httptest.NewRecorder()
	adapters.WriteError(w, "bad input", http.StatusTeapot)

	assert.Equal(t, http.StatusTeapot, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

	var resp dto.ErrorResponse
	require.NoError(t, json.NewDecoder(w.Body).Decode(&resp))
	assert.Equal(t, "bad input", resp.Error.Message)
}
