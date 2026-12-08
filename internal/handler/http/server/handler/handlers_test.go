package handler_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/handler/http/server/handler"
)

type fakePinger struct{ err error }

func (f fakePinger) Ping(context.Context) error { return f.err }

func TestPingGetHandler(t *testing.T) {
	r := httptest.NewRequest(http.MethodGet, "/ping", nil)
	w := httptest.NewRecorder()

	handler.PingGetHandler(w, r)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

	var resp dto.PingResponse
	require.NoError(t, json.NewDecoder(w.Body).Decode(&resp))
	assert.Equal(t, "pong", resp.Message)
}

func TestHealthHandler_CacheAvailable(t *testing.T) {
	r := httptest.NewRequest(http.MethodHead, "/healthcheck", nil)
	w := httptest.NewRecorder()

	handler.NewHealthHandler(fakePinger{}).Head(w, r)

	assert.Equal(t, http.StatusNoContent, w.Code)
}

func TestHealthHandler_CacheUnavailable(t *testing.T) {
	r := httptest.NewRequest(http.MethodHead, "/healthcheck", nil)
	w := httptest.NewRecorder()

	handler.NewHealthHandler(fakePinger{err: errors.New("qdrant down")}).Head(w, r)

	assert.Equal(t, http.StatusServiceUnavailable, w.Code)
}
