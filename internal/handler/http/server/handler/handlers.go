package handler

import (
	"context"
	"encoding/json"
	"net/http"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/server"
)

// PingGetHandler — проверка, что жив сам процесс (liveness). Зависимости не проверяет.
func PingGetHandler(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()

	select {
	case <-ctx.Done():
		http.Error(w, server.ErrRequestCanceled, http.StatusRequestTimeout)
	default:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)

		response := dto.PingResponse{Message: "pong"}

		if err := json.NewEncoder(w).Encode(response); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	}
}

// pinger — зависимость, доступность которой проверяет healthcheck (сейчас это хранилище кэша).
type pinger interface {
	Ping(ctx context.Context) error
}

type healthHandler struct {
	cache pinger
}

// NewHealthHandler создаёт обработчик HEAD /healthcheck (readiness): 204, если хранилище кэша
// доступно, иначе 503. Без кэша прокси продолжит отвечать через LLM, но медленнее и дороже.
func NewHealthHandler(cache pinger) *healthHandler {
	return &healthHandler{cache: cache}
}

func (h *healthHandler) Head(w http.ResponseWriter, r *http.Request) {
	if err := h.cache.Ping(r.Context()); err != nil {
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
