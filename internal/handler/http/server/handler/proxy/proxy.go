package proxy

import (
	"context"
	"encoding/json"
	"net/http"

	"semantic-llm-proxy/internal/adapters"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/server"
)

// mockgen -source="internal/handler/http/server/handler/proxy/proxy.go" -destination="internal/handler/http/server/handler/proxy/mocks/mock_proxy_service.go"
type proxyService interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*dto.ChatCompletionResponse, bool, error)
}

type proxyHandler struct {
	service proxyService
}

func NewProxyHandler(service proxyService) *proxyHandler {
	return &proxyHandler{service: service}
}

func (ph *proxyHandler) Post(w http.ResponseWriter, r *http.Request) {
	var req dto.ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		adapters.WriteError(w, server.ErrInvalidJSON, http.StatusBadRequest)
		return
	}

	resp, hit, err := ph.service.Complete(r.Context(), &req)
	if err != nil {
		adapters.WriteServiceError(w, err)
		return
	}

	if hit {
		w.Header().Set("X-Cache", "hit")
	} else {
		w.Header().Set("X-Cache", "miss")
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}
