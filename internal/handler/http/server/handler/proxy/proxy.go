package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"

	"semantic-llm-proxy/internal/adapters"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/errors/server"
	"semantic-llm-proxy/internal/domain/model"
)

const (
	// HeaderCache — hit или miss.
	HeaderCache = "X-Cache"
	// HeaderCacheEntryID — запись кэша: найденная при hit или созданная при miss.
	// По нему smoke-бенч узнаёт, с какой записью совпал запрос, и считает ложные попадания.
	HeaderCacheEntryID = "X-Cache-Entry-Id"
	// HeaderCacheSimilarity — косинусное сходство запроса с найденной записью при hit
	// или с запросом, к вычислению которого запрос присоединился по близости эмбеддингов.
	HeaderCacheSimilarity = "X-Cache-Similarity"
	// HeaderCacheShared — "true", если ответ вычислен параллельным запросом (single-flight):
	// при X-Cache: miss такой запрос не обращался к LLM сам.
	HeaderCacheShared = "X-Cache-Shared"
)

// mockgen -source="internal/handler/http/server/handler/proxy/proxy.go" -destination="internal/handler/http/server/handler/proxy/mocks/mock_proxy_service.go"
type proxyService interface {
	Complete(context.Context, *dto.ChatCompletionRequest) (*model.CompletionResult, error)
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

	res, err := ph.service.Complete(r.Context(), &req)
	if err != nil {
		adapters.WriteServiceError(w, err)
		return
	}

	if res.CacheHit {
		w.Header().Set(HeaderCache, "hit")
	} else {
		w.Header().Set(HeaderCache, "miss")
	}
	if res.Similarity > 0 {
		w.Header().Set(HeaderCacheSimilarity, strconv.FormatFloat(float64(res.Similarity), 'f', 4, 32))
	}
	if res.Shared {
		w.Header().Set(HeaderCacheShared, "true")
	}
	if res.EntryID != "" {
		w.Header().Set(HeaderCacheEntryID, res.EntryID)
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(res.Response)
}
