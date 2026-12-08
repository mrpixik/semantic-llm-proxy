package stats

import (
	"context"
	"encoding/json"
	"net/http"

	"semantic-llm-proxy/internal/observability"
)

type metricsSnapshot interface {
	Snapshot() observability.Snapshot
}

type cacheSizer interface {
	Len(ctx context.Context) (int64, error)
}

// statsResponse — метрики прокси плюс текущий размер кэша.
type statsResponse struct {
	observability.Snapshot
	// CacheEntries — число записей в кэше; поля нет, если хранилище не ответило.
	CacheEntries *int64 `json:"cache_entries,omitempty"`
}

type statsHandler struct {
	metrics metricsSnapshot
	cache   cacheSizer
}

// NewStatsHandler создаёт обработчик GET /stats. cache может быть nil — тогда размер кэша не выводится.
func NewStatsHandler(metrics metricsSnapshot, cache cacheSizer) *statsHandler {
	return &statsHandler{metrics: metrics, cache: cache}
}

func (sh *statsHandler) Get(w http.ResponseWriter, r *http.Request) {
	resp := statsResponse{Snapshot: sh.metrics.Snapshot()}
	if sh.cache != nil {
		if n, err := sh.cache.Len(r.Context()); err == nil {
			resp.CacheEntries = &n
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}
