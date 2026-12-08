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

// CacheInfo — неизменяемые параметры кэша, которые /stats показывает рядом с метриками.
type CacheInfo struct {
	Type       string // memory или qdrant
	Policy     string // политика вытеснения
	MaxEntries int    // предел записей; 0 — без предела
}

// statsResponse — метрики прокси плюс состояние кэша.
type statsResponse struct {
	observability.Snapshot
	CacheType       string `json:"cache_type,omitempty"`
	CachePolicy     string `json:"cache_policy,omitempty"`
	CacheMaxEntries int    `json:"cache_max_entries"`
	// CacheEntries — число записей в кэше; поля нет, если хранилище не ответило.
	CacheEntries *int64 `json:"cache_entries,omitempty"`
	// CacheUtilization — заполненность кэша (entries / max_entries); только при заданном пределе.
	CacheUtilization *float64 `json:"cache_utilization,omitempty"`
}

type statsHandler struct {
	metrics metricsSnapshot
	cache   cacheSizer
	info    CacheInfo
}

// NewStatsHandler создаёт обработчик GET /stats. cache может быть nil — тогда размер кэша не выводится.
func NewStatsHandler(metrics metricsSnapshot, cache cacheSizer, info CacheInfo) *statsHandler {
	return &statsHandler{metrics: metrics, cache: cache, info: info}
}

func (sh *statsHandler) Get(w http.ResponseWriter, r *http.Request) {
	resp := statsResponse{
		Snapshot:        sh.metrics.Snapshot(),
		CacheType:       sh.info.Type,
		CachePolicy:     sh.info.Policy,
		CacheMaxEntries: sh.info.MaxEntries,
	}
	if sh.cache != nil {
		if n, err := sh.cache.Len(r.Context()); err == nil {
			resp.CacheEntries = &n
			if sh.info.MaxEntries > 0 {
				u := float64(n) / float64(sh.info.MaxEntries)
				resp.CacheUtilization = &u
			}
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}
