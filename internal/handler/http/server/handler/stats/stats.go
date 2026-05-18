package stats

import (
	"encoding/json"
	"net/http"

	"semantic-llm-proxy/internal/observability"
)

type metricsSnapshot interface {
	Snapshot() observability.Snapshot
}

type statsHandler struct {
	metrics metricsSnapshot
}

func NewStatsHandler(metrics metricsSnapshot) *statsHandler {
	return &statsHandler{metrics: metrics}
}

func (sh *statsHandler) Get(w http.ResponseWriter, _ *http.Request) {
	snap := sh.metrics.Snapshot()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(snap)
}
