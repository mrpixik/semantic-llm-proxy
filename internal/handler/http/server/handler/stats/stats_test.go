package stats_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	statshandler "semantic-llm-proxy/internal/handler/http/server/handler/stats"
	"semantic-llm-proxy/internal/observability"
)

type fakeMetrics struct {
	snap observability.Snapshot
}

func (f *fakeMetrics) Snapshot() observability.Snapshot { return f.snap }

func TestStatsHandler_Get_ReturnsSnapshotJSON(t *testing.T) {
	m := &fakeMetrics{snap: observability.Snapshot{
		Requests: 10, Hits: 7, Misses: 3, HitRate: 0.7,
		HitLatency:  observability.LatencyStats{Count: 7, P50Ms: 12, P95Ms: 25, P99Ms: 31},
		MissLatency: observability.LatencyStats{Count: 3, P50Ms: 1500, P95Ms: 2000, P99Ms: 2400},
	}}
	h := statshandler.NewStatsHandler(m)

	r := httptest.NewRequest(http.MethodGet, "/stats", nil)
	w := httptest.NewRecorder()
	h.Get(w, r)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

	var got observability.Snapshot
	require.NoError(t, json.NewDecoder(w.Body).Decode(&got))
	assert.Equal(t, int64(10), got.Requests)
	assert.Equal(t, int64(7), got.Hits)
	assert.InDelta(t, 0.7, got.HitRate, 1e-9)
	assert.Equal(t, 12.0, got.HitLatency.P50Ms)
	assert.Equal(t, 31.0, got.HitLatency.P99Ms)
	assert.Equal(t, 2400.0, got.MissLatency.P99Ms)
}
