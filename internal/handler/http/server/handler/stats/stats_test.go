package stats_test

import (
	"context"
	"encoding/json"
	"errors"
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

type fakeSizer struct {
	n   int64
	err error
}

func (f fakeSizer) Len(context.Context) (int64, error) { return f.n, f.err }

func get(t *testing.T, h interface {
	Get(http.ResponseWriter, *http.Request)
}) *httptest.ResponseRecorder {
	t.Helper()
	r := httptest.NewRequest(http.MethodGet, "/stats", nil)
	w := httptest.NewRecorder()
	h.Get(w, r)
	return w
}

func TestStatsHandler_Get_ReturnsSnapshotJSON(t *testing.T) {
	m := &fakeMetrics{snap: observability.Snapshot{
		Requests: 10, Hits: 7, Misses: 3, HitRate: 0.7,
		HitLatency:  observability.LatencyStats{Count: 7, P50Ms: 12, P95Ms: 25, P99Ms: 31},
		MissLatency: observability.LatencyStats{Count: 3, P50Ms: 1500, P95Ms: 2000, P99Ms: 2400},
	}}
	h := statshandler.NewStatsHandler(m, nil, statshandler.CacheInfo{})

	w := get(t, h)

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

func TestStatsHandler_Get_IncludesCacheSize(t *testing.T) {
	h := statshandler.NewStatsHandler(&fakeMetrics{}, fakeSizer{n: 42}, statshandler.CacheInfo{Type: "qdrant", Policy: "hybrid", MaxEntries: 100})

	w := get(t, h)

	var got map[string]any
	require.NoError(t, json.NewDecoder(w.Body).Decode(&got))
	assert.Equal(t, 42.0, got["cache_entries"])
	assert.Contains(t, got, "hit_rate", "metrics must stay at the top level of the JSON")
	assert.Equal(t, "qdrant", got["cache_type"])
	assert.Equal(t, "hybrid", got["cache_policy"])
	assert.Equal(t, 100.0, got["cache_max_entries"])
	assert.InDelta(t, 0.42, got["cache_utilization"], 1e-9)
}

func TestStatsHandler_Get_OmitsCacheSizeOnError(t *testing.T) {
	h := statshandler.NewStatsHandler(&fakeMetrics{}, fakeSizer{err: errors.New("qdrant down")}, statshandler.CacheInfo{MaxEntries: 100})

	w := get(t, h)

	require.Equal(t, http.StatusOK, w.Code, "stats must still be served when the cache is down")
	var got map[string]any
	require.NoError(t, json.NewDecoder(w.Body).Decode(&got))
	assert.NotContains(t, got, "cache_entries")
	assert.NotContains(t, got, "cache_utilization")
}
