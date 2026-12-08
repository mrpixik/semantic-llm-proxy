package config_test

import (
	"testing"
	"time"

	"github.com/caarlos0/env/v11"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/config"
)

func validConfig() config.Config {
	return config.Config{
		Embedding: config.Embedding{Dim: 768},
		Cache:     config.Cache{Type: config.CacheTypeMemory, EvictionPolicy: "lru", MaxEntries: 1000},
		Qdrant:    config.Qdrant{Port: 6334, Collection: "semantic_cache"},
	}
}

func TestValidate_EvictionPolicy(t *testing.T) {
	c := validConfig()
	c.Cache.EvictionPolicy = "random"
	require.ErrorContains(t, c.Validate(), "CACHE_EVICTION_POLICY")

	c = validConfig()
	c.Cache.EvictionPolicy = "ttl"
	c.Cache.TTLSeconds = 0
	require.Error(t, c.Validate(), "ttl policy needs a TTL")

	c.Cache.TTLSeconds = 60
	c.Cache.CleanupIntervalSecs = 0
	require.ErrorContains(t, c.Validate(), "CACHE_CLEANUP_INTERVAL_SECS")

	c.Cache.CleanupIntervalSecs = 10
	require.NoError(t, c.Validate())

	c = validConfig()
	c.Cache.EvictionPolicy = "hybrid"
	c.Cache.TTLSeconds = 3600
	c.Cache.CleanupIntervalSecs = 60
	require.Error(t, c.Validate(), "hybrid with all-zero weights is invalid")
	c.Cache.LFUWeight = 1
	require.NoError(t, c.Validate())
}

func TestValidate_NegativeMaxEntries(t *testing.T) {
	c := validConfig()
	c.Cache.MaxEntries = -1
	require.ErrorContains(t, c.Validate(), "CACHE_MAX_ENTRIES")
}

func TestCacheEvictionConfig(t *testing.T) {
	c := config.Cache{EvictionPolicy: "hybrid", TTLSeconds: 90, TTLWeight: 0.1, LRUWeight: 0.2, LFUWeight: 0.7, CleanupIntervalSecs: 15}
	ev := c.Eviction()
	assert.Equal(t, "hybrid", ev.Policy)
	assert.Equal(t, 90*time.Second, ev.TTL)
	assert.InDelta(t, 0.7, ev.Weights.LFU, 1e-9)
	assert.Equal(t, 15*time.Second, c.CleanupInterval())

	c.EvictionPolicy = "lru"
	assert.Zero(t, c.Eviction().TTL, "lru entries never expire, even if CACHE_TTL_SECONDS is set")
}

func TestValidate_MemoryOK(t *testing.T) {
	assert.NoError(t, validConfig().Validate())
}

func TestValidate_QdrantOK(t *testing.T) {
	c := validConfig()
	c.Cache.Type = config.CacheTypeQdrant
	assert.NoError(t, c.Validate())
}

func TestValidate_UnknownCacheType(t *testing.T) {
	c := validConfig()
	c.Cache.Type = "redis"
	err := c.Validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "CACHE_TYPE")
}

func TestValidate_QdrantNeedsCollectionAndPort(t *testing.T) {
	c := validConfig()
	c.Cache.Type = config.CacheTypeQdrant
	c.Qdrant.Collection = ""
	c.Qdrant.Port = 0
	err := c.Validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "QDRANT_COLLECTION")
	assert.Contains(t, err.Error(), "QDRANT_PORT")
}

func TestValidate_EmbeddingDimMustBePositive(t *testing.T) {
	c := validConfig()
	c.Embedding.Dim = 0
	err := c.Validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "EMBEDDING_DIM")
}

func TestDefaults(t *testing.T) {
	var c config.Config
	require.NoError(t, env.ParseWithOptions(&c, env.Options{Environment: map[string]string{}}))

	assert.Equal(t, config.CacheTypeMemory, c.Cache.Type)
	assert.InDelta(t, 0.75, c.Cache.Threshold, 1e-6)
	assert.Equal(t, "127.0.0.1", c.Qdrant.Host, "localhost is slow for gRPC via Docker Desktop on Windows")
	assert.Equal(t, 6334, c.Qdrant.Port, "Go client talks gRPC, default port must be 6334")
	assert.Equal(t, "semantic_cache", c.Qdrant.Collection)
	assert.Equal(t, "hybrid", c.Cache.EvictionPolicy)
	assert.Equal(t, 3600, c.Cache.TTLSeconds)
	assert.Equal(t, 60, c.Cache.CleanupIntervalSecs)
	assert.InDelta(t, 0.25, c.Cache.TTLWeight, 1e-9)
	assert.InDelta(t, 0.25, c.Cache.LRUWeight, 1e-9)
	assert.InDelta(t, 0.5, c.Cache.LFUWeight, 1e-9)
	assert.NoError(t, c.Validate())
}
