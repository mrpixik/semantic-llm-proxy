package config_test

import (
	"testing"

	"github.com/caarlos0/env/v11"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/config"
)

func validConfig() config.Config {
	return config.Config{
		Embedding: config.Embedding{Dim: 768},
		Cache:     config.Cache{Type: config.CacheTypeMemory},
		Qdrant:    config.Qdrant{Port: 6334, Collection: "semantic_cache"},
	}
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
	assert.NoError(t, c.Validate())
}
