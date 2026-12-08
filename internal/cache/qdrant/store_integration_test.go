//go:build integration

// Интеграционные тесты на живом Qdrant. Запуск:
//
//	docker compose up -d qdrant
//	go test -tags=integration ./internal/cache/qdrant/
//
// Адрес берётся из QDRANT_HOST и QDRANT_PORT (по умолчанию 127.0.0.1:6334).
// Каждый тест работает в своей временной коллекции и удаляет её в конце.
package qdrant_test

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"
	"uuid"

	qc "github.com/qdrant/go-client/qdrant"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/adapters/logger"
	qdrantcache "semantic-llm-proxy/internal/cache/qdrant"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

func integrationConfig(t *testing.T) qdrantcache.Config {
	t.Helper()
	host := os.Getenv("QDRANT_HOST")
	if host == "" {
		host = "127.0.0.1" // не localhost: см. комментарий к config.Qdrant.Host
	}
	port := 6334
	if p := os.Getenv("QDRANT_PORT"); p != "" {
		var err error
		port, err = strconv.Atoi(p)
		require.NoError(t, err)
	}
	return qdrantcache.Config{
		Host:       host,
		Port:       port,
		Collection: "it_" + uuid.New().String()[:8],
		VectorSize: 4,
		Timeout:    5 * time.Second,
	}
}

// dropCollection удаляет временную коллекцию напрямую через клиент.
func dropCollection(t *testing.T, cfg qdrantcache.Config) {
	t.Helper()
	c, err := qc.NewClient(&qc.Config{Host: cfg.Host, Port: cfg.Port, SkipCompatibilityCheck: true})
	require.NoError(t, err)
	defer c.Close()
	require.NoError(t, c.DeleteCollection(context.Background(), cfg.Collection))
}

func newEntry(vec []float32, answer string) model.CacheEntry {
	now := time.Now()
	return model.CacheEntry{
		ID:        uuid.New().String(),
		Embedding: vec,
		Prompt:    "question about " + answer,
		Model:     "llama3.2",
		Response: dto.ChatCompletionResponse{
			Id:      "cmpl-" + answer,
			Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: answer}}},
		},
		CreatedAt:    now,
		LastAccessAt: now,
	}
}

func TestIntegration_StoreLookupCount(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err, "is Qdrant running? docker compose up -d qdrant")
	t.Cleanup(func() {
		_ = s.Close()
		dropCollection(t, cfg)
	})

	require.NoError(t, s.Ping(ctx))

	// пустая коллекция → промах
	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)
	require.NoError(t, err)
	assert.False(t, hit)

	paris := newEntry([]float32{1, 0, 0, 0}, "Paris")
	tokyo := newEntry([]float32{0, 1, 0, 0}, "Tokyo")
	require.NoError(t, s.Store(ctx, paris))
	require.NoError(t, s.Store(ctx, tokyo))

	n, err := s.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(2), n)

	// близкий к Paris вектор: cos([1,0.1,0,0], [1,0,0,0]) ≈ 0.995
	match, hit, err := s.Lookup(ctx, []float32{1, 0.1, 0, 0}, 0.75)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, paris.ID, match.Entry.ID)
	assert.Equal(t, "Paris", match.Entry.Response.Choices[0].Message.Content)
	assert.Equal(t, paris.Prompt, match.Entry.Prompt)
	assert.InDelta(t, 0.995, match.Similarity, 1e-3)

	// ортогональный вектор → сходство 0, ниже порога
	_, hit, err = s.Lookup(ctx, []float32{0, 0, 1, 0}, 0.75)
	require.NoError(t, err)
	assert.False(t, hit)
}

func TestIntegration_ThresholdIsRespected(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = s.Close()
		dropCollection(t, cfg)
	})

	require.NoError(t, s.Store(ctx, newEntry([]float32{1, 0, 0, 0}, "a")))

	// cos([1,1,0,0], [1,0,0,0]) = 1/√2 ≈ 0.7071
	query := []float32{1, 1, 0, 0}

	_, hit, err := s.Lookup(ctx, query, 0.70)
	require.NoError(t, err)
	assert.True(t, hit, "0.7071 >= 0.70 must be a hit")

	_, hit, err = s.Lookup(ctx, query, 0.75)
	require.NoError(t, err)
	assert.False(t, hit, "0.7071 < 0.75 must be a miss")
}

func TestIntegration_DataSurvivesReconnect(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	first, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	t.Cleanup(func() { dropCollection(t, cfg) })

	stored := newEntry([]float32{0, 0, 0, 1}, "persisted")
	require.NoError(t, first.Store(ctx, stored))
	require.NoError(t, first.Close())

	// Новое подключение к той же коллекции, как после перезапуска прокси.
	second, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	defer second.Close()

	n, err := second.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(1), n)

	match, hit, err := second.Lookup(ctx, []float32{0, 0, 0, 1}, 0.99)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, stored.ID, match.Entry.ID)
}

func TestIntegration_RejectsDimensionMismatch(t *testing.T) {
	ctx := context.Background()
	cfg := integrationConfig(t)

	s, err := qdrantcache.New(ctx, cfg, noopLogger{})
	require.NoError(t, err)
	require.NoError(t, s.Close())
	t.Cleanup(func() { dropCollection(t, cfg) })

	cfg.VectorSize = 8
	_, err = qdrantcache.New(ctx, cfg, noopLogger{})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "vector size 4")
}
