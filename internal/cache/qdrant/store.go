// Package qdrant — хранилище семантического кэша в векторной БД Qdrant.
//
// Каждая запись кэша — точка коллекции: вектор эмбеддинга (косинусная метрика, HNSW-индекс)
// и payload с ответом LLM и метаданными. Поиск ближайшей записи выполняет сам Qdrant,
// порог сходства передаётся как score_threshold.
package qdrant

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"time"

	qc "github.com/qdrant/go-client/qdrant"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

// Версия схемы payload. Увеличиваем, если меняется формат полей.
const schemaVersion = 1

// Поля payload точки.
const (
	fieldPrompt        = "prompt"
	fieldModel         = "model"
	fieldResponse      = "response"       // JSON ответа LLM (dto.ChatCompletionResponse)
	fieldCreatedAt     = "created_at"     // Unix-время в миллисекундах
	fieldLastAccessAt  = "last_access_at" // Unix-время в миллисекундах
	fieldAccessCount   = "access_count"
	fieldSchemaVersion = "schema_version"
)

const (
	defaultTimeout = 3 * time.Second
	setupTimeout   = 30 * time.Second
)

// Config — параметры подключения и коллекции.
type Config struct {
	Host       string
	Port       int // gRPC-порт, обычно 6334
	APIKey     string
	Collection string
	VectorSize int           // размерность эмбеддингов, должна совпадать с EMBEDDING_DIM
	Timeout    time.Duration // таймаут одной операции
}

// client — подмножество методов *qc.Client, которое использует хранилище.
// Через него unit-тесты подменяют настоящий клиент фейком.
type client interface {
	HealthCheck(ctx context.Context) (*qc.HealthCheckReply, error)
	CollectionExists(ctx context.Context, collectionName string) (bool, error)
	CreateCollection(ctx context.Context, request *qc.CreateCollection) error
	GetCollectionInfo(ctx context.Context, collectionName string) (*qc.CollectionInfo, error)
	Upsert(ctx context.Context, request *qc.UpsertPoints) (*qc.UpdateResult, error)
	Query(ctx context.Context, request *qc.QueryPoints) ([]*qc.ScoredPoint, error)
	Count(ctx context.Context, request *qc.CountPoints) (uint64, error)
	Close() error
}

// Store реализует dep.CacheStore поверх Qdrant. Безопасен для конкурентного использования.
type Store struct {
	client     client
	collection string
	timeout    time.Duration
	log        logger.LoggerAdapter
}

// New подключается к Qdrant и готовит коллекцию: создаёт её, если её нет,
// или проверяет, что у существующей та же размерность и метрика.
func New(ctx context.Context, cfg Config, log logger.LoggerAdapter) (*Store, error) {
	c, err := qc.NewClient(&qc.Config{
		Host:   cfg.Host,
		Port:   cfg.Port,
		APIKey: cfg.APIKey,
	})
	if err != nil {
		return nil, fmt.Errorf("qdrant: create client for %s:%d: %w", cfg.Host, cfg.Port, err)
	}

	s, err := newWithClient(ctx, c, cfg, log)
	if err != nil {
		_ = c.Close()
		return nil, fmt.Errorf("qdrant %s:%d: %w", cfg.Host, cfg.Port, err)
	}
	return s, nil
}

func newWithClient(ctx context.Context, c client, cfg Config, log logger.LoggerAdapter) (*Store, error) {
	if cfg.Collection == "" {
		return nil, errors.New("collection name is empty")
	}
	if cfg.VectorSize <= 0 {
		return nil, fmt.Errorf("vector size must be positive, got %d", cfg.VectorSize)
	}

	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = defaultTimeout
	}

	s := &Store{
		client:     c,
		collection: cfg.Collection,
		timeout:    timeout,
		log:        log.With(slog.String("component", "cache/qdrant")),
	}

	setupCtx, cancel := context.WithTimeout(ctx, setupTimeout)
	defer cancel()

	health, err := c.HealthCheck(setupCtx)
	if err != nil {
		return nil, fmt.Errorf("server is unavailable: %w", err)
	}

	if err := s.ensureCollection(setupCtx, cfg.VectorSize); err != nil {
		return nil, err
	}

	points, err := c.Count(setupCtx, &qc.CountPoints{CollectionName: s.collection, Exact: qc.PtrOf(true)})
	if err != nil {
		return nil, fmt.Errorf("count points in %q: %w", s.collection, err)
	}

	s.log.Info("qdrant cache ready",
		slog.String("server_version", health.GetVersion()),
		slog.String("collection", s.collection),
		slog.Uint64("points", points),
	)
	return s, nil
}

func (s *Store) ensureCollection(ctx context.Context, vectorSize int) error {
	exists, err := s.client.CollectionExists(ctx, s.collection)
	if err != nil {
		return fmt.Errorf("check collection %q: %w", s.collection, err)
	}

	if !exists {
		err = s.client.CreateCollection(ctx, &qc.CreateCollection{
			CollectionName: s.collection,
			VectorsConfig: qc.NewVectorsConfig(&qc.VectorParams{
				Size:     uint64(vectorSize),
				Distance: qc.Distance_Cosine,
			}),
		})
		if err != nil {
			return fmt.Errorf("create collection %q: %w", s.collection, err)
		}
		s.log.Info("qdrant collection created",
			slog.String("collection", s.collection),
			slog.Int("vector_size", vectorSize),
		)
		return nil
	}

	info, err := s.client.GetCollectionInfo(ctx, s.collection)
	if err != nil {
		return fmt.Errorf("get collection %q: %w", s.collection, err)
	}
	params := info.GetConfig().GetParams().GetVectorsConfig().GetParams()
	if params == nil {
		return fmt.Errorf("collection %q has named vectors, expected a single unnamed vector", s.collection)
	}
	if params.GetSize() != uint64(vectorSize) {
		return fmt.Errorf("collection %q has vector size %d, but embeddings have %d (EMBEDDING_DIM); use another QDRANT_COLLECTION or delete this one",
			s.collection, params.GetSize(), vectorSize)
	}
	if params.GetDistance() != qc.Distance_Cosine {
		return fmt.Errorf("collection %q uses %s distance, expected Cosine", s.collection, params.GetDistance())
	}
	return nil
}

// Lookup ищет ближайшую запись со сходством не ниже threshold.
// Embedding в найденной записи не заполняется: вектор из Qdrant не запрашивается.
func (s *Store) Lookup(ctx context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error) {
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	points, err := s.client.Query(ctx, &qc.QueryPoints{
		CollectionName: s.collection,
		Query:          qc.NewQueryDense(embedding),
		ScoreThreshold: qc.PtrOf(threshold),
		Limit:          qc.PtrOf(uint64(1)),
		WithPayload:    qc.NewWithPayload(true),
	})
	if err != nil {
		return model.CacheMatch{}, false, fmt.Errorf("qdrant: query: %w", err)
	}
	if len(points) == 0 {
		s.log.Debug("qdrant search: no match", slog.Float64("threshold", float64(threshold)))
		return model.CacheMatch{}, false, nil
	}

	best := points[0]
	id := best.GetId().GetUuid()
	entry, err := entryFromPayload(id, best.GetPayload())
	if err != nil {
		return model.CacheMatch{}, false, fmt.Errorf("qdrant: point %s: %w", id, err)
	}

	s.log.Debug("qdrant search: match",
		slog.String("id", id),
		slog.Float64("similarity", float64(best.GetScore())),
	)
	return model.CacheMatch{Entry: entry, Similarity: best.GetScore()}, true, nil
}

// Store сохраняет запись как точку коллекции. Upsert ждёт применения (wait=true),
// поэтому запись видна следующему Lookup сразу.
func (s *Store) Store(ctx context.Context, entry model.CacheEntry) error {
	if entry.ID == "" {
		return errors.New("qdrant: entry ID is empty")
	}

	payload, err := payloadFromEntry(entry)
	if err != nil {
		return fmt.Errorf("qdrant: entry %s: %w", entry.ID, err)
	}

	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	_, err = s.client.Upsert(ctx, &qc.UpsertPoints{
		CollectionName: s.collection,
		Wait:           qc.PtrOf(true),
		Points: []*qc.PointStruct{{
			Id:      qc.NewIDUUID(entry.ID),
			Vectors: qc.NewVectorsDense(entry.Embedding),
			Payload: payload,
		}},
	})
	if err != nil {
		return fmt.Errorf("qdrant: upsert %s: %w", entry.ID, err)
	}

	s.log.Debug("qdrant insert", slog.String("id", entry.ID), slog.String("model", entry.Model))
	return nil
}

// Len возвращает точное число записей в коллекции.
func (s *Store) Len(ctx context.Context) (int64, error) {
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	n, err := s.client.Count(ctx, &qc.CountPoints{CollectionName: s.collection, Exact: qc.PtrOf(true)})
	if err != nil {
		return 0, fmt.Errorf("qdrant: count: %w", err)
	}
	return int64(n), nil
}

// Ping проверяет, что сервер Qdrant отвечает.
func (s *Store) Ping(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	if _, err := s.client.HealthCheck(ctx); err != nil {
		return fmt.Errorf("qdrant: health check: %w", err)
	}
	return nil
}

// Close закрывает соединения с Qdrant.
func (s *Store) Close() error {
	return s.client.Close()
}

func payloadFromEntry(entry model.CacheEntry) (map[string]*qc.Value, error) {
	respJSON, err := json.Marshal(entry.Response)
	if err != nil {
		return nil, fmt.Errorf("encode response: %w", err)
	}

	return map[string]*qc.Value{
		fieldPrompt:        qc.NewValueString(entry.Prompt),
		fieldModel:         qc.NewValueString(entry.Model),
		fieldResponse:      qc.NewValueString(string(respJSON)),
		fieldCreatedAt:     qc.NewValueInt(entry.CreatedAt.UnixMilli()),
		fieldLastAccessAt:  qc.NewValueInt(entry.LastAccessAt.UnixMilli()),
		fieldAccessCount:   qc.NewValueInt(entry.AccessCount),
		fieldSchemaVersion: qc.NewValueInt(schemaVersion),
	}, nil
}

func entryFromPayload(id string, p map[string]*qc.Value) (model.CacheEntry, error) {
	raw := p[fieldResponse].GetStringValue()
	if raw == "" {
		return model.CacheEntry{}, errors.New("payload has no response")
	}

	var resp dto.ChatCompletionResponse
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return model.CacheEntry{}, fmt.Errorf("decode response: %w", err)
	}

	return model.CacheEntry{
		ID:           id,
		Prompt:       p[fieldPrompt].GetStringValue(),
		Model:        p[fieldModel].GetStringValue(),
		Response:     resp,
		CreatedAt:    time.UnixMilli(p[fieldCreatedAt].GetIntegerValue()),
		LastAccessAt: time.UnixMilli(p[fieldLastAccessAt].GetIntegerValue()),
		AccessCount:  p[fieldAccessCount].GetIntegerValue(),
	}, nil
}
