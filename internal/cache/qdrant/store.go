// Package qdrant — хранилище семантического кэша в векторной БД Qdrant.
//
// Каждая запись кэша — точка коллекции: вектор эмбеддинга (косинусная метрика, HNSW-индекс)
// и payload с ответом LLM и метаданными. Поиск ближайшей записи выполняет сам Qdrant,
// порог сходства передаётся как score_threshold.
//
// Вытеснение. Состояние политики хранится в payload: время создания, время последнего
// обращения, число попаданий и ключ гибридной политики (eviction.HybridKey). На эти поля
// построены payload-индексы, поэтому жертвы при переполнении выбираются сортировкой
// (order_by) на стороне Qdrant, а истёкшие записи удаляются фильтром по created_at.
package qdrant

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	qc "github.com/qdrant/go-client/qdrant"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/cache/eviction"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

// Версия схемы payload. 2 — добавлен evict_key.
const schemaVersion = 2

// Поля payload точки.
const (
	fieldPrompt        = "prompt"
	fieldModel         = "model"
	fieldResponse      = "response"       // JSON ответа LLM (dto.ChatCompletionResponse)
	fieldCreatedAt     = "created_at"     // Unix-время в миллисекундах
	fieldLastAccessAt  = "last_access_at" // Unix-время в миллисекундах
	fieldAccessCount   = "access_count"
	fieldEvictKey      = "evict_key" // ключ гибридной политики: чем больше, тем раньше вытеснение
	fieldSchemaVersion = "schema_version"
)

// indexedFields — поля с payload-индексами: по ним фильтруют истёкшие записи и сортируют жертв.
var indexedFields = map[string]qc.FieldType{
	fieldCreatedAt:    qc.FieldType_FieldTypeInteger,
	fieldLastAccessAt: qc.FieldType_FieldTypeInteger,
	fieldEvictKey:     qc.FieldType_FieldTypeFloat,
}

const (
	defaultTimeout = 3 * time.Second
	setupTimeout   = 30 * time.Second
)

// Config — параметры подключения, коллекции и вытеснения.
type Config struct {
	Host       string
	Port       int // gRPC-порт, обычно 6334
	APIKey     string
	Collection string
	VectorSize int           // размерность эмбеддингов, должна совпадать с EMBEDDING_DIM
	Timeout    time.Duration // таймаут одной операции

	MaxEntries int               // предел числа точек; 0 — без предела
	Eviction   eviction.Config   // политика вытеснения; пустая — FIFO
	Recorder   eviction.Recorder // получатель метрик вытеснения; может быть nil
	Now        func() time.Time  // часы; по умолчанию time.Now

	// TouchQueue — ёмкость очереди фонового обновления статистики обращений (touch.go).
	// 0 — обновлять синхронно во время поиска.
	TouchQueue int
}

// client — подмножество методов *qc.Client, которое использует хранилище.
// Через него unit-тесты подменяют настоящий клиент фейком.
type client interface {
	HealthCheck(ctx context.Context) (*qc.HealthCheckReply, error)
	CollectionExists(ctx context.Context, collectionName string) (bool, error)
	CreateCollection(ctx context.Context, request *qc.CreateCollection) error
	GetCollectionInfo(ctx context.Context, collectionName string) (*qc.CollectionInfo, error)
	CreateFieldIndex(ctx context.Context, request *qc.CreateFieldIndexCollection) (*qc.UpdateResult, error)
	Upsert(ctx context.Context, request *qc.UpsertPoints) (*qc.UpdateResult, error)
	Query(ctx context.Context, request *qc.QueryPoints) ([]*qc.ScoredPoint, error)
	SetPayload(ctx context.Context, request *qc.SetPayloadPoints) (*qc.UpdateResult, error)
	UpdateBatch(ctx context.Context, request *qc.UpdateBatchPoints) ([]*qc.UpdateResult, error)
	Scroll(ctx context.Context, request *qc.ScrollPoints) ([]*qc.RetrievedPoint, error)
	Delete(ctx context.Context, request *qc.DeletePoints) (*qc.UpdateResult, error)
	Count(ctx context.Context, request *qc.CountPoints) (uint64, error)
	Close() error
}

// Store реализует dep.CacheStore поверх Qdrant. Безопасен для конкурентного использования.
type Store struct {
	client     client
	collection string
	timeout    time.Duration
	log        logger.LoggerAdapter

	maxEntries int
	eviction   eviction.Config
	recorder   eviction.Recorder
	now        func() time.Time
	evictMu    sync.Mutex // сериализует проверку и вытеснение при переполнении

	// Фоновое обновление статистики обращений (touch.go); touches == nil — синхронное.
	touches        chan touchOp
	touchDone      chan struct{}
	touchWG        sync.WaitGroup
	touchMu        sync.RWMutex // упорядочивает постановку обновлений и закрытие очереди
	touchClosed    bool
	touchesDropped atomic.Int64
}

// New подключается к Qdrant и готовит коллекцию: создаёт её, если её нет,
// или проверяет, что у существующей та же размерность и метрика; создаёт недостающие индексы.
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
	if cfg.MaxEntries < 0 {
		return nil, fmt.Errorf("max entries must not be negative, got %d", cfg.MaxEntries)
	}
	if cfg.TouchQueue < 0 {
		return nil, fmt.Errorf("touch queue must not be negative, got %d", cfg.TouchQueue)
	}
	if cfg.Eviction.Policy == "" {
		cfg.Eviction.Policy = eviction.FIFO
	}
	if err := cfg.Eviction.Validate(); err != nil {
		return nil, err
	}

	s := &Store{
		client:     c,
		collection: cfg.Collection,
		timeout:    cfg.Timeout,
		log:        log.With(slog.String("component", "cache/qdrant")),
		maxEntries: cfg.MaxEntries,
		eviction:   cfg.Eviction,
		recorder:   cfg.Recorder,
		now:        cfg.Now,
	}
	if s.timeout <= 0 {
		s.timeout = defaultTimeout
	}
	if s.now == nil {
		s.now = time.Now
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

	if cfg.TouchQueue > 0 {
		s.touches = make(chan touchOp, cfg.TouchQueue)
		s.touchDone = make(chan struct{})
		s.touchWG.Add(1)
		go s.touchWorker()
	}

	s.log.Info("qdrant cache ready",
		slog.String("server_version", health.GetVersion()),
		slog.String("collection", s.collection),
		slog.Uint64("points", points),
		slog.String("eviction_policy", s.eviction.Policy),
		slog.Int("max_entries", s.maxEntries),
		slog.Bool("async_access_stats", s.touches != nil),
	)
	return s, nil
}

func (s *Store) ensureCollection(ctx context.Context, vectorSize int) error {
	exists, err := s.client.CollectionExists(ctx, s.collection)
	if err != nil {
		return fmt.Errorf("check collection %q: %w", s.collection, err)
	}

	indexed := map[string]bool{}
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
	} else {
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
		for field := range info.GetPayloadSchema() {
			indexed[field] = true
		}
	}

	return s.ensureIndexes(ctx, indexed)
}

// ensureIndexes создаёт недостающие payload-индексы (коллекции из шага 2 их не имеют).
func (s *Store) ensureIndexes(ctx context.Context, indexed map[string]bool) error {
	for _, field := range []string{fieldCreatedAt, fieldLastAccessAt, fieldEvictKey} {
		if indexed[field] {
			continue
		}
		_, err := s.client.CreateFieldIndex(ctx, &qc.CreateFieldIndexCollection{
			CollectionName: s.collection,
			FieldName:      field,
			FieldType:      qc.PtrOf(indexedFields[field]),
			Wait:           qc.PtrOf(true),
		})
		if err != nil {
			return fmt.Errorf("create index on %q: %w", field, err)
		}
	}
	return nil
}

// Lookup ищет ближайшую неистёкшую запись со сходством не ниже threshold.
// При попадании обновляет время обращения и счётчик в payload: в фоне (Config.TouchQueue > 0)
// или сразу, не дожидаясь применения. Embedding в найденной записи не заполняется.
func (s *Store) Lookup(ctx context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error) {
	now := s.now()
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	req := &qc.QueryPoints{
		CollectionName: s.collection,
		Query:          qc.NewQueryDense(embedding),
		ScoreThreshold: qc.PtrOf(threshold),
		Limit:          qc.PtrOf(uint64(1)),
		WithPayload:    qc.NewWithPayload(true),
	}
	if s.eviction.TTL > 0 {
		req.Filter = createdSince(now.Add(-s.eviction.TTL))
	}

	points, err := s.client.Query(ctx, req)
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

	entry.AccessCount++
	entry.LastAccessAt = now
	if s.touches != nil {
		s.enqueueTouch(entry)
	} else if err := s.touch(ctx, entry); err != nil {
		s.log.Warn("qdrant: access stats not updated", slog.String("id", id), slog.String("err", err.Error()))
	}

	s.log.Debug("qdrant search: match",
		slog.String("id", id),
		slog.Float64("similarity", float64(best.GetScore())),
	)
	return model.CacheMatch{Entry: entry, Similarity: best.GetScore()}, true, nil
}

// touch синхронно записывает в payload новые время обращения, счётчик и ключ вытеснения.
// Счётчик обновляется без блокировки (прочитать → прибавить → записать), поэтому при
// одновременных попаданиях в одну запись часть инкрементов теряется. Для выбора жертвы
// такая точность достаточна; фоновый режим (touch.go) теряет их меньше.
func (s *Store) touch(ctx context.Context, e model.CacheEntry) error {
	_, err := s.client.SetPayload(ctx, &qc.SetPayloadPoints{
		CollectionName: s.collection,
		Wait:           qc.PtrOf(false),
		PointsSelector: qc.NewPointsSelector(qc.NewIDUUID(e.ID)),
		Payload:        s.touchPayload(e),
	})
	return err
}

// Store сохраняет запись как точку коллекции (upsert ждёт применения, поэтому запись
// видна следующему Lookup сразу), затем при переполнении вытесняет лишние записи.
func (s *Store) Store(ctx context.Context, entry model.CacheEntry) error {
	if entry.ID == "" {
		return errors.New("qdrant: entry ID is empty")
	}
	now := s.now()
	if entry.CreatedAt.IsZero() {
		entry.CreatedAt = now
	}
	if entry.LastAccessAt.IsZero() {
		entry.LastAccessAt = entry.CreatedAt
	}

	payload, err := s.payloadFromEntry(entry)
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

	if s.maxEntries > 0 {
		if err := s.enforceCapacity(ctx); err != nil {
			// Запись уже сохранена; переполнение будет устранено при следующей вставке.
			s.log.Warn("qdrant: eviction failed", slog.String("err", err.Error()))
		}
	}
	return nil
}

// enforceCapacity удаляет истёкшие записи, а если коллекция всё ещё больше предела —
// жертвы политики, выбранные сортировкой по её полю.
func (s *Store) enforceCapacity(ctx context.Context) error {
	s.evictMu.Lock()
	defer s.evictMu.Unlock()

	count, err := s.client.Count(ctx, &qc.CountPoints{CollectionName: s.collection, Exact: qc.PtrOf(true)})
	if err != nil {
		return fmt.Errorf("count: %w", err)
	}
	if int(count) <= s.maxEntries {
		return nil
	}

	if s.eviction.TTL > 0 {
		removed, err := s.purgeExpired(ctx)
		if err != nil {
			return err
		}
		count -= uint64(removed)
	}

	overflow := int(count) - s.maxEntries
	if overflow <= 0 {
		return nil
	}

	order := victimOrder(s.eviction.Policy)
	ids, err := s.selectVictims(ctx, order, overflow, nil)
	if err != nil {
		return err
	}
	if len(ids) < overflow && order.GetKey() != fieldCreatedAt {
		// Точки без поля сортировки (например, evict_key у записей схемы 1) в order_by
		// не попадают. Недостающих жертв добираем самыми старыми записями.
		ids, err = s.selectVictims(ctx, victimOrder(eviction.FIFO), overflow, ids)
		if err != nil {
			return err
		}
	}
	if len(ids) == 0 {
		return nil
	}

	_, err = s.client.Delete(ctx, &qc.DeletePoints{
		CollectionName: s.collection,
		Wait:           qc.PtrOf(true),
		Points:         qc.NewPointsSelectorIDs(ids),
	})
	if err != nil {
		return fmt.Errorf("delete victims: %w", err)
	}

	s.record(eviction.ReasonCapacity, len(ids))
	s.log.Debug("qdrant eviction", slog.Int("evicted", len(ids)), slog.String("policy", s.eviction.Policy))
	return nil
}

// selectVictims дополняет chosen точками в порядке order, пока их не станет want.
func (s *Store) selectVictims(ctx context.Context, order *qc.OrderBy, want int, chosen []*qc.PointId) ([]*qc.PointId, error) {
	points, err := s.client.Scroll(ctx, &qc.ScrollPoints{
		CollectionName: s.collection,
		Limit:          qc.PtrOf(uint32(want)),
		OrderBy:        order,
		WithPayload:    qc.NewWithPayload(false),
	})
	if err != nil {
		return nil, fmt.Errorf("select victims by %s: %w", order.GetKey(), err)
	}

	seen := make(map[string]bool, len(chosen))
	for _, id := range chosen {
		seen[id.GetUuid()] = true
	}
	for _, p := range points {
		if len(chosen) >= want {
			break
		}
		if id := p.GetId(); !seen[id.GetUuid()] {
			seen[id.GetUuid()] = true
			chosen = append(chosen, id)
		}
	}
	return chosen, nil
}

// victimOrder — порядок, в котором точки становятся жертвами при переполнении.
func victimOrder(policy string) *qc.OrderBy {
	switch policy {
	case eviction.LRU:
		return &qc.OrderBy{Key: fieldLastAccessAt, Direction: qc.Direction_Asc.Enum()}
	case eviction.Hybrid:
		return &qc.OrderBy{Key: fieldEvictKey, Direction: qc.Direction_Desc.Enum()}
	default: // FIFO и TTL: самые старые записи
		return &qc.OrderBy{Key: fieldCreatedAt, Direction: qc.Direction_Asc.Enum()}
	}
}

// PurgeExpired удаляет записи с истёкшим TTL и возвращает их число. Без TTL ничего не делает.
func (s *Store) PurgeExpired(ctx context.Context) (int, error) {
	if s.eviction.TTL <= 0 {
		return 0, nil
	}
	ctx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()
	return s.purgeExpired(ctx)
}

func (s *Store) purgeExpired(ctx context.Context) (int, error) {
	expired := createdBefore(s.now().Add(-s.eviction.TTL))

	n, err := s.client.Count(ctx, &qc.CountPoints{CollectionName: s.collection, Filter: expired, Exact: qc.PtrOf(true)})
	if err != nil {
		return 0, fmt.Errorf("qdrant: count expired: %w", err)
	}
	if n == 0 {
		return 0, nil
	}

	_, err = s.client.Delete(ctx, &qc.DeletePoints{
		CollectionName: s.collection,
		Wait:           qc.PtrOf(true),
		Points:         qc.NewPointsSelectorFilter(expired),
	})
	if err != nil {
		return 0, fmt.Errorf("qdrant: delete expired: %w", err)
	}

	s.record(eviction.ReasonExpired, int(n))
	return int(n), nil
}

func (s *Store) record(reason string, n int) {
	if s.recorder != nil && n > 0 {
		s.recorder.RecordEviction(reason, n)
	}
}

// createdSince — точки, созданные позже t: при t = now − TTL это ещё живые записи.
// Граница та же, что у политик в памяти: запись истекает, когда её возраст достигает TTL.
func createdSince(t time.Time) *qc.Filter {
	return &qc.Filter{Must: []*qc.Condition{
		qc.NewRange(fieldCreatedAt, &qc.Range{Gt: qc.PtrOf(float64(t.UnixMilli()))}),
	}}
}

// createdBefore — точки, созданные не позже t: при t = now − TTL это истёкшие записи.
func createdBefore(t time.Time) *qc.Filter {
	return &qc.Filter{Must: []*qc.Condition{
		qc.NewRange(fieldCreatedAt, &qc.Range{Lte: qc.PtrOf(float64(t.UnixMilli()))}),
	}}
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

// Close применяет накопленные обновления статистики и закрывает соединения с Qdrant.
func (s *Store) Close() error {
	s.closeTouches()
	return s.client.Close()
}

// evictKey — ключ гибридной политики; для остальных политик не используется и равен 0.
func (s *Store) evictKey(e model.CacheEntry) float64 {
	if s.eviction.Policy != eviction.Hybrid {
		return 0
	}
	return eviction.HybridKey(e.CreatedAt, e.LastAccessAt, e.AccessCount, s.eviction.TTL, s.eviction.Weights)
}

func (s *Store) payloadFromEntry(entry model.CacheEntry) (map[string]*qc.Value, error) {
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
		fieldEvictKey:      qc.NewValueDouble(s.evictKey(entry)),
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
