package qdrant

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	qc "github.com/qdrant/go-client/qdrant"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/cache/eviction"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
)

// ---- тестовые двойники ----

type noopLogger struct{}

func (noopLogger) Info(string, ...any)                {}
func (noopLogger) Error(string, ...any)               {}
func (noopLogger) Warn(string, ...any)                {}
func (noopLogger) Debug(string, ...any)               {}
func (l noopLogger) With(...any) logger.LoggerAdapter { return l }

// fakeClient записывает запросы и отдаёт заранее заданные ответы.
// Если echo=true, Query возвращает последнюю записанную точку — так проверяется
// симметрия кодирования и декодирования payload.
type fakeClient struct {
	healthErr error

	exists    bool
	existsErr error
	created   *qc.CreateCollection
	createErr error
	info      *qc.CollectionInfo
	infoErr   error
	indexes   []*qc.CreateFieldIndexCollection

	upserts   []*qc.UpsertPoints
	upsertErr error

	queries   []*qc.QueryPoints
	queryResp []*qc.ScoredPoint
	queryErr  error
	echo      bool

	payloads   []*qc.SetPayloadPoints
	payloadErr error

	// UpdateBatch вызывает фоновый воркер, поэтому его поля защищены мьютексом.
	batchMu      sync.Mutex
	batches      []*qc.UpdateBatchPoints
	batchErr     error
	batchGate    chan struct{} // если задан, UpdateBatch ждёт его закрытия
	batchEntered chan struct{} // если задан, UpdateBatch сообщает в него о начале вызова

	scrolls     []*qc.ScrollPoints
	scrollResp  []*qc.RetrievedPoint
	scrollByKey map[string][]*qc.RetrievedPoint // ответ Scroll по ключу сортировки, если задан

	deletes []*qc.DeletePoints

	count        uint64 // ответ Count без фильтра
	expiredCount uint64 // ответ Count с фильтром
	countErr     error

	lastDeadline bool
	closed       bool
}

func (f *fakeClient) HealthCheck(ctx context.Context) (*qc.HealthCheckReply, error) {
	_, f.lastDeadline = ctx.Deadline()
	if f.healthErr != nil {
		return nil, f.healthErr
	}
	return &qc.HealthCheckReply{Title: "qdrant", Version: "1.20.3"}, nil
}

func (f *fakeClient) CollectionExists(context.Context, string) (bool, error) {
	return f.exists, f.existsErr
}

func (f *fakeClient) CreateCollection(_ context.Context, r *qc.CreateCollection) error {
	f.created = r
	return f.createErr
}

func (f *fakeClient) GetCollectionInfo(context.Context, string) (*qc.CollectionInfo, error) {
	return f.info, f.infoErr
}

func (f *fakeClient) CreateFieldIndex(_ context.Context, r *qc.CreateFieldIndexCollection) (*qc.UpdateResult, error) {
	f.indexes = append(f.indexes, r)
	return &qc.UpdateResult{}, nil
}

func (f *fakeClient) Upsert(ctx context.Context, r *qc.UpsertPoints) (*qc.UpdateResult, error) {
	_, f.lastDeadline = ctx.Deadline()
	f.upserts = append(f.upserts, r)
	return &qc.UpdateResult{}, f.upsertErr
}

func (f *fakeClient) Query(ctx context.Context, r *qc.QueryPoints) ([]*qc.ScoredPoint, error) {
	_, f.lastDeadline = ctx.Deadline()
	f.queries = append(f.queries, r)
	if f.queryErr != nil {
		return nil, f.queryErr
	}
	if f.echo && len(f.upserts) > 0 {
		p := f.upserts[len(f.upserts)-1].Points[0]
		return []*qc.ScoredPoint{{Id: p.Id, Payload: p.Payload, Score: 0.95}}, nil
	}
	return f.queryResp, nil
}

func (f *fakeClient) SetPayload(_ context.Context, r *qc.SetPayloadPoints) (*qc.UpdateResult, error) {
	f.payloads = append(f.payloads, r)
	return &qc.UpdateResult{}, f.payloadErr
}

func (f *fakeClient) UpdateBatch(_ context.Context, r *qc.UpdateBatchPoints) ([]*qc.UpdateResult, error) {
	if f.batchEntered != nil {
		select {
		case f.batchEntered <- struct{}{}:
		default:
		}
	}
	if f.batchGate != nil {
		<-f.batchGate
	}
	f.batchMu.Lock()
	defer f.batchMu.Unlock()
	f.batches = append(f.batches, r)
	return nil, f.batchErr
}

// appliedTouches — все операции SetPayload из пакетных запросов воркера, по порядку.
func (f *fakeClient) appliedTouches() []*qc.PointsUpdateOperation_SetPayload {
	f.batchMu.Lock()
	defer f.batchMu.Unlock()
	var out []*qc.PointsUpdateOperation_SetPayload
	for _, b := range f.batches {
		for _, op := range b.GetOperations() {
			out = append(out, op.GetSetPayload())
		}
	}
	return out
}

func (f *fakeClient) Scroll(_ context.Context, r *qc.ScrollPoints) ([]*qc.RetrievedPoint, error) {
	f.scrolls = append(f.scrolls, r)
	if f.scrollByKey != nil {
		return f.scrollByKey[r.GetOrderBy().GetKey()], nil
	}
	return f.scrollResp, nil
}

func (f *fakeClient) Delete(_ context.Context, r *qc.DeletePoints) (*qc.UpdateResult, error) {
	f.deletes = append(f.deletes, r)
	return &qc.UpdateResult{}, nil
}

func (f *fakeClient) Count(_ context.Context, r *qc.CountPoints) (uint64, error) {
	if f.countErr != nil {
		return 0, f.countErr
	}
	if r.GetFilter() != nil {
		return f.expiredCount, nil
	}
	return f.count, nil
}

func (f *fakeClient) Close() error {
	f.closed = true
	return nil
}

// ---- хелперы ----

const testUUID = "5c56c793-69f3-4fbf-87e6-c4bf54c28c26"

var (
	ctx   = context.Background()
	fixed = time.UnixMilli(1_765_000_000_123)
)

func testConfig() Config {
	return Config{Collection: "semantic_cache", VectorSize: 4, Timeout: time.Second, Now: func() time.Time { return fixed }}
}

func collectionInfo(size uint64, distance qc.Distance, indexed ...string) *qc.CollectionInfo {
	schema := map[string]*qc.PayloadSchemaInfo{}
	for _, f := range indexed {
		schema[f] = &qc.PayloadSchemaInfo{}
	}
	return &qc.CollectionInfo{
		Config: &qc.CollectionConfig{
			Params: &qc.CollectionParams{
				VectorsConfig: qc.NewVectorsConfig(&qc.VectorParams{Size: size, Distance: distance}),
			},
		},
		PayloadSchema: schema,
	}
}

func newTestStore(t *testing.T, f *fakeClient, mutate ...func(*Config)) *Store {
	t.Helper()
	cfg := testConfig()
	for _, m := range mutate {
		m(&cfg)
	}
	s, err := newWithClient(ctx, f, cfg, noopLogger{})
	require.NoError(t, err)
	return s
}

func withEviction(policy string, ttl time.Duration, maxEntries int) func(*Config) {
	return func(c *Config) {
		c.Eviction = eviction.Config{Policy: policy, TTL: ttl, Weights: eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5}}
		c.MaxEntries = maxEntries
	}
}

type recorder struct{ byReason map[string]int }

func (r *recorder) RecordEviction(reason string, n int) {
	if r.byReason == nil {
		r.byReason = map[string]int{}
	}
	r.byReason[reason] += n
}

func sampleEntry() model.CacheEntry {
	return model.CacheEntry{
		ID:        testUUID,
		Embedding: []float32{0.1, 0.2, 0.3, 0.4},
		Prompt:    "What is the capital of France?",
		Model:     "llama3.2:latest",
		Response: dto.ChatCompletionResponse{
			Id:      "chatcmpl-1",
			Model:   "llama3.2:latest",
			Choices: []dto.Choice{{Message: dto.Message{Role: "assistant", Content: "Paris"}, FinishReason: "stop"}},
			Usage:   dto.Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12},
		},
		CreatedAt:    fixed.Add(-time.Minute),
		LastAccessAt: fixed.Add(-time.Minute),
		AccessCount:  0,
	}
}

func rangeOf(t *testing.T, f *qc.Filter) (string, *qc.Range) {
	t.Helper()
	require.NotNil(t, f)
	require.Len(t, f.GetMust(), 1)
	field := f.GetMust()[0].GetField()
	require.NotNil(t, field)
	return field.GetKey(), field.GetRange()
}

// ---- подготовка коллекции ----

func TestNew_CreatesCollectionAndIndexesWhenMissing(t *testing.T) {
	f := &fakeClient{exists: false}
	newTestStore(t, f)

	require.NotNil(t, f.created, "collection must be created")
	assert.Equal(t, "semantic_cache", f.created.GetCollectionName())
	params := f.created.GetVectorsConfig().GetParams()
	assert.Equal(t, uint64(4), params.GetSize())
	assert.Equal(t, qc.Distance_Cosine, params.GetDistance())

	got := map[string]qc.FieldType{}
	for _, idx := range f.indexes {
		got[idx.GetFieldName()] = idx.GetFieldType()
	}
	assert.Equal(t, map[string]qc.FieldType{
		fieldCreatedAt:    qc.FieldType_FieldTypeInteger,
		fieldLastAccessAt: qc.FieldType_FieldTypeInteger,
		fieldEvictKey:     qc.FieldType_FieldTypeFloat,
	}, got)
}

func TestNew_ExistingCollectionGetsOnlyMissingIndexes(t *testing.T) {
	f := &fakeClient{exists: true, info: collectionInfo(4, qc.Distance_Cosine, fieldCreatedAt)}
	newTestStore(t, f)

	assert.Nil(t, f.created, "existing collection must not be recreated")
	var fields []string
	for _, idx := range f.indexes {
		fields = append(fields, idx.GetFieldName())
	}
	assert.ElementsMatch(t, []string{fieldLastAccessAt, fieldEvictKey}, fields)
}

func TestNew_RejectsVectorSizeMismatch(t *testing.T) {
	f := &fakeClient{exists: true, info: collectionInfo(768, qc.Distance_Cosine)}
	_, err := newWithClient(ctx, f, testConfig(), noopLogger{})

	require.Error(t, err)
	assert.Contains(t, err.Error(), "vector size 768")
}

func TestNew_RejectsNonCosineDistance(t *testing.T) {
	f := &fakeClient{exists: true, info: collectionInfo(4, qc.Distance_Euclid)}
	_, err := newWithClient(ctx, f, testConfig(), noopLogger{})

	require.Error(t, err)
	assert.Contains(t, err.Error(), "expected Cosine")
}

func TestNew_ServerUnavailable(t *testing.T) {
	f := &fakeClient{healthErr: errors.New("connection refused")}
	_, err := newWithClient(ctx, f, testConfig(), noopLogger{})

	require.Error(t, err)
	assert.Contains(t, err.Error(), "unavailable")
	assert.Nil(t, f.created)
}

func TestNew_ValidatesConfig(t *testing.T) {
	cases := map[string]func(*Config){
		"empty collection":   func(c *Config) { c.Collection = "" },
		"zero vector size":   func(c *Config) { c.VectorSize = 0 },
		"negative max":       func(c *Config) { c.MaxEntries = -1 },
		"ttl policy, no ttl": func(c *Config) { c.Eviction = eviction.Config{Policy: eviction.TTL} },
		"unknown eviction":   func(c *Config) { c.Eviction = eviction.Config{Policy: "random"} },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			cfg := testConfig()
			mutate(&cfg)
			_, err := newWithClient(ctx, &fakeClient{}, cfg, noopLogger{})
			require.Error(t, err)
		})
	}
}

// ---- запись ----

func TestStore_UpsertsPointWithPayload(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f, withEviction(eviction.Hybrid, time.Hour, 0))
	e := sampleEntry()

	require.NoError(t, s.Store(ctx, e))

	require.Len(t, f.upserts, 1)
	req := f.upserts[0]
	assert.Equal(t, "semantic_cache", req.GetCollectionName())
	assert.True(t, req.GetWait(), "upsert must wait so the entry is visible to the next lookup")
	assert.True(t, f.lastDeadline, "operation must run with a timeout")

	require.Len(t, req.GetPoints(), 1)
	p := req.GetPoints()[0]
	assert.Equal(t, testUUID, p.GetId().GetUuid())
	assert.True(t, proto.Equal(qc.NewVectorsDense(e.Embedding), p.GetVectors()), "vector must be sent as is")

	payload := p.GetPayload()
	assert.Equal(t, e.Prompt, payload[fieldPrompt].GetStringValue())
	assert.Equal(t, e.Model, payload[fieldModel].GetStringValue())
	assert.Contains(t, payload[fieldResponse].GetStringValue(), `"content":"Paris"`)
	assert.Equal(t, e.CreatedAt.UnixMilli(), payload[fieldCreatedAt].GetIntegerValue())
	assert.Equal(t, e.LastAccessAt.UnixMilli(), payload[fieldLastAccessAt].GetIntegerValue())
	assert.Equal(t, int64(0), payload[fieldAccessCount].GetIntegerValue())
	assert.Equal(t, int64(schemaVersion), payload[fieldSchemaVersion].GetIntegerValue())
	wantKey := eviction.HybridKey(e.CreatedAt, e.LastAccessAt, 0, time.Hour, eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5})
	assert.InDelta(t, wantKey, payload[fieldEvictKey].GetDoubleValue(), 1e-6)
}

func TestStore_RejectsEmptyID(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f)
	e := sampleEntry()
	e.ID = ""

	require.Error(t, s.Store(ctx, e))
	assert.Empty(t, f.upserts)
}

func TestStore_WrapsClientError(t *testing.T) {
	cause := errors.New("deadline exceeded")
	s := newTestStore(t, &fakeClient{upsertErr: cause})

	err := s.Store(ctx, sampleEntry())
	require.ErrorIs(t, err, cause)
}

func TestStore_UnderCapacity_NoEviction(t *testing.T) {
	f := &fakeClient{count: 3}
	s := newTestStore(t, f, withEviction(eviction.LRU, 0, 3))

	require.NoError(t, s.Store(ctx, sampleEntry()))
	assert.Empty(t, f.scrolls)
	assert.Empty(t, f.deletes)
}

func TestStore_OverCapacity_EvictsByPolicyOrder(t *testing.T) {
	tests := []struct {
		policy  string
		ttl     time.Duration
		wantKey string
		wantDir qc.Direction
	}{
		{eviction.FIFO, 0, fieldCreatedAt, qc.Direction_Asc},
		{eviction.TTL, time.Hour, fieldCreatedAt, qc.Direction_Asc},
		{eviction.LRU, 0, fieldLastAccessAt, qc.Direction_Asc},
		{eviction.Hybrid, time.Hour, fieldEvictKey, qc.Direction_Desc},
	}
	for _, tt := range tests {
		t.Run(tt.policy, func(t *testing.T) {
			rec := &recorder{}
			f := &fakeClient{count: 5, scrollResp: []*qc.RetrievedPoint{
				{Id: qc.NewIDUUID("11111111-1111-1111-1111-111111111111")},
				{Id: qc.NewIDUUID("22222222-2222-2222-2222-222222222222")},
			}}
			s := newTestStore(t, f, withEviction(tt.policy, tt.ttl, 3), func(c *Config) { c.Recorder = rec })

			require.NoError(t, s.Store(ctx, sampleEntry()))

			require.Len(t, f.scrolls, 1)
			sc := f.scrolls[0]
			assert.Equal(t, uint32(2), sc.GetLimit(), "evict exactly the overflow (5 − 3)")
			assert.Equal(t, tt.wantKey, sc.GetOrderBy().GetKey())
			assert.Equal(t, tt.wantDir, sc.GetOrderBy().GetDirection())

			require.NotEmpty(t, f.deletes)
			del := f.deletes[len(f.deletes)-1]
			assert.True(t, del.GetWait())
			ids := del.GetPoints().GetPoints().GetIds()
			require.Len(t, ids, 2)
			assert.Equal(t, "11111111-1111-1111-1111-111111111111", ids[0].GetUuid())
			assert.Equal(t, 2, rec.byReason[eviction.ReasonCapacity])
		})
	}
}

func TestStore_OverCapacity_FallsBackToOldestForPointsWithoutKey(t *testing.T) {
	const (
		a = "aaaaaaaa-0000-0000-0000-000000000000"
		b = "bbbbbbbb-0000-0000-0000-000000000000"
		c = "cccccccc-0000-0000-0000-000000000000"
	)
	f := &fakeClient{count: 6, scrollByKey: map[string][]*qc.RetrievedPoint{
		fieldEvictKey:  {{Id: qc.NewIDUUID(a)}},                                               // только у одной точки есть evict_key
		fieldCreatedAt: {{Id: qc.NewIDUUID(a)}, {Id: qc.NewIDUUID(b)}, {Id: qc.NewIDUUID(c)}}, // старые точки схемы 1
	}}
	s := newTestStore(t, f, withEviction(eviction.Hybrid, time.Hour, 3))

	require.NoError(t, s.Store(ctx, sampleEntry()))

	require.Len(t, f.scrolls, 2, "second pass by created_at must fill the gap")
	assert.Equal(t, fieldCreatedAt, f.scrolls[1].GetOrderBy().GetKey())
	ids := f.deletes[len(f.deletes)-1].GetPoints().GetPoints().GetIds()
	var got []string
	for _, id := range ids {
		got = append(got, id.GetUuid())
	}
	assert.Equal(t, []string{a, b, c}, got, "victims are unique and exactly the overflow (6 − 3)")
}

func TestStore_OverCapacity_ExpiredGoFirst(t *testing.T) {
	rec := &recorder{}
	f := &fakeClient{count: 5, expiredCount: 2}
	s := newTestStore(t, f, withEviction(eviction.TTL, time.Hour, 3), func(c *Config) { c.Recorder = rec })

	require.NoError(t, s.Store(ctx, sampleEntry()))

	require.Len(t, f.deletes, 1, "two expired points cover the overflow, no victims needed")
	key, r := rangeOf(t, f.deletes[0].GetPoints().GetFilter())
	assert.Equal(t, fieldCreatedAt, key)
	assert.InDelta(t, float64(fixed.Add(-time.Hour).UnixMilli()), r.GetLte(), 0.5)
	assert.Empty(t, f.scrolls)
	assert.Equal(t, 2, rec.byReason[eviction.ReasonExpired])
}

// ---- поиск ----

func TestLookup_BuildsQuery(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f)
	vec := []float32{1, 0, 0, 0}

	_, hit, err := s.Lookup(ctx, vec, 0.75)

	require.NoError(t, err)
	assert.False(t, hit)
	require.Len(t, f.queries, 1)
	q := f.queries[0]
	assert.Equal(t, "semantic_cache", q.GetCollectionName())
	assert.InDelta(t, 0.75, q.GetScoreThreshold(), 1e-6)
	assert.Equal(t, uint64(1), q.GetLimit())
	assert.True(t, proto.Equal(qc.NewQueryDense(vec), q.GetQuery()))
	assert.True(t, proto.Equal(qc.NewWithPayload(true), q.GetWithPayload()))
	assert.Nil(t, q.GetFilter(), "FIFO has no TTL, so no filter")
	assert.True(t, f.lastDeadline, "operation must run with a timeout")
}

func TestLookup_WithTTL_SkipsExpired(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f, withEviction(eviction.Hybrid, time.Hour, 0))

	_, _, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)

	require.NoError(t, err)
	key, r := rangeOf(t, f.queries[0].GetFilter())
	assert.Equal(t, fieldCreatedAt, key)
	assert.InDelta(t, float64(fixed.Add(-time.Hour).UnixMilli()), r.GetGt(), 0.5)
}

func TestLookup_RoundTripAndTouch(t *testing.T) {
	f := &fakeClient{echo: true}
	s := newTestStore(t, f, withEviction(eviction.Hybrid, time.Hour, 0))
	want := sampleEntry()
	require.NoError(t, s.Store(ctx, want))

	match, hit, err := s.Lookup(ctx, want.Embedding, 0.75)

	require.NoError(t, err)
	require.True(t, hit)
	assert.InDelta(t, 0.95, match.Similarity, 1e-6)

	got := match.Entry
	assert.Equal(t, want.ID, got.ID)
	assert.Equal(t, want.Prompt, got.Prompt)
	assert.Equal(t, want.Model, got.Model)
	assert.Equal(t, want.Response, got.Response)
	assert.True(t, want.CreatedAt.Equal(got.CreatedAt))
	assert.Equal(t, int64(1), got.AccessCount, "hit increments the access counter")
	assert.True(t, fixed.Equal(got.LastAccessAt), "hit updates last access time")
	assert.Nil(t, got.Embedding, "vector is not fetched back from Qdrant")

	require.Len(t, f.payloads, 1, "hit must update access stats in Qdrant")
	upd := f.payloads[0]
	assert.False(t, upd.GetWait(), "stats update must not slow down the hit")
	assert.Equal(t, testUUID, upd.GetPointsSelector().GetPoints().GetIds()[0].GetUuid())
	assert.Equal(t, fixed.UnixMilli(), upd.GetPayload()[fieldLastAccessAt].GetIntegerValue())
	assert.Equal(t, int64(1), upd.GetPayload()[fieldAccessCount].GetIntegerValue())
	wantKey := eviction.HybridKey(want.CreatedAt, fixed, 1, time.Hour, eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5})
	assert.InDelta(t, wantKey, upd.GetPayload()[fieldEvictKey].GetDoubleValue(), 1e-6)
}

func TestLookup_TouchFailureStillReturnsHit(t *testing.T) {
	f := &fakeClient{echo: true, payloadErr: errors.New("timeout")}
	s := newTestStore(t, f)
	require.NoError(t, s.Store(ctx, sampleEntry()))

	_, hit, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)

	require.NoError(t, err)
	assert.True(t, hit)
}

func TestLookup_BrokenPayload(t *testing.T) {
	f := &fakeClient{queryResp: []*qc.ScoredPoint{{
		Id:      qc.NewIDUUID(testUUID),
		Score:   0.9,
		Payload: map[string]*qc.Value{fieldResponse: qc.NewValueString("{not json")},
	}}}
	s := newTestStore(t, f)

	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)

	require.Error(t, err)
	assert.False(t, hit)
	assert.Contains(t, err.Error(), testUUID)
}

func TestLookup_MissingResponse(t *testing.T) {
	f := &fakeClient{queryResp: []*qc.ScoredPoint{{Id: qc.NewIDUUID(testUUID), Score: 0.9}}}
	s := newTestStore(t, f)

	_, _, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "no response")
}

func TestLookup_WrapsClientError(t *testing.T) {
	cause := errors.New("unavailable")
	s := newTestStore(t, &fakeClient{queryErr: cause})

	_, hit, err := s.Lookup(ctx, []float32{1, 0, 0, 0}, 0.75)

	require.ErrorIs(t, err, cause)
	assert.False(t, hit)
}

// ---- TTL ----

func TestPurgeExpired_DeletesByFilter(t *testing.T) {
	rec := &recorder{}
	f := &fakeClient{expiredCount: 4}
	s := newTestStore(t, f, withEviction(eviction.TTL, 10*time.Minute, 0), func(c *Config) { c.Recorder = rec })

	n, err := s.PurgeExpired(ctx)

	require.NoError(t, err)
	assert.Equal(t, 4, n)
	require.Len(t, f.deletes, 1)
	key, r := rangeOf(t, f.deletes[0].GetPoints().GetFilter())
	assert.Equal(t, fieldCreatedAt, key)
	assert.InDelta(t, float64(fixed.Add(-10*time.Minute).UnixMilli()), r.GetLte(), 0.5)
	assert.Equal(t, 4, rec.byReason[eviction.ReasonExpired])
}

func TestPurgeExpired_NothingExpired(t *testing.T) {
	f := &fakeClient{expiredCount: 0}
	s := newTestStore(t, f, withEviction(eviction.TTL, time.Minute, 0))

	n, err := s.PurgeExpired(ctx)

	require.NoError(t, err)
	assert.Zero(t, n)
	assert.Empty(t, f.deletes)
}

func TestPurgeExpired_NoTTLPolicyIsNoop(t *testing.T) {
	f := &fakeClient{expiredCount: 7}
	s := newTestStore(t, f, withEviction(eviction.LRU, 0, 0))

	n, err := s.PurgeExpired(ctx)

	require.NoError(t, err)
	assert.Zero(t, n)
	assert.Empty(t, f.deletes)
}

// ---- служебные методы ----

func TestLen(t *testing.T) {
	s := newTestStore(t, &fakeClient{count: 42})
	n, err := s.Len(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(42), n)

	s = newTestStore(t, &fakeClient{})
	s.client.(*fakeClient).countErr = errors.New("boom")
	_, err = s.Len(ctx)
	require.Error(t, err)
}

func TestPing(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f)
	require.NoError(t, s.Ping(ctx))

	f.healthErr = errors.New("down")
	require.Error(t, s.Ping(ctx))
}

func TestClose(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f)
	require.NoError(t, s.Close())
	assert.True(t, f.closed)
}

// ---- фоновое обновление статистики обращений ----

func withTouchQueue(n int) func(*Config) {
	return func(c *Config) { c.TouchQueue = n }
}

func TestLookup_AsyncTouch_AppliedInBackground(t *testing.T) {
	f := &fakeClient{echo: true}
	s := newTestStore(t, f, withEviction(eviction.Hybrid, time.Hour, 0), withTouchQueue(16))
	defer s.Close()
	want := sampleEntry()
	require.NoError(t, s.Store(ctx, want))

	match, hit, err := s.Lookup(ctx, want.Embedding, 0.75)
	require.NoError(t, err)
	require.True(t, hit)
	assert.Equal(t, int64(1), match.Entry.AccessCount, "the caller sees the updated counter at once")
	assert.Empty(t, f.payloads, "no synchronous SetPayload on the hit path")

	require.NoError(t, s.Flush(ctx))
	f.batchMu.Lock()
	require.Len(t, f.batches, 1)
	assert.True(t, f.batches[0].GetWait(), "background updates wait for application so Flush is meaningful")
	assert.Equal(t, "semantic_cache", f.batches[0].GetCollectionName())
	f.batchMu.Unlock()

	ops := f.appliedTouches()
	require.Len(t, ops, 1)
	assert.Equal(t, testUUID, ops[0].GetPointsSelector().GetPoints().GetIds()[0].GetUuid())
	assert.Equal(t, fixed.UnixMilli(), ops[0].GetPayload()[fieldLastAccessAt].GetIntegerValue())
	assert.Equal(t, int64(1), ops[0].GetPayload()[fieldAccessCount].GetIntegerValue())
	wantKey := eviction.HybridKey(want.CreatedAt, fixed, 1, time.Hour, eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5})
	assert.InDelta(t, wantKey, ops[0].GetPayload()[fieldEvictKey].GetDoubleValue(), 1e-6)
}

func TestMergeTouches_CombinesHitsOnSameEntry(t *testing.T) {
	t0 := fixed
	entry := func(id string, count int64, at time.Time) touchOp {
		return touchOp{entry: model.CacheEntry{ID: id, CreatedAt: t0.Add(-time.Hour), LastAccessAt: at, AccessCount: count}}
	}
	ops := []touchOp{
		entry("a", 5, t0.Add(1*time.Second)), // прочитал 4
		entry("b", 1, t0.Add(2*time.Second)),
		entry("a", 5, t0.Add(4*time.Second)), // тоже прочитал 4: обновление выше ещё не применено
		{flushed: make(chan struct{})},
		entry("a", 6, t0.Add(3*time.Second)), // прочитал 5 (после предыдущего пакета)
	}

	got := mergeTouches(ops)

	require.Len(t, got, 2)
	assert.Equal(t, "a", got[0].ID, "order of first appearance is kept")
	assert.Equal(t, int64(5+3), got[0].AccessCount, "max value read (5) plus three hits")
	assert.True(t, t0.Add(4*time.Second).Equal(got[0].LastAccessAt), "latest access time wins")
	assert.Equal(t, "b", got[1].ID)
	assert.Equal(t, int64(1), got[1].AccessCount)
}

func TestTouch_DroppedWhenQueueIsFull(t *testing.T) {
	f := &fakeClient{echo: true, batchGate: make(chan struct{}), batchEntered: make(chan struct{}, 1)}
	s := newTestStore(t, f, withTouchQueue(2))
	require.NoError(t, s.Store(ctx, sampleEntry()))

	lookup := func() {
		t.Helper()
		_, hit, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)
		require.NoError(t, err)
		require.True(t, hit, "a full queue never blocks or fails the hit")
	}

	lookup()
	<-f.batchEntered // воркер забрал первое обновление и застрял в UpdateBatch
	for range 9 {
		lookup() // два обновления заполняют очередь, семь отбрасываются
	}
	assert.Equal(t, int64(7), s.TouchesDropped())

	close(f.batchGate)
	require.NoError(t, s.Close())

	// Фейк отдаёт запись со счётчиком 0, поэтому каждый пакет пишет число своих попаданий.
	var applied int64
	for _, op := range f.appliedTouches() {
		applied += op.GetPayload()[fieldAccessCount].GetIntegerValue()
	}
	assert.Equal(t, int64(3), applied, "every update is either applied or dropped")
}

func TestTouch_CloseAppliesQueuedUpdates(t *testing.T) {
	f := &fakeClient{echo: true, batchGate: make(chan struct{})}
	s := newTestStore(t, f, withTouchQueue(64))
	require.NoError(t, s.Store(ctx, sampleEntry()))

	const hits = 5
	for range hits {
		_, _, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)
		require.NoError(t, err)
	}
	closed := make(chan error, 1)
	go func() { closed <- s.Close() }()
	close(f.batchGate)
	require.NoError(t, <-closed)

	// Фейк всегда отдаёт исходную запись со счётчиком 0, поэтому каждый пакет пишет
	// число своих попаданий; в сумме — все попадания.
	var total int64
	for _, op := range f.appliedTouches() {
		total += op.GetPayload()[fieldAccessCount].GetIntegerValue()
	}
	assert.Equal(t, int64(hits), total, "every queued update is applied before the client closes")
	assert.True(t, f.closed)

	require.NoError(t, s.Flush(ctx), "Flush after Close has nothing to wait for")
	_, hit, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)
	require.NoError(t, err)
	assert.True(t, hit, "lookups after Close still work; their updates are discarded")
}

func TestFlush_RespectsContext(t *testing.T) {
	f := &fakeClient{echo: true, batchGate: make(chan struct{})}
	s := newTestStore(t, f, withTouchQueue(4))
	require.NoError(t, s.Store(ctx, sampleEntry()))
	_, _, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)
	require.NoError(t, err)

	short, cancel := context.WithTimeout(ctx, 20*time.Millisecond)
	defer cancel()
	require.ErrorIs(t, s.Flush(short), context.DeadlineExceeded)

	close(f.batchGate)
	require.NoError(t, s.Flush(ctx))
	require.NoError(t, s.Close())
}

func TestTouch_BatchErrorIsNotFatal(t *testing.T) {
	f := &fakeClient{echo: true, batchErr: errors.New("timeout")}
	s := newTestStore(t, f, withTouchQueue(4))
	require.NoError(t, s.Store(ctx, sampleEntry()))

	_, hit, err := s.Lookup(ctx, sampleEntry().Embedding, 0.75)
	require.NoError(t, err)
	assert.True(t, hit)
	require.NoError(t, s.Flush(ctx), "Flush completes even when the update failed")
	require.NoError(t, s.Close())
}

func TestNew_RejectsNegativeTouchQueue(t *testing.T) {
	_, err := newWithClient(ctx, &fakeClient{}, Config{Collection: "c", VectorSize: 4, TouchQueue: -1}, noopLogger{})
	require.Error(t, err)
}
