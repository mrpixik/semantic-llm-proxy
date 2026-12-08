package qdrant

import (
	"context"
	"errors"
	"testing"
	"time"

	qc "github.com/qdrant/go-client/qdrant"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"semantic-llm-proxy/internal/adapters/logger"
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

	upserts   []*qc.UpsertPoints
	upsertErr error

	queries   []*qc.QueryPoints
	queryResp []*qc.ScoredPoint
	queryErr  error
	echo      bool

	count    uint64
	countErr error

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

func (f *fakeClient) Count(context.Context, *qc.CountPoints) (uint64, error) {
	return f.count, f.countErr
}

func (f *fakeClient) Close() error {
	f.closed = true
	return nil
}

// ---- хелперы ----

const testUUID = "5c56c793-69f3-4fbf-87e6-c4bf54c28c26"

var ctx = context.Background()

func testConfig() Config {
	return Config{Collection: "semantic_cache", VectorSize: 4, Timeout: time.Second}
}

func collectionInfo(size uint64, distance qc.Distance) *qc.CollectionInfo {
	return &qc.CollectionInfo{
		Config: &qc.CollectionConfig{
			Params: &qc.CollectionParams{
				VectorsConfig: qc.NewVectorsConfig(&qc.VectorParams{Size: size, Distance: distance}),
			},
		},
	}
}

func newTestStore(t *testing.T, f *fakeClient) *Store {
	t.Helper()
	s, err := newWithClient(ctx, f, testConfig(), noopLogger{})
	require.NoError(t, err)
	return s
}

func sampleEntry() model.CacheEntry {
	created := time.UnixMilli(1_765_000_000_123)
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
		CreatedAt:    created,
		LastAccessAt: created,
		AccessCount:  0,
	}
}

// ---- подготовка коллекции ----

func TestNew_CreatesCollectionWhenMissing(t *testing.T) {
	f := &fakeClient{exists: false}
	newTestStore(t, f)

	require.NotNil(t, f.created, "collection must be created")
	assert.Equal(t, "semantic_cache", f.created.GetCollectionName())
	params := f.created.GetVectorsConfig().GetParams()
	assert.Equal(t, uint64(4), params.GetSize())
	assert.Equal(t, qc.Distance_Cosine, params.GetDistance())
}

func TestNew_UsesExistingCollection(t *testing.T) {
	f := &fakeClient{exists: true, info: collectionInfo(4, qc.Distance_Cosine)}
	newTestStore(t, f)

	assert.Nil(t, f.created, "existing collection must not be recreated")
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
	cfg := testConfig()
	cfg.Collection = ""
	_, err := newWithClient(ctx, &fakeClient{}, cfg, noopLogger{})
	require.Error(t, err)

	cfg = testConfig()
	cfg.VectorSize = 0
	_, err = newWithClient(ctx, &fakeClient{}, cfg, noopLogger{})
	require.Error(t, err)
}

// ---- запись ----

func TestStore_UpsertsPointWithPayload(t *testing.T) {
	f := &fakeClient{}
	s := newTestStore(t, f)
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
	assert.True(t, f.lastDeadline, "operation must run with a timeout")
}

func TestLookup_RoundTrip(t *testing.T) {
	f := &fakeClient{echo: true}
	s := newTestStore(t, f)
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
	assert.True(t, want.LastAccessAt.Equal(got.LastAccessAt))
	assert.Equal(t, want.AccessCount, got.AccessCount)
	assert.Nil(t, got.Embedding, "vector is not fetched back from Qdrant")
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
