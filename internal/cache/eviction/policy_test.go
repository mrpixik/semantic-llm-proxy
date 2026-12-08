package eviction_test

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/eviction"
)

var t0 = time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)

func at(sec float64) time.Time { return t0.Add(time.Duration(sec * float64(time.Second))) }

func mustNew(t *testing.T, cfg eviction.Config) eviction.Policy {
	t.Helper()
	p, err := eviction.New(cfg)
	require.NoError(t, err)
	return p
}

func victim(t *testing.T, p eviction.Policy) string {
	t.Helper()
	id, ok := p.Victim()
	require.True(t, ok, "victim expected")
	return id
}

// ---- конфигурация ----

func TestConfigValidate(t *testing.T) {
	tests := []struct {
		name    string
		cfg     eviction.Config
		wantErr bool
	}{
		{"fifo", eviction.Config{Policy: eviction.FIFO}, false},
		{"lru", eviction.Config{Policy: eviction.LRU}, false},
		{"ttl ok", eviction.Config{Policy: eviction.TTL, TTL: time.Hour}, false},
		{"ttl without ttl", eviction.Config{Policy: eviction.TTL}, true},
		{"hybrid ok", eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{LRU: 1}}, false},
		{"hybrid without ttl", eviction.Config{Policy: eviction.Hybrid, Weights: eviction.Weights{LRU: 1}}, true},
		{"hybrid zero weights", eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour}, true},
		{"hybrid negative weight", eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{LRU: 1, LFU: -1}}, true},
		{"unknown", eviction.Config{Policy: "random"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := eviction.New(tt.cfg)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestNames(t *testing.T) {
	assert.Equal(t, []string{"fifo", "lru", "ttl", "hybrid"}, eviction.Names())
	for _, name := range eviction.Names() {
		p := mustNew(t, eviction.Config{Policy: name, TTL: time.Hour, Weights: eviction.Weights{LRU: 1}})
		assert.Equal(t, name, p.Name())
	}
}

// ---- общее поведение для всех политик ----

func TestAllPolicies_EmptyAndRemove(t *testing.T) {
	for _, name := range eviction.Names() {
		t.Run(name, func(t *testing.T) {
			p := mustNew(t, eviction.Config{Policy: name, TTL: time.Hour, Weights: eviction.Weights{TTL: 1, LRU: 1, LFU: 1}})

			_, ok := p.Victim()
			assert.False(t, ok, "empty policy has no victim")

			p.Add("a", at(0))
			p.Add("b", at(1))
			assert.Equal(t, 2, p.Len())

			p.Remove("a")
			p.Remove("missing") // не паникует
			p.Touch("missing", at(2))
			assert.Equal(t, 1, p.Len())
			assert.Equal(t, "b", victim(t, p))

			p.Remove("b")
			_, ok = p.Victim()
			assert.False(t, ok)
			assert.Equal(t, 0, p.Len())
		})
	}
}

func TestAllPolicies_ReAddRegistersAgain(t *testing.T) {
	for _, name := range eviction.Names() {
		t.Run(name, func(t *testing.T) {
			p := mustNew(t, eviction.Config{Policy: name, TTL: time.Hour, Weights: eviction.Weights{TTL: 1}})
			p.Add("a", at(0))
			p.Add("b", at(1))
			p.Add("a", at(2)) // запись пересоздана: теперь она самая новая

			assert.Equal(t, 2, p.Len())
			assert.Equal(t, "b", victim(t, p))
		})
	}
}

// ---- FIFO ----

func TestFIFO_EvictsOldestIgnoringAccess(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.FIFO})
	p.Add("a", at(0))
	p.Add("b", at(1))
	p.Add("c", at(2))

	p.Touch("a", at(3))
	assert.Equal(t, "a", victim(t, p), "access must not protect an entry under FIFO")
	assert.Zero(t, p.TTL())
	assert.Empty(t, p.Expired(at(1e6)), "FIFO never expires entries")
}

// ---- LRU ----

func TestLRU_EvictsLeastRecentlyUsed(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.LRU})
	p.Add("a", at(0))
	p.Add("b", at(1))
	p.Add("c", at(2))
	assert.Equal(t, "a", victim(t, p))

	p.Touch("a", at(3)) // a стала самой свежей
	assert.Equal(t, "b", victim(t, p))

	p.Touch("b", at(4))
	assert.Equal(t, "c", victim(t, p))

	p.Remove("c")
	assert.Equal(t, "a", victim(t, p))
	assert.Empty(t, p.Expired(at(1e6)), "LRU never expires entries")
}

// ---- TTL ----

func TestTTL_ExpiresByCreationTime(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.TTL, TTL: 15 * time.Second})
	p.Add("a", at(0))
	p.Add("b", at(10))
	p.Add("c", at(20))

	assert.Equal(t, 15*time.Second, p.TTL())
	assert.Empty(t, p.Expired(at(14.9)))
	assert.Equal(t, []string{"a"}, p.Expired(at(15)), "entry expires exactly at created+TTL")
	assert.Equal(t, []string{"a", "b"}, p.Expired(at(30)))

	p.Touch("a", at(29)) // обращение не продлевает жизнь
	assert.Equal(t, []string{"a", "b"}, p.Expired(at(30)))
	assert.Equal(t, "a", victim(t, p), "on overflow TTL evicts the entry that expires first")
}

// ---- Hybrid ----

func TestHybrid_OnlyLRUWeight_BehavesLikeLRU(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{LRU: 1}})
	p.Add("a", at(0))
	p.Add("b", at(1))
	p.Add("c", at(2))
	p.Touch("a", at(3))

	assert.Equal(t, "b", victim(t, p))
}

func TestHybrid_OnlyTTLWeight_BehavesLikeFIFO(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{TTL: 1}})
	p.Add("a", at(0))
	p.Add("b", at(1))
	p.Touch("a", at(2))

	assert.Equal(t, "a", victim(t, p))
}

func TestHybrid_OnlyLFUWeight_EvictsLeastFrequent(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: time.Hour, Weights: eviction.Weights{LFU: 1}})
	p.Add("a", at(0))
	p.Add("b", at(1))
	p.Add("c", at(2))
	p.Touch("a", at(3))
	p.Touch("a", at(4))
	p.Touch("c", at(5))

	assert.Equal(t, "b", victim(t, p), "b has no hits")
	p.Remove("b")
	assert.Equal(t, "c", victim(t, p), "c has 1 hit, a has 2")
}

func TestHybrid_FrequentOldEntrySurvivesYoungUnusedOne(t *testing.T) {
	// Популярная старая запись против новой, к которой ещё не обращались.
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: 100 * time.Second, Weights: eviction.Weights{TTL: 0.25, LRU: 0.25, LFU: 0.5}})
	p.Add("popular", at(0))
	for i := 1; i <= 9; i++ {
		p.Touch("popular", at(float64(i*5)))
	}
	p.Add("fresh", at(50))

	// S(popular) = 0.25·50/100 + 0.25·5/100 + 0.5/10 = 0.1875; S(fresh) = 0.5/1 = 0.5
	assert.Equal(t, "fresh", victim(t, p))
}

func TestHybrid_ExpiresByCreationTime(t *testing.T) {
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: 10 * time.Second, Weights: eviction.Weights{LRU: 1}})
	p.Add("a", at(0))
	p.Add("b", at(5))
	p.Touch("a", at(9))

	assert.Equal(t, []string{"a"}, p.Expired(at(10)), "a hit does not extend TTL")
	assert.Equal(t, []string{"a", "b"}, p.Expired(at(15)))
}

func TestHybridKey_DiffersFromScoreByCommonTerm(t *testing.T) {
	w := eviction.Weights{TTL: 0.3, LRU: 0.5, LFU: 0.2}
	ttl := time.Hour
	now := at(5000)
	entries := []struct {
		created, last time.Time
		hits          int64
	}{
		{at(0), at(100), 3},
		{at(1000), at(4000), 0},
		{at(2500), at(2600), 12},
	}

	common := (w.TTL + w.LRU) * float64(now.UnixNano()) / 1e9 / ttl.Seconds()
	for _, e := range entries {
		score := eviction.HybridScore(e.created, e.last, e.hits, now, ttl, w)
		key := eviction.HybridKey(e.created, e.last, e.hits, ttl, w)
		assert.InDelta(t, common, score-key, 1e-6, "S − K must be the same for every entry")
	}
}

type liveEntry struct {
	id            string
	created, last time.Time
	hits          int64
}

// TestHybrid_MatchesBruteForce сверяет выбор жертвы кучей с полным перебором оценок
// на случайной (но воспроизводимой) последовательности операций.
func TestHybrid_MatchesBruteForce(t *testing.T) {
	w := eviction.Weights{TTL: 0.3, LRU: 0.4, LFU: 0.3}
	ttl := 600 * time.Second
	p := mustNew(t, eviction.Config{Policy: eviction.Hybrid, TTL: ttl, Weights: w})

	var live []*liveEntry
	rng := rand.New(rand.NewPCG(1, 2))
	now := t0
	nextID := 0

	for step := 0; step < 5000; step++ {
		now = now.Add(time.Duration(1+rng.IntN(5000)) * time.Millisecond)
		switch op := rng.IntN(10); {
		case op < 4 || len(live) == 0: // добавить
			e := &liveEntry{id: strconv.Itoa(nextID), created: now, last: now}
			nextID++
			p.Add(e.id, now)
			live = append(live, e)
		case op < 8: // попадание в случайную запись
			e := live[rng.IntN(len(live))]
			p.Touch(e.id, now)
			e.hits++
			e.last = now
		default: // удалить случайную запись
			i := rng.IntN(len(live))
			p.Remove(live[i].id)
			live[i] = live[len(live)-1]
			live = live[:len(live)-1]
		}

		require.Equal(t, len(live), p.Len())
		if len(live) == 0 {
			continue
		}

		best := math.Inf(-1)
		scores := make(map[string]float64, len(live))
		for _, e := range live {
			s := eviction.HybridScore(e.created, e.last, e.hits, now, ttl, w)
			scores[e.id] = s
			best = math.Max(best, s)
		}
		got := victim(t, p)
		require.Contains(t, scores, got, "step %d: victim must be a live entry", step)
		require.InDelta(t, best, scores[got], 1e-6, "step %d: victim %s is not the max-score entry", step, got)
	}
}
