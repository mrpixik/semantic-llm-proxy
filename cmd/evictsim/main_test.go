package main

import (
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"semantic-llm-proxy/internal/cache/eviction"
)

func testParams() params {
	return params{requests: 1000, intents: 100, zipfS: 0.9, driftPeriod: 100, driftShift: 10,
		scanShare: 0.3, seed: 1, minIntentRequests: 1}
}

func TestSimulate_LRUBeatsFIFOOnRepeatedHotKey(t *testing.T) {
	// a b a c a d a e ...: «a» нужна постоянно, остальные — разовые. Ёмкость 2.
	var trace []int
	for i := 1; i <= 50; i++ {
		trace = append(trace, 0, i)
	}
	p := testParams()

	lru := simulate("t", trace, eviction.Config{Policy: eviction.LRU}, 2, p)
	fifo := simulate("t", trace, eviction.Config{Policy: eviction.FIFO}, 2, p)

	assert.Equal(t, 49, lru.hits, "LRU keeps the hot key: every request for it after the first is a hit")
	assert.Less(t, fifo.hits, lru.hits, "FIFO evicts the hot key as it ages")
	assert.Equal(t, 1+50, lru.compulsory, "first request of every intent is a compulsory miss")
}

func TestSimulate_TTLExpiresEntries(t *testing.T) {
	trace := []int{0, 0, 0, 0, 0} // запрос раз в секунду, TTL 2 с
	p := testParams()

	r := simulate("t", trace, eviction.Config{Policy: eviction.TTL, TTL: 2 * time.Second}, 10, p)

	// t=0 miss (compulsory), t=1 hit, t=2 истекла → miss (expired), t=3 hit, t=4 miss (expired)
	assert.Equal(t, 2, r.hits)
	assert.Equal(t, 1, r.compulsory)
	assert.Equal(t, 2, r.expired)
	assert.InDelta(t, 1.0, r.maxAgeSec, 1e-9, "a hit is never older than TTL")
}

func TestSimulate_MissBreakdownAddsUp(t *testing.T) {
	p := testParams()
	trace := makeTrace("scan", p)
	for _, name := range eviction.Names() {
		r := simulate("scan", trace, policyConfig(name, time.Minute, eviction.Weights{LRU: 1}), 20, p)
		assert.Equal(t, r.requests, r.hits+r.compulsory+r.evicted+r.expired, name)
		assert.LessOrEqual(t, r.utilization(), 1.0, name)
	}
}

func TestMakeTrace_DeterministicAndShaped(t *testing.T) {
	p := testParams()
	for _, w := range workloads {
		a, b := makeTrace(w, p), makeTrace(w, p)
		require.Equal(t, a, b, "%s trace must be reproducible", w)
	}

	// В scan разовые намерения имеют номера ≥ intents и не повторяются.
	scan := makeTrace("scan", p)
	seen := map[int]bool{}
	oneOffs := 0
	for _, x := range scan {
		if x >= p.intents {
			assert.False(t, seen[x], "one-off intent repeated")
			seen[x] = true
			oneOffs++
		}
	}
	assert.InDelta(t, 0.3, float64(oneOffs)/float64(len(scan)), 0.06)
}

func TestZipf_FavoursLowRanks(t *testing.T) {
	p := testParams()
	trace := makeTrace("zipf", p)
	counts := make([]int, p.intents)
	for _, x := range trace {
		counts[x]++
	}
	assert.Greater(t, counts[0], counts[50], "rank 0 must be far more popular than rank 50")
}

func TestJainIndex(t *testing.T) {
	reqs := map[int]int{1: 10, 2: 10}
	assert.InDelta(t, 1.0, jainIndex(reqs, map[int]int{1: 5, 2: 5}, 1), 1e-9, "equal service → 1")
	assert.InDelta(t, 0.5, jainIndex(reqs, map[int]int{1: 10, 2: 0}, 1), 1e-9, "one intent takes all → 1/n")
	assert.Equal(t, 0.0, jainIndex(reqs, map[int]int{}, 1), "no hits at all → 0")
	assert.False(t, math.IsNaN(jainIndex(map[int]int{}, map[int]int{}, 1)))
}

// При равной популярности N намерений и ёмкости C любая из формул даёт ровно C/N:
// симметрия заставляет каждое намерение находиться в кэше с вероятностью C/N.
func TestCharacteristicTime_UniformPopularityGivesCOverN(t *testing.T) {
	const n, c = 1000, 250
	rates := make([]float64, n)
	for i := range rates {
		rates[i] = 1.0 / n
	}
	pop := popularity{rates: rates}

	for name, h := range map[string]func(l, t float64) float64{"lru": lruHit, "fifo": fifoHit} {
		tc := characteristicTime(pop, c, h)
		assert.InDelta(t, float64(c)/n, hitRatio(pop, tc, h), 1e-9, name)
	}
}

func TestCharacteristicTime_OneOffsShrinkTheCache(t *testing.T) {
	pop := popularity{rates: []float64{0.5, 0.2}}
	withScans := popularity{rates: []float64{0.5, 0.2}, oneOff: 0.3}

	assert.Less(t, characteristicTime(withScans, 1.5, lruHit), characteristicTime(pop, 1.5, lruHit),
		"one-off requests take space, so entries stay in the cache for less time")
	assert.True(t, math.IsInf(characteristicTime(pop, 3, lruHit), 1), "capacity above the number of intents never evicts")
}

func TestWeightGrid(t *testing.T) {
	grid := weightGrid(4)
	assert.Len(t, grid, 15)
	for _, w := range grid {
		assert.InDelta(t, 1.0, w.TTL+w.LRU+w.LFU, 1e-9)
	}
}
