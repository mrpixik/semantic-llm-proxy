package memory_test

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"

	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/domain/model"
)

// BenchmarkLookup — стоимость линейного поиска (полного перебора) в in-memory кэше
// при размерности эмбеддингов 768, как у nomic-embed-text. Порог высокий, поэтому
// попаданий нет и измеряется чистый перебор всех записей.
func BenchmarkLookup(b *testing.B) {
	const dim = 768
	rng := rand.New(rand.NewPCG(1, 2))
	randomUnit := func() []float32 {
		v := make([]float32, dim)
		var norm float64
		for i := range v {
			x := rng.NormFloat64()
			v[i] = float32(x)
			norm += x * x
		}
		inv := float32(1 / math.Sqrt(norm))
		for i := range v {
			v[i] *= inv
		}
		return v
	}

	for _, n := range []int{1_000, 10_000, 100_000} {
		b.Run("n="+strconv.Itoa(n), func(b *testing.B) {
			s := memory.NewStore(n)
			for i := range n {
				_ = s.Store(ctx, model.CacheEntry{ID: strconv.Itoa(i), Embedding: randomUnit()})
			}
			query := randomUnit()

			b.ResetTimer()
			for b.Loop() {
				_, _, _ = s.Lookup(ctx, query, 0.99)
			}
		})
	}
}
