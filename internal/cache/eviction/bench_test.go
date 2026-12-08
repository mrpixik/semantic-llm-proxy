package eviction_test

import (
	"strconv"
	"testing"
	"time"

	"semantic-llm-proxy/internal/cache/eviction"
)

// BenchmarkSteadyState — заполненный кэш на n записей: каждая итерация — попадание
// в существующую запись и вставка новой с вытеснением жертвы (Touch + Victim + Remove + Add).
// Так выглядит нагрузка на политику в установившемся режиме.
func BenchmarkSteadyState(b *testing.B) {
	for _, n := range []int{1_000, 10_000, 100_000} {
		for _, name := range eviction.Names() {
			b.Run(name+"/n="+strconv.Itoa(n), func(b *testing.B) {
				p, err := eviction.New(eviction.Config{
					Policy:  name,
					TTL:     time.Hour,
					Weights: eviction.Weights{TTL: 0.25, LRU: 0.5, LFU: 0.25},
				})
				if err != nil {
					b.Fatal(err)
				}
				now := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
				ids := make([]string, n)
				for i := range n {
					ids[i] = strconv.Itoa(i)
					p.Add(ids[i], now)
					now = now.Add(time.Millisecond)
				}
				next := n

				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					now = now.Add(time.Millisecond)
					p.Touch(ids[(i*7919)%n], now)

					victim, _ := p.Victim()
					p.Remove(victim)
					id := strconv.Itoa(next)
					next++
					p.Add(id, now)
					ids[(i*104729)%n] = id
				}
			})
		}
	}
}
