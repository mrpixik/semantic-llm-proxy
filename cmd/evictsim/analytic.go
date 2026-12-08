package main

import (
	"math"
	"path/filepath"
	"strconv"

	"semantic-llm-proxy/internal/cache/eviction"
)

// Аналитические приближения доли попаданий через характеристическое время кэша
// (Che et al., 2002; Fricker, Robert, Roberts, 2012; Martina, Garetto, Leonardi, 2014).
//
// Модель независимых обращений: намерение k запрашивается пуассоновским потоком
// интенсивности λ_k. Кэш ёмкости C описывается одним числом t_C — временем,
// которое запись проводит в кэше без обращений к ней:
//
//	LRU:  h_k = 1 − exp(−λ_k·t_C),        Σ_k (1 − exp(−λ_k·t_C)) = C;
//	FIFO: h_k = λ_k·t_C / (1 + λ_k·t_C),  Σ_k λ_k·t_C / (1 + λ_k·t_C) = C;
//	TTL:  h_k = λ_k·T / (1 + λ_k·T)       — та же форма, что у FIFO, с t_C = T.
//
// Политика ttl в прокси — это FIFO с истечением через T, поэтому запись живёт
// min(T, t_C^FIFO), и доля попаданий равна FIFO-формуле с этим временем.
// Разовые запросы нагрузки scan занимают место, но не дают попаданий:
// по формуле Литтла их вклад в заполненность — r·t_C, где r — их интенсивность.

// popularity — интенсивности популярных намерений и разовых запросов (в запросах/с).
type popularity struct {
	rates  []float64
	oneOff float64
}

// workloadPopularity строит модель для стационарных нагрузок; drift нестационарна и не моделируется.
func workloadPopularity(name string, p params) (popularity, bool) {
	z := newZipf(p.intents, p.zipfS)
	pmf := make([]float64, len(z.cdf))
	prev := 0.0
	for i, c := range z.cdf {
		pmf[i] = c - prev
		prev = c
	}
	switch name {
	case "zipf":
		return popularity{rates: pmf}, true // 1 запрос/с
	case "scan":
		popular := 1 - p.scanShare
		rates := make([]float64, len(pmf))
		for i, v := range pmf {
			rates[i] = popular * v
		}
		return popularity{rates: rates, oneOff: p.scanShare}, true
	default:
		return popularity{}, false
	}
}

func lruHit(l, t float64) float64  { return 1 - math.Exp(-l*t) }
func fifoHit(l, t float64) float64 { return l * t / (1 + l*t) }

// characteristicTime решает Σ_k h(λ_k, t) + oneOff·t = C бисекцией (левая часть растёт по t).
func characteristicTime(pop popularity, capacity float64, h func(l, t float64) float64) float64 {
	occupancy := func(t float64) float64 {
		s := pop.oneOff * t
		for _, l := range pop.rates {
			s += h(l, t)
		}
		return s
	}
	lo, hi := 0.0, 1.0
	for occupancy(hi) < capacity {
		hi *= 2
		if hi > 1e15 {
			return math.Inf(1) // кэш вмещает всё
		}
	}
	for range 200 {
		mid := (lo + hi) / 2
		if occupancy(mid) < capacity {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// hitRatio — доля попаданий среди всех запросов (Σ λ_k = 1 − oneOff, полная интенсивность — 1).
func hitRatio(pop popularity, t float64, h func(l, t float64) float64) float64 {
	s := 0.0
	for _, l := range pop.rates {
		s += l * h(l, t)
	}
	return s
}

// writeAnalytic сравнивает приближения с симуляцией: analytic.csv.
func writeAnalytic(dir string, p params, capRuns []result) {
	rows := [][]string{{"workload", "capacity", "policy", "char_time_s", "approx_hit_rate", "sim_hit_rate", "abs_error_pp"}}
	ttl := p.ttl.Seconds()
	for _, w := range workloads {
		pop, ok := workloadPopularity(w, p)
		if !ok {
			continue
		}
		for _, c := range p.capacities {
			tLRU := characteristicTime(pop, float64(c), lruHit)
			tFIFO := characteristicTime(pop, float64(c), fifoHit)
			tTTL := math.Min(ttl, tFIFO)
			for _, m := range []struct {
				policy string
				t      float64
				h      func(l, t float64) float64
			}{
				{eviction.LRU, tLRU, lruHit},
				{eviction.FIFO, tFIFO, fifoHit},
				{eviction.TTL, tTTL, fifoHit},
			} {
				approx := 100 * hitRatio(pop, m.t, m.h)
				sim := 100 * find(capRuns, w, m.policy, c, 0).hitRate()
				rows = append(rows, []string{w, strconv.Itoa(c), m.policy, f(m.t, 0), f(approx, 2), f(sim, 2), f(math.Abs(approx-sim), 2)})
			}
		}
	}
	writeCSV(filepath.Join(dir, "analytic.csv"), rows)
}
