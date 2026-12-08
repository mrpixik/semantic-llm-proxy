// Command evictsim — трассовая симуляция стратегий вытеснения на синтетических нагрузках.
//
// Модель. Каждый запрос относится к одному «намерению» — смысловому кластеру перефразировок.
// Попадание — если запись этого намерения есть в кэше и не истекла. Сходство эмбеддингов
// не моделируется: перефразировки одного намерения считаются совпадающими, разных — нет.
// Так сравниваются именно стратегии вытеснения, без влияния порога сходства.
//
// Время. Запросы идут с частотой 1 запрос/с, поэтому TTL в секундах — это окно в запросах.
// Симулятор использует те же политики, что и прокси (internal/cache/eviction).
//
// Нагрузки:
//   - zipf  — стабильная популярность: намерения выбираются по закону Ципфа;
//   - drift — популярность смещается: каждые drift-period запросов «горячий» набор
//     сдвигается на drift-shift намерений (тренды, сезонность);
//   - scan  — к ципфовскому потоку подмешаны разовые запросы, которые больше не повторятся.
//
// Использование:
//
//	go run ./cmd/evictsim -out docs/eviction
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"semantic-llm-proxy/internal/cache/eviction"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

var workloads = []string{"zipf", "drift", "scan"}

type params struct {
	requests          int
	intents           int
	zipfS             float64
	driftPeriod       int
	driftShift        int
	scanShare         float64
	seed              uint64
	warmup            float64 // доля первых запросов, не входящих в метрики
	ttl               time.Duration
	baseCapacity      int
	capacities        []int
	ttls              []time.Duration
	weightSettings    []setting // режимы, по которым подбираются веса гибридной политики
	minIntentRequests int       // для индекса справедливости учитываются намерения с не меньшим числом запросов
}

// setting — сочетание TTL и ёмкости.
type setting struct {
	ttl      time.Duration
	capacity int
}

func (s setting) String() string {
	return fmt.Sprintf("%s_c%d", strings.TrimSuffix(strings.TrimSuffix(s.ttl.String(), "0s"), "0m"), s.capacity)
}

// result — метрики одного прогона (после прогрева).
type result struct {
	workload   string
	policy     string
	capacity   int
	ttl        time.Duration
	weights    eviction.Weights
	requests   int
	hits       int
	compulsory int // первый запрос намерения
	evicted    int // запись была, но её вытеснили
	expired    int // запись была, но истёк TTL
	occupancy  float64
	jain       float64
	meanAgeSec float64
	maxAgeSec  float64
}

func (r result) hitRate() float64     { return ratio(r.hits, r.requests) }
func (r result) utilization() float64 { return r.occupancy / float64(r.capacity) }

func main() {
	var p params
	out := flag.String("out", "docs/eviction", "directory for CSV results")
	flag.IntVar(&p.requests, "requests", 200_000, "requests per trace")
	flag.IntVar(&p.intents, "intents", 10_000, "number of distinct intents (Zipf support)")
	flag.Float64Var(&p.zipfS, "zipf-s", 0.9, "Zipf exponent")
	flag.IntVar(&p.driftPeriod, "drift-period", 20_000, "drift: requests between popularity shifts")
	flag.IntVar(&p.driftShift, "drift-shift", 1_000, "drift: how many intents the hot set moves by")
	flag.Float64Var(&p.scanShare, "scan-share", 0.3, "scan: share of one-off requests")
	seed := flag.Uint64("seed", 1, "random seed")
	flag.Float64Var(&p.warmup, "warmup", 0.1, "share of first requests excluded from metrics")
	ttl := flag.Duration("ttl", time.Hour, "TTL for ttl and hybrid policies")
	flag.IntVar(&p.baseCapacity, "capacity", 1_000, "capacity for the weight and TTL sweeps")
	caps := flag.String("capacities", "100,250,500,1000,2000,4000", "capacities for the capacity sweep")
	ttls := flag.String("ttls", "10m,30m,1h,2h,4h,8h", "TTLs for the TTL sweep")
	wset := flag.String("weight-settings", "1h:250,1h:1000,4h:1000,8h:1000", "TTL:capacity settings for choosing hybrid weights")
	flag.IntVar(&p.minIntentRequests, "min-intent-requests", 10, "fairness: min requests per intent")
	flag.Parse()

	p.seed = *seed
	p.ttl = *ttl
	var err error
	if p.capacities, err = parseInts(*caps); err != nil {
		fail(err)
	}
	if p.ttls, err = parseDurations(*ttls); err != nil {
		fail(err)
	}
	if p.weightSettings, err = parseSettings(*wset); err != nil {
		fail(err)
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail(err)
	}

	start := time.Now()
	traces := make(map[string][]int, len(workloads))
	for _, w := range workloads {
		traces[w] = makeTrace(w, p)
	}

	// 1. Подбор весов гибридной политики: максимум средней доли попаданий
	//    по всем нагрузкам и нескольким сочетаниям TTL и ёмкости, чтобы веса не были
	//    подогнаны под один режим.
	grid := weightGrid(4)
	var jobs []job
	for _, s := range p.weightSettings {
		for _, w := range workloads {
			for _, wt := range grid {
				jobs = append(jobs, job{w, eviction.Config{Policy: eviction.Hybrid, TTL: s.ttl, Weights: wt}, s.capacity})
			}
		}
	}
	weightRuns := runAll(jobs, traces, p)
	best, weightRows := pickWeights(grid, p.weightSettings, weightRuns)
	fmt.Printf("best hybrid weights: ttl=%.2f lru=%.2f lfu=%.2f\n", best.TTL, best.LRU, best.LFU)

	// 2. Доля попаданий в зависимости от ёмкости.
	jobs = jobs[:0]
	for _, w := range workloads {
		for _, c := range p.capacities {
			for _, name := range eviction.Names() {
				jobs = append(jobs, job{w, policyConfig(name, p.ttl, best), c})
			}
		}
	}
	capRuns := runAll(jobs, traces, p)

	// 3. Доля попаданий в зависимости от TTL (для ttl и hybrid) на базовой ёмкости.
	jobs = jobs[:0]
	for _, w := range workloads {
		for _, d := range p.ttls {
			for _, name := range []string{eviction.TTL, eviction.Hybrid} {
				jobs = append(jobs, job{w, policyConfig(name, d, best), p.baseCapacity})
			}
		}
	}
	ttlRuns := runAll(jobs, traces, p)

	writeAll(*out, p, capRuns, ttlRuns, weightRows)
	writeAnalytic(*out, p, capRuns)
	fmt.Printf("done in %s, results in %s\n", time.Since(start).Round(time.Millisecond), *out)
}

type job struct {
	workload string
	cfg      eviction.Config
	capacity int
}

func policyConfig(name string, ttl time.Duration, w eviction.Weights) eviction.Config {
	cfg := eviction.Config{Policy: name}
	if name == eviction.TTL || name == eviction.Hybrid {
		cfg.TTL = ttl
	}
	if name == eviction.Hybrid {
		cfg.Weights = w
	}
	return cfg
}

// runAll выполняет прогоны параллельно; порядок результатов совпадает с порядком jobs.
func runAll(jobs []job, traces map[string][]int, p params) []result {
	results := make([]result, len(jobs))
	sem := make(chan struct{}, runtime.NumCPU())
	var wg sync.WaitGroup
	for i, j := range jobs {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			results[i] = simulate(j.workload, traces[j.workload], j.cfg, j.capacity, p)
		}()
	}
	wg.Wait()
	return results
}

// ---- нагрузки ----

// zipf — выборка ранга 0..n-1 с вероятностью ∝ 1/(rank+1)^s через обратную функцию распределения.
// В отличие от rand.Zipf, допускает s ≤ 1 — типичный диапазон для потоков пользовательских запросов.
type zipf struct{ cdf []float64 }

func newZipf(n int, s float64) *zipf {
	cdf := make([]float64, n)
	sum := 0.0
	for k := 1; k <= n; k++ {
		sum += 1 / math.Pow(float64(k), s)
		cdf[k-1] = sum
	}
	for i := range cdf {
		cdf[i] /= sum
	}
	return &zipf{cdf: cdf}
}

func (z *zipf) sample(r *rand.Rand) int {
	i := sort.SearchFloat64s(z.cdf, r.Float64())
	if i >= len(z.cdf) {
		i = len(z.cdf) - 1
	}
	return i
}

func makeTrace(name string, p params) []int {
	h := fnv.New64a()
	_, _ = h.Write([]byte(name))
	r := rand.New(rand.NewPCG(p.seed, h.Sum64()))
	z := newZipf(p.intents, p.zipfS)

	trace := make([]int, p.requests)
	oneOff := p.intents // разовые намерения получают номера за пределами ципфовского диапазона
	for i := range trace {
		rank := z.sample(r)
		switch name {
		case "zipf":
			trace[i] = rank
		case "drift":
			trace[i] = (rank + p.driftShift*(i/p.driftPeriod)) % p.intents
		case "scan":
			if r.Float64() < p.scanShare {
				trace[i] = oneOff
				oneOff++
			} else {
				trace[i] = rank
			}
		default:
			panic("unknown workload " + name)
		}
	}
	return trace
}

// ---- симуляция ----

const (
	lostEvicted = 1
	lostExpired = 2
)

func simulate(workload string, trace []int, cfg eviction.Config, capacity int, p params) result {
	pol, err := eviction.New(cfg)
	if err != nil {
		panic(err)
	}

	cached := make(map[int]time.Time, capacity) // намерение → время создания записи
	lost := make(map[int]uint8)                 // почему пропала прошлая запись намерения
	seen := make(map[int]bool)
	reqs := make(map[int]int)
	hits := make(map[int]int)

	res := result{workload: workload, policy: cfg.Policy, capacity: capacity, ttl: cfg.TTL, weights: cfg.Weights}
	warm := int(float64(len(trace)) * p.warmup)
	var ageSum float64

	for i, intent := range trace {
		now := epoch.Add(time.Duration(i) * time.Second)
		measured := i >= warm

		for _, id := range pol.Expired(now) {
			x := mustAtoi(id)
			delete(cached, x)
			pol.Remove(id)
			lost[x] = lostExpired
		}

		id := strconv.Itoa(intent)
		if measured {
			res.requests++
			reqs[intent]++
		}

		if created, ok := cached[intent]; ok {
			pol.Touch(id, now)
			if measured {
				res.hits++
				hits[intent]++
				age := now.Sub(created).Seconds()
				ageSum += age
				res.maxAgeSec = math.Max(res.maxAgeSec, age)
			}
		} else {
			if measured {
				switch {
				case !seen[intent]:
					res.compulsory++
				case lost[intent] == lostExpired:
					res.expired++
				default:
					res.evicted++
				}
			}
			seen[intent] = true

			for len(cached) >= capacity {
				v, ok := pol.Victim()
				if !ok {
					break
				}
				x := mustAtoi(v)
				delete(cached, x)
				pol.Remove(v)
				lost[x] = lostEvicted
			}
			cached[intent] = now
			pol.Add(id, now)
		}

		if measured {
			res.occupancy += float64(len(cached))
		}
	}

	if res.requests > 0 {
		res.occupancy /= float64(res.requests)
	}
	if res.hits > 0 {
		res.meanAgeSec = ageSum / float64(res.hits)
	}
	res.jain = jainIndex(reqs, hits, p.minIntentRequests)
	return res
}

// jainIndex — индекс справедливости Джайна по долям попаданий отдельных намерений:
// J = (Σx)² / (n·Σx²), J ∈ [1/n, 1]. 1 — все намерения обслуживаются кэшем одинаково,
// 1/n — выигрывает одно намерение. Учитываются намерения с числом запросов ≥ minReq.
func jainIndex(reqs, hits map[int]int, minReq int) float64 {
	var sum, sumSq float64
	n := 0
	for intent, r := range reqs {
		if r < minReq {
			continue
		}
		x := float64(hits[intent]) / float64(r)
		sum += x
		sumSq += x * x
		n++
	}
	if n == 0 || sumSq == 0 {
		return 0
	}
	return sum * sum / (float64(n) * sumSq)
}

// ---- подбор весов ----

// weightGrid — веса (TTL, LRU, LFU) на симплексе с шагом 1/steps, без нулевого набора.
func weightGrid(steps int) []eviction.Weights {
	var grid []eviction.Weights
	for t := 0; t <= steps; t++ {
		for l := 0; l <= steps-t; l++ {
			f := steps - t - l
			grid = append(grid, eviction.Weights{
				TTL: float64(t) / float64(steps),
				LRU: float64(l) / float64(steps),
				LFU: float64(f) / float64(steps),
			})
		}
	}
	return grid
}

type weightRow struct {
	w     eviction.Weights
	rates map[setting]float64 // средняя по нагрузкам доля попаданий в каждом режиме
	mean  float64             // среднее по режимам
}

// pickWeights выбирает веса с максимальной средней долей попаданий по всем нагрузкам и режимам.
func pickWeights(grid []eviction.Weights, settings []setting, runs []result) (eviction.Weights, []weightRow) {
	rows := make([]weightRow, len(grid))
	for i, w := range grid {
		rows[i] = weightRow{w: w, rates: map[setting]float64{}}
	}
	for _, r := range runs {
		for i := range rows {
			if rows[i].w == r.weights {
				rows[i].rates[setting{r.ttl, r.capacity}] += r.hitRate() / float64(len(workloads))
			}
		}
	}
	best := 0
	for i := range rows {
		for _, s := range settings {
			rows[i].mean += rows[i].rates[s]
		}
		rows[i].mean /= float64(len(settings))
		if rows[i].mean > rows[best].mean {
			best = i
		}
	}
	return rows[best].w, rows
}

// ---- вывод ----

func writeAll(dir string, p params, capRuns, ttlRuns []result, weightRows []weightRow) {
	// Длинная таблица со всеми метриками.
	all := [][]string{{"sweep", "workload", "policy", "capacity", "ttl_min", "w_ttl", "w_lru", "w_lfu",
		"hit_rate", "compulsory_rate", "eviction_miss_rate", "expiry_miss_rate",
		"utilization", "jain", "mean_hit_age_min", "max_hit_age_min"}}
	add := func(sweep string, rs []result) {
		for _, r := range rs {
			all = append(all, []string{sweep, r.workload, r.policy, strconv.Itoa(r.capacity),
				f(r.ttl.Minutes(), 0), f(r.weights.TTL, 2), f(r.weights.LRU, 2), f(r.weights.LFU, 2),
				f(100*r.hitRate(), 2), f(100*ratio(r.compulsory, r.requests), 2),
				f(100*ratio(r.evicted, r.requests), 2), f(100*ratio(r.expired, r.requests), 2),
				f(100*r.utilization(), 1), f(r.jain, 3), f(r.meanAgeSec/60, 1), f(r.maxAgeSec/60, 1)})
		}
	}
	add("capacity", capRuns)
	add("ttl", ttlRuns)
	writeCSV(filepath.Join(dir, "results.csv"), all)

	// Широкие таблицы для pgfplots: доля попаданий (%) от ёмкости, по нагрузкам.
	for _, w := range workloads {
		rows := [][]string{append([]string{"capacity"}, eviction.Names()...)}
		for _, c := range p.capacities {
			row := []string{strconv.Itoa(c)}
			for _, name := range eviction.Names() {
				row = append(row, f(100*find(capRuns, w, name, c, 0).hitRate(), 2))
			}
			rows = append(rows, row)
		}
		writeCSV(filepath.Join(dir, "capacity_"+w+".csv"), rows)
	}

	// Доля попаданий (%) от TTL на базовой ёмкости; fifo и lru от TTL не зависят.
	for _, w := range workloads {
		rows := [][]string{{"ttl_min", "ttl", "hybrid", "lru", "fifo"}}
		lruRate := find(capRuns, w, eviction.LRU, p.baseCapacity, 0).hitRate()
		fifoRate := find(capRuns, w, eviction.FIFO, p.baseCapacity, 0).hitRate()
		for _, d := range p.ttls {
			rows = append(rows, []string{f(d.Minutes(), 0),
				f(100*find(ttlRuns, w, eviction.TTL, p.baseCapacity, d).hitRate(), 2),
				f(100*find(ttlRuns, w, eviction.Hybrid, p.baseCapacity, d).hitRate(), 2),
				f(100*lruRate, 2), f(100*fifoRate, 2)})
		}
		writeCSV(filepath.Join(dir, "ttl_"+w+".csv"), rows)
	}

	// Подбор весов гибридной политики: средняя по нагрузкам доля попаданий (%) в каждом режиме.
	header := []string{"w_ttl", "w_lru", "w_lfu"}
	for _, s := range p.weightSettings {
		header = append(header, s.String())
	}
	wrows := [][]string{append(header, "mean")}
	sort.SliceStable(weightRows, func(i, j int) bool { return weightRows[i].mean > weightRows[j].mean })
	for _, r := range weightRows {
		row := []string{f(r.w.TTL, 2), f(r.w.LRU, 2), f(r.w.LFU, 2)}
		for _, s := range p.weightSettings {
			row = append(row, f(100*r.rates[s], 2))
		}
		wrows = append(wrows, append(row, f(100*r.mean, 2)))
	}
	writeCSV(filepath.Join(dir, "hybrid_weights.csv"), wrows)

	// Сводка при базовой ёмкости — для таблицы в отчёте.
	sum := [][]string{{"workload", "policy", "hit_rate", "compulsory_rate", "eviction_miss_rate",
		"expiry_miss_rate", "utilization", "jain", "mean_hit_age_min", "max_hit_age_min"}}
	for _, w := range workloads {
		for _, name := range eviction.Names() {
			r := find(capRuns, w, name, p.baseCapacity, 0)
			sum = append(sum, []string{w, name, f(100*r.hitRate(), 2), f(100*ratio(r.compulsory, r.requests), 2),
				f(100*ratio(r.evicted, r.requests), 2), f(100*ratio(r.expired, r.requests), 2),
				f(100*r.utilization(), 1), f(r.jain, 3), f(r.meanAgeSec/60, 1), f(r.maxAgeSec/60, 1)})
		}
	}
	writeCSV(filepath.Join(dir, fmt.Sprintf("summary_c%d.csv", p.baseCapacity)), sum)

	writeSummaryTeX(filepath.Join(dir, "tab_summary.tex"), p, capRuns)
}

// writeSummaryTeX пишет таблицу для отчёта (booktabs) со сводкой при базовой ёмкости.
func writeSummaryTeX(path string, p params, capRuns []result) {
	names := map[string]string{eviction.FIFO: "FIFO", eviction.LRU: "LRU", eviction.TTL: "TTL", eviction.Hybrid: "Hybrid"}
	tex := func(v float64, prec int) string { return strings.Replace(f(v, prec), ".", "{,}", 1) }

	var b strings.Builder
	b.WriteString("% Сгенерировано cmd/evictsim, не править вручную.\n")
	fmt.Fprintf(&b, "%% Ёмкость %d записей, TTL %.0f мин, %d запросов на нагрузку, первые %.0f%% — прогрев.\n",
		p.baseCapacity, p.ttl.Minutes(), p.requests, 100*p.warmup)
	b.WriteString("\\begin{tabular}{llrrrrrr}\n\\toprule\n")
	b.WriteString(" & & & \\multicolumn{3}{c}{\\textbf{Промахи, \\%}} & & \\\\\n")
	b.WriteString("\\cmidrule(lr){4-6}\n")
	b.WriteString("\\textbf{Нагрузка} & \\textbf{Политика} & \\textbf{Попадания, \\%} & первичные & вытеснение & TTL & $J$ & \\textbf{Возраст, мин} \\\\\n")
	b.WriteString("\\midrule\n")
	for wi, w := range workloads {
		if wi > 0 {
			b.WriteString("\\midrule\n")
		}
		for i, name := range eviction.Names() {
			r := find(capRuns, w, name, p.baseCapacity, 0)
			label := ""
			if i == 0 {
				label = "\\texttt{" + w + "}"
			}
			fmt.Fprintf(&b, "%s & %s & %s & %s & %s & %s & %s & %s / %s \\\\\n", label, names[name],
				tex(100*r.hitRate(), 1), tex(100*ratio(r.compulsory, r.requests), 1),
				tex(100*ratio(r.evicted, r.requests), 1), tex(100*ratio(r.expired, r.requests), 1),
				tex(r.jain, 2), tex(r.meanAgeSec/60, 0), tex(r.maxAgeSec/60, 0))
		}
	}
	b.WriteString("\\bottomrule\n\\end{tabular}\n")

	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		fail(err)
	}
}

// find ищет прогон; ttl = 0 — любой TTL (для capacity-прогонов он фиксирован).
func find(rs []result, workload, policy string, capacity int, ttl time.Duration) result {
	for _, r := range rs {
		if r.workload == workload && r.policy == policy && r.capacity == capacity && (ttl == 0 || r.ttl == ttl) {
			return r
		}
	}
	panic(fmt.Sprintf("no run for %s/%s/%d/%s", workload, policy, capacity, ttl))
}

func writeCSV(path string, rows [][]string) {
	file, err := os.Create(path)
	if err != nil {
		fail(err)
	}
	defer file.Close()
	w := csv.NewWriter(file)
	if err := w.WriteAll(rows); err != nil {
		fail(err)
	}
}

// ---- мелочи ----

func ratio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}

func f(v float64, prec int) string { return strconv.FormatFloat(v, 'f', prec, 64) }

func mustAtoi(s string) int {
	n, err := strconv.Atoi(s)
	if err != nil {
		panic(err)
	}
	return n
}

func parseInts(s string) ([]int, error) {
	var out []int
	for _, part := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("bad capacity %q", part)
		}
		out = append(out, n)
	}
	return out, nil
}

func parseDurations(s string) ([]time.Duration, error) {
	var out []time.Duration
	for _, part := range strings.Split(s, ",") {
		d, err := time.ParseDuration(strings.TrimSpace(part))
		if err != nil || d <= 0 {
			return nil, fmt.Errorf("bad TTL %q", part)
		}
		out = append(out, d)
	}
	return out, nil
}

func parseSettings(s string) ([]setting, error) {
	var out []setting
	for _, part := range strings.Split(s, ",") {
		ttlStr, capStr, ok := strings.Cut(strings.TrimSpace(part), ":")
		if !ok {
			return nil, fmt.Errorf("bad setting %q, want TTL:capacity", part)
		}
		d, err := time.ParseDuration(ttlStr)
		if err != nil || d <= 0 {
			return nil, fmt.Errorf("bad TTL in setting %q", part)
		}
		c, err := strconv.Atoi(capStr)
		if err != nil || c <= 0 {
			return nil, fmt.Errorf("bad capacity in setting %q", part)
		}
		out = append(out, setting{ttl: d, capacity: c})
	}
	return out, nil
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "evictsim:", err)
	os.Exit(1)
}
