// Command load — нагрузочный тест прокси: много одновременных соединений или заданная
// интенсивность запросов; считает пропускную способность и задержки.
//
// Режимы:
//
//   - замкнутый цикл (по умолчанию): -c клиентов шлют запросы друг за другом в течение -d;
//     показывает предельную пропускную способность прокси;
//   - фиксированная интенсивность: -rate запросов в секунду, не больше -c одновременно;
//     задержка отсчитывается от запланированного момента отправки, поэтому очередь
//     перед перегруженным прокси тоже попадает в замер.
//
// Набор запросов — тексты из test/smoke/queries.json, каждый в нескольких обёртках
// («Quick question: ...»). Обёртки дают разные тексты (одинаковые запросы объединил бы
// single-flight) с эмбеддингами, близкими к исходному (косинус не ниже 0,9). Перед замером
// каждый текст отправляется один раз (-warmup), поэтому под нагрузкой прокси отвечает
// из кэша: измеряется путь попадания — эмбеддинг, поиск, ответ. Промахи упираются в LLM
// (Ollama отвечает последовательно, около 1,5 с на запрос) и пропускную способность
// прокси не характеризуют.
//
// Флаг -unique задаёт долю запросов с новым текстом: к тексту дописывается номер запроса
// (« (ref N)»). Такой текст ещё не встречался кэшу эмбеддингов, и модель вычисляет его эмбеддинг,
// но по смыслу он совпадает с исходным и попадает в семантический кэш. Чтобы это выполнялось,
// прогрев отправляет и по одному помеченному варианту каждого текста, а новые тексты строятся
// только из тех, чей помеченный вариант нашёл запись с запасом по сходству (не ниже 0,85)
// или сам стал записью: иначе другой номер мог бы увести текст за порог, и запрос ушёл бы в LLM.
//
// Использование (прокси запущен):
//
//	go run ./test/load -c 100 -d 30s
//	go run ./test/load -c 100 -rate 100 -d 60s
//	go run ./test/load -c 100 -d 30s -unique 0.3
//	go run ./test/load -c 100 -d 30s -label all-on -out results.jsonl
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// templates — обёртки, из которых получаются разные тексты с близким смыслом.
var templates = []string{
	"%s",
	"Quick question: %s",
	"Please answer briefly. %s",
	"I was wondering: %s",
	"Could you tell me this: %s",
	"Help me out here. %s",
}

type queriesFile struct {
	Clusters []struct {
		Topic   string   `json:"topic"`
		Queries []string `json:"queries"`
	} `json:"clusters"`
}

type chatRequest struct {
	Model    string    `json:"model"`
	Messages []message `json:"messages"`
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// stats — поля /stats, которые нужны отчёту.
type stats struct {
	Hits        int64 `json:"hits"`
	Misses      int64 `json:"misses"`
	Shared      int64 `json:"shared"`
	Concurrency struct {
		Peak         int64 `json:"peak_concurrency"`
		Singleflight struct {
			Exact    int64 `json:"exact"`
			Semantic int64 `json:"semantic"`
		} `json:"singleflight"`
		EmbeddingBatches  int64   `json:"embedding_batches"`
		EmbeddingAvgBatch float64 `json:"embedding_avg_batch_size"`
	} `json:"concurrency"`
	EmbeddingCache struct {
		Hits   int64 `json:"hits"`
		Misses int64 `json:"misses"`
	} `json:"embedding_cache"`
	CacheType string `json:"cache_type"`
}

type sample struct {
	latency    time.Duration
	status     int
	cache      string
	shared     bool
	similarity float64 // X-Cache-Similarity
	err        error
}

// Summary — результат прогона; с флагом -out дописывается строкой JSON в файл.
type Summary struct {
	Label       string  `json:"label"`
	CacheType   string  `json:"cache_type"`
	Mode        string  `json:"mode"`
	Clients     int     `json:"clients"`
	Rate        float64 `json:"rate,omitempty"`
	Unique      float64 `json:"unique,omitempty"`
	DurationSec float64 `json:"duration_s"`
	Requests    int     `json:"requests"`
	Errors      int     `json:"errors"`
	RPS         float64 `json:"rps"`
	P50Ms       float64 `json:"p50_ms"`
	P95Ms       float64 `json:"p95_ms"`
	P99Ms       float64 `json:"p99_ms"`
	MaxMs       float64 `json:"max_ms"`
	Hits        int     `json:"hits"`
	Misses      int     `json:"misses"`
	Shared      int     `json:"shared"`

	// Разница счётчиков /stats за время замера.
	FollowersExact    int64   `json:"followers_exact"`
	FollowersSemantic int64   `json:"followers_semantic"`
	EmbeddingBatches  int64   `json:"embedding_batches"`
	AvgBatch          float64 `json:"avg_batch"`
	PeakConcurrency   int64   `json:"peak_concurrency"`
	// Кэш эмбеддингов за время замера: доля текстов, которые не пришлось вычислять моделью.
	EmbeddingCacheHitRate float64 `json:"embedding_cache_hit_rate"`
}

func main() {
	baseURL := flag.String("url", "http://localhost:8080", "proxy base URL")
	model := flag.String("model", "llama3.2", "LLM model name to forward")
	queriesPath := flag.String("queries", "test/smoke/queries.json", "path to queries.json")
	clients := flag.Int("c", 100, "concurrent clients (connections)")
	duration := flag.Duration("d", 30*time.Second, "measurement duration")
	rate := flag.Float64("rate", 0, "requests per second; 0 — closed loop, each client sends back to back")
	variants := flag.Int("variants", len(templates), "wrappers per query, 1.."+fmt.Sprint(len(templates)))
	warmup := flag.Bool("warmup", true, "send every text once before measuring, so that the load hits the cache")
	unique := flag.Float64("unique", 0, "share of requests with a new text (a numbered tag is appended), 0..1")
	label := flag.String("label", "", "name of the proxy configuration, for the results file")
	out := flag.String("out", "", "append the summary as a JSON line to this file")
	flag.Parse()

	texts, err := loadTexts(*queriesPath, *variants)
	if err != nil {
		fail(err)
	}

	client := &http.Client{
		Timeout: 3 * time.Minute,
		Transport: &http.Transport{
			MaxIdleConns:        *clients + 10,
			MaxIdleConnsPerHost: *clients + 10,
			MaxConnsPerHost:     *clients,
		},
	}
	body := func(text string) []byte {
		b, _ := json.Marshal(chatRequest{Model: *model, Messages: []message{{Role: "user", Content: text}}})
		return b
	}
	bodies := make([][]byte, len(texts))
	for i, t := range texts {
		bodies[i] = body(t)
	}

	// taggable — тексты, из которых можно строить новые: по умолчанию все.
	taggable := make([]int, len(texts))
	for i := range taggable {
		taggable[i] = i
	}

	if *warmup {
		warmBodies := bodies
		if *unique > 0 {
			for _, t := range texts {
				warmBodies = append(warmBodies, body(tagged(t, 0)))
			}
		}
		t0 := time.Now()
		res := warm(client, *baseURL, warmBodies)
		hits := 0
		for _, r := range res {
			if r.hit {
				hits++
			}
		}
		fmt.Printf("warmup: %d texts in %s (hit %d, miss %d)\n", len(warmBodies), time.Since(t0).Round(time.Millisecond), hits, len(res)-hits)

		if *unique > 0 {
			taggable = taggable[:0]
			for i := range texts {
				if probe := res[len(texts)+i]; !probe.hit || probe.similarity >= taggedMargin {
					taggable = append(taggable, i)
				}
			}
			fmt.Printf("new texts are built from %d of %d texts\n", len(taggable), len(texts))
		}
	}
	if len(taggable) == 0 {
		fail(fmt.Errorf("no text can be tagged safely"))
	}

	// next выбирает тело следующего запроса: случайный текст набора, а с вероятностью unique —
	// новый текст: подходящий текст набора с новым номером.
	var seq atomic.Int64
	next := func(rng *rand.Rand) []byte {
		if *unique > 0 && rng.Float64() < *unique {
			i := taggable[rng.IntN(len(taggable))]
			return body(tagged(texts[i], seq.Add(1)))
		}
		return bodies[rng.IntN(len(texts))]
	}

	before, err := fetchStats(client, *baseURL)
	if err != nil {
		fail(err)
	}

	var samples []sample
	var elapsed time.Duration
	mode := "closed"
	if *rate > 0 {
		mode = "rate"
		samples, elapsed = runRate(client, *baseURL, next, *clients, *rate, *duration)
	} else {
		samples, elapsed = runClosed(client, *baseURL, next, *clients, *duration)
	}

	after, err := fetchStats(client, *baseURL)
	if err != nil {
		fail(err)
	}

	sum := summarize(samples, elapsed, before, after)
	sum.Label, sum.CacheType, sum.Mode, sum.Clients, sum.Rate, sum.Unique = *label, after.CacheType, mode, *clients, *rate, *unique
	printSummary(sum)

	if *out != "" {
		if err := appendJSON(*out, sum); err != nil {
			fail(err)
		}
	}
}

// taggedMargin — сходство помеченного варианта с найденной записью, при котором другой
// номер не уведёт текст за порог кэша (0,75).
const taggedMargin = 0.85

// tagged — текст с номером запроса: новый для кэша эмбеддингов, тот же по смыслу.
// Метка в конце сдвигает эмбеддинг меньше всего (косинус с исходным текстом не ниже 0,86).
func tagged(text string, n int64) string {
	return fmt.Sprintf("%s (ref %d)", text, n)
}

func loadTexts(path string, variants int) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read queries: %w", err)
	}
	var qf queriesFile
	if err := json.Unmarshal(raw, &qf); err != nil {
		return nil, fmt.Errorf("parse queries: %w", err)
	}
	variants = min(max(variants, 1), len(templates))

	// Сначала все исходные тексты, затем обёртки: при прогреве обёртки находят в кэше
	// уже сохранённые исходные тексты, и до LLM доходит меньше запросов.
	var texts []string
	for _, tpl := range templates[:variants] {
		for _, c := range qf.Clusters {
			for _, q := range c.Queries {
				texts = append(texts, fmt.Sprintf(tpl, q))
			}
		}
	}
	if len(texts) == 0 {
		return nil, fmt.Errorf("no queries in %s", path)
	}
	return texts, nil
}

// warmResult — исход прогревочного запроса: попадание и сходство с найденной записью.
type warmResult struct {
	hit        bool
	similarity float64
}

// warm отправляет каждый текст по одному разу и по очереди: промахи идут в LLM, который
// всё равно отвечает последовательно, а при параллельном прогреве без single-flight
// одинаковые по смыслу тексты промахнулись бы одновременно и дошли до LLM каждый.
func warm(client *http.Client, baseURL string, bodies [][]byte) []warmResult {
	res := make([]warmResult, len(bodies))
	for i, b := range bodies {
		s := send(client, baseURL, b)
		res[i] = warmResult{hit: s.cache == "hit", similarity: s.similarity}
	}
	return res
}

// runClosed — замкнутый цикл: каждый клиент отправляет следующий запрос сразу после ответа.
func runClosed(client *http.Client, baseURL string, next func(*rand.Rand) []byte, clients int, d time.Duration) ([]sample, time.Duration) {
	results := make([][]sample, clients)
	start := time.Now()
	deadline := start.Add(d)
	var wg sync.WaitGroup
	for i := range clients {
		wg.Go(func() {
			rng := rand.New(rand.NewPCG(uint64(i), uint64(start.UnixNano())))
			for time.Now().Before(deadline) {
				results[i] = append(results[i], send(client, baseURL, next(rng)))
			}
		})
	}
	wg.Wait()
	return slices.Concat(results...), time.Since(start)
}

// runRate — фиксированная интенсивность: запросы планируются через равные промежутки,
// задержка отсчитывается от запланированного момента.
func runRate(client *http.Client, baseURL string, next func(*rand.Rand) []byte, clients int, rate float64, d time.Duration) ([]sample, time.Duration) {
	total := int(rate * d.Seconds())
	interval := time.Duration(float64(time.Second) / rate)
	type job struct {
		at   time.Time
		body []byte
	}
	jobs := make(chan job, total)
	results := make([][]sample, clients)

	start := time.Now()
	var wg sync.WaitGroup
	for i := range clients {
		wg.Go(func() {
			for j := range jobs {
				if wait := time.Until(j.at); wait > 0 {
					time.Sleep(wait)
				}
				s := send(client, baseURL, j.body)
				s.latency = time.Since(j.at)
				results[i] = append(results[i], s)
			}
		})
	}
	rng := rand.New(rand.NewPCG(1, uint64(start.UnixNano())))
	for k := range total {
		jobs <- job{at: start.Add(time.Duration(k) * interval), body: next(rng)}
	}
	close(jobs)
	wg.Wait()
	return slices.Concat(results...), time.Since(start)
}

func send(client *http.Client, baseURL string, body []byte) sample {
	t := time.Now()
	resp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return sample{latency: time.Since(t), err: err}
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	sim, _ := strconv.ParseFloat(resp.Header.Get("X-Cache-Similarity"), 64)
	return sample{
		latency:    time.Since(t),
		status:     resp.StatusCode,
		cache:      resp.Header.Get("X-Cache"),
		shared:     resp.Header.Get("X-Cache-Shared") == "true",
		similarity: sim,
	}
}

func summarize(samples []sample, elapsed time.Duration, before, after stats) Summary {
	s := Summary{DurationSec: elapsed.Seconds()}
	var lat []float64
	for _, x := range samples {
		if x.err != nil || x.status != http.StatusOK {
			s.Errors++
			continue
		}
		s.Requests++
		lat = append(lat, float64(x.latency.Microseconds())/1000)
		switch {
		case x.cache == "hit":
			s.Hits++
		case x.shared:
			s.Shared++
		default:
			s.Misses++
		}
	}
	slices.Sort(lat)
	s.RPS = float64(s.Requests) / elapsed.Seconds()
	s.P50Ms, s.P95Ms, s.P99Ms = percentile(lat, 50), percentile(lat, 95), percentile(lat, 99)
	if len(lat) > 0 {
		s.MaxMs = lat[len(lat)-1]
	}

	s.FollowersExact = after.Concurrency.Singleflight.Exact - before.Concurrency.Singleflight.Exact
	s.FollowersSemantic = after.Concurrency.Singleflight.Semantic - before.Concurrency.Singleflight.Semantic
	s.EmbeddingBatches = after.Concurrency.EmbeddingBatches - before.Concurrency.EmbeddingBatches
	if s.EmbeddingBatches > 0 {
		// Средний пакет за замер: тексты = средний размер × число пакетов.
		texts := after.Concurrency.EmbeddingAvgBatch*float64(after.Concurrency.EmbeddingBatches) -
			before.Concurrency.EmbeddingAvgBatch*float64(before.Concurrency.EmbeddingBatches)
		s.AvgBatch = math.Round(texts/float64(s.EmbeddingBatches)*100) / 100
	}
	s.PeakConcurrency = after.Concurrency.Peak

	ecHits := after.EmbeddingCache.Hits - before.EmbeddingCache.Hits
	ecMisses := after.EmbeddingCache.Misses - before.EmbeddingCache.Misses
	if ecHits+ecMisses > 0 {
		s.EmbeddingCacheHitRate = math.Round(float64(ecHits)/float64(ecHits+ecMisses)*1000) / 1000
	}
	return s
}

// percentile — p-й процентиль (nearest-rank) отсортированной выборки.
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	return sorted[min(max(i, 0), len(sorted)-1)]
}

func printSummary(s Summary) {
	fmt.Println()
	fmt.Println("================== LOAD REPORT ==================")
	if s.Label != "" {
		fmt.Printf(" Configuration:     %s (%s cache)\n", s.Label, s.CacheType)
	}
	if s.Mode == "rate" {
		fmt.Printf(" Mode:              fixed rate %.0f req/s, up to %d in flight\n", s.Rate, s.Clients)
	} else {
		fmt.Printf(" Mode:              closed loop, %d clients\n", s.Clients)
	}
	if s.Unique > 0 {
		fmt.Printf(" New texts:         %.0f %% of requests\n", s.Unique*100)
	}
	fmt.Printf(" Duration:          %.1f s\n", s.DurationSec)
	fmt.Printf(" Requests:          %d ok, %d errors\n", s.Requests, s.Errors)
	fmt.Printf(" Throughput:        %.1f req/s\n", s.RPS)
	fmt.Printf(" Latency, ms:       p50 %.1f, p95 %.1f, p99 %.1f, max %.1f\n", s.P50Ms, s.P95Ms, s.P99Ms, s.MaxMs)
	fmt.Printf(" Cache:             hit %d, miss %d, shared %d\n", s.Hits, s.Misses, s.Shared)
	fmt.Printf(" Single-flight:     exact %d, semantic %d followers\n", s.FollowersExact, s.FollowersSemantic)
	fmt.Printf(" Embedding cache:   %.1f %% hits\n", s.EmbeddingCacheHitRate*100)
	fmt.Printf(" Embedding batches: %d, %.2f texts on average\n", s.EmbeddingBatches, s.AvgBatch)
	fmt.Printf(" Peak concurrency:  %d (since proxy start)\n", s.PeakConcurrency)
	fmt.Println("=================================================")
}

func fetchStats(client *http.Client, baseURL string) (stats, error) {
	resp, err := client.Get(baseURL + "/stats")
	if err != nil {
		return stats{}, fmt.Errorf("GET /stats: %w", err)
	}
	defer resp.Body.Close()
	var s stats
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return stats{}, fmt.Errorf("decode /stats: %w", err)
	}
	return s, nil
}

func appendJSON(path string, s Summary) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	return json.NewEncoder(f).Encode(s)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "load:", err)
	os.Exit(1)
}
