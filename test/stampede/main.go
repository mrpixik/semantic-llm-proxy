// Command stampede проверяет поведение прокси при «лавине» одновременных запросов (cache stampede):
// посылает N запросов одновременно на пустой кэш и считает, сколько из них дошло до LLM.
//
// Каждый промах без защиты — отдельный вызов LLM и отдельная запись в кэше. С защитой
// (single-flight) до LLM доходит один запрос, остальные получают его ответ с заголовком
// X-Cache-Shared: true. Флаг -paraphrase посылает вместо одинаковых запросов разные
// формулировки одного вопроса: их объединяет только семантический уровень защиты.
//
// Использование (прокси запущен, кэш пуст):
//
//	go run ./test/stampede -n 16
//	go run ./test/stampede -n 16 -paraphrase
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"sort"
	"sync"
	"time"
)

type chatRequest struct {
	Model    string    `json:"model"`
	Messages []message `json:"messages"`
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// paraphrases — формулировки одного вопроса; попарное косинусное сходство их эмбеддингов
// (nomic-embed-text) не ниже 0,87, то есть выше порога кэша 0,75.
var paraphrases = []string{
	"Explain in two sentences what a semantic cache is.",
	"In two sentences, explain what a semantic cache is.",
	"What is a semantic cache? Answer in two sentences.",
	"Describe a semantic cache in two sentences.",
	"Briefly explain what semantic caching is, in two sentences.",
	"Give a two-sentence explanation of a semantic cache.",
	"What does a semantic cache do? Explain in two sentences.",
	"Can you explain in two sentences what a semantic cache is?",
	"Explain the concept of a semantic cache in two sentences.",
	"Tell me in two sentences what a semantic cache is.",
	"Two sentences: what is a semantic cache?",
	"Please explain, in two sentences, what a semantic cache is.",
	"Summarize what a semantic cache is in two sentences.",
	"What is meant by a semantic cache? Two sentences, please.",
	"Explain what semantic caches are in two sentences.",
	"In just two sentences, what is a semantic cache?",
}

type stats struct {
	Misses       int64  `json:"misses"`
	Hits         int64  `json:"hits"`
	Shared       int64  `json:"shared"`
	CacheEntries *int64 `json:"cache_entries"`
	Concurrency  struct {
		Peak         int64 `json:"peak_concurrency"`
		Singleflight struct {
			Exact    int64 `json:"exact"`
			Semantic int64 `json:"semantic"`
		} `json:"singleflight"`
	} `json:"concurrency"`
}

type result struct {
	prompt  string
	cache   string
	shared  bool
	entryID string
	status  int
	latency time.Duration
	err     error
}

func main() {
	baseURL := flag.String("url", "http://localhost:8080", "proxy base URL")
	model := flag.String("model", "llama3.2", "LLM model name to forward")
	prompt := flag.String("prompt", "Explain in two sentences what a semantic cache is.", "the prompt every request sends")
	n := flag.Int("n", 10, "number of simultaneous requests")
	paraphrase := flag.Bool("paraphrase", false, "send different wordings of one question instead of identical requests")
	flag.Parse()

	client := &http.Client{Timeout: 5 * time.Minute}
	before, err := fetchStats(client, *baseURL)
	if err != nil {
		fail(err)
	}

	results := make([]result, *n)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range *n {
		text := *prompt
		if *paraphrase {
			text = paraphrases[i%len(paraphrases)]
		}
		body, _ := json.Marshal(chatRequest{Model: *model, Messages: []message{{Role: "user", Content: text}}})
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start // все запросы стартуют одновременно
			results[i] = send(client, *baseURL, body)
			results[i].prompt = text
		}()
	}
	t0 := time.Now()
	close(start)
	wg.Wait()
	wall := time.Since(t0)

	after, err := fetchStats(client, *baseURL)
	if err != nil {
		fail(err)
	}
	report(*n, results, wall, before, after)
}

func send(client *http.Client, baseURL string, body []byte) result {
	t := time.Now()
	resp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return result{err: err, latency: time.Since(t)}
	}
	defer resp.Body.Close()
	return result{
		cache:   resp.Header.Get("X-Cache"),
		shared:  resp.Header.Get("X-Cache-Shared") == "true",
		entryID: resp.Header.Get("X-Cache-Entry-Id"),
		status:  resp.StatusCode,
		latency: time.Since(t),
	}
}

func report(n int, results []result, wall time.Duration, before, after stats) {
	sort.Slice(results, func(i, j int) bool { return results[i].latency < results[j].latency })

	var hits, ownMisses, shared, failed int
	entries := map[string]bool{}
	for i, r := range results {
		switch {
		case r.err != nil || r.status != http.StatusOK:
			failed++
			fmt.Printf("  [%2d] ERROR status=%d err=%v  %6d ms\n", i+1, r.status, r.err, r.latency.Milliseconds())
			continue
		case r.shared && r.cache == "miss":
			shared++ // ответ вычислил другой запрос
		case r.cache == "hit":
			hits++
		case r.cache == "miss":
			ownMisses++
		}
		if r.entryID != "" && r.cache == "miss" {
			entries[r.entryID] = true
		}
		tag := r.cache
		if r.shared {
			tag += "+shared"
		}
		fmt.Printf("  [%2d] %-11s %6d ms  entry=%s  %s\n", i+1, tag, r.latency.Milliseconds(), short(r.entryID), r.prompt)
	}

	lat := func(q float64) int64 {
		i := int(q*float64(len(results)-1) + 0.5)
		return results[i].latency.Milliseconds()
	}

	fmt.Println()
	fmt.Println("================ STAMPEDE REPORT ================")
	fmt.Printf(" Simultaneous requests:  %d\n", n)
	fmt.Printf(" LLM calls:              %d   (/stats misses: %d; with single-flight: 1)\n", ownMisses, after.Misses-before.Misses)
	fmt.Printf(" Shared answers:         %d   (followers: exact %d, semantic %d)\n", shared,
		after.Concurrency.Singleflight.Exact-before.Concurrency.Singleflight.Exact,
		after.Concurrency.Singleflight.Semantic-before.Concurrency.Singleflight.Semantic)
	fmt.Printf(" Served from cache:      %d\n", hits)
	fmt.Printf(" Failed:                 %d\n", failed)
	fmt.Printf(" Cache entries created:  %d distinct\n", len(entries))
	if before.CacheEntries != nil && after.CacheEntries != nil {
		fmt.Printf(" Cache size:             %d -> %d\n", *before.CacheEntries, *after.CacheEntries)
	}
	fmt.Printf(" Latency, ms:            min %d, median %d, max %d\n", lat(0), lat(0.5), lat(1))
	fmt.Printf(" Wall time:              %d ms\n", wall.Milliseconds())
	fmt.Printf(" Peak concurrency:       %d\n", after.Concurrency.Peak)
	fmt.Println("=================================================")
}

func fetchStats(client *http.Client, baseURL string) (stats, error) {
	resp, err := client.Get(baseURL + "/stats")
	if err != nil {
		return stats{}, err
	}
	defer resp.Body.Close()
	var s stats
	err = json.NewDecoder(resp.Body).Decode(&s)
	return s, err
}

func short(id string) string {
	if len(id) > 8 {
		return id[:8]
	}
	if id == "" {
		return "-"
	}
	return id
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "stampede:", err)
	os.Exit(1)
}
