// Command stampede проверяет поведение прокси при «лавине» одинаковых запросов (cache stampede):
// посылает N одинаковых запросов одновременно и считает, сколько из них дошло до LLM.
//
// Каждый промах — отдельный вызов LLM и отдельная запись в кэше. Без защиты при пустом кэше
// промахиваются все N запросов; с защитой (single-flight) до LLM должен дойти один,
// а остальные — получить его ответ.
//
// Использование (прокси запущен, кэш пуст):
//
//	go run ./test/stampede -n 10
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

type stats struct {
	Misses       int64  `json:"misses"`
	Hits         int64  `json:"hits"`
	CacheEntries *int64 `json:"cache_entries"`
}

type result struct {
	cache   string
	entryID string
	status  int
	latency time.Duration
	err     error
}

func main() {
	baseURL := flag.String("url", "http://localhost:8080", "proxy base URL")
	model := flag.String("model", "llama3.2", "LLM model name to forward")
	prompt := flag.String("prompt", "Explain in two sentences what a semantic cache is.", "the prompt every request sends")
	n := flag.Int("n", 10, "number of simultaneous identical requests")
	flag.Parse()

	client := &http.Client{Timeout: 5 * time.Minute}
	before, err := fetchStats(client, *baseURL)
	if err != nil {
		fail(err)
	}

	body, _ := json.Marshal(chatRequest{Model: *model, Messages: []message{{Role: "user", Content: *prompt}}})
	results := make([]result, *n)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range *n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start // все запросы стартуют одновременно
			results[i] = send(client, *baseURL, body)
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
		entryID: resp.Header.Get("X-Cache-Entry-Id"),
		status:  resp.StatusCode,
		latency: time.Since(t),
	}
}

func report(n int, results []result, wall time.Duration, before, after stats) {
	sort.Slice(results, func(i, j int) bool { return results[i].latency < results[j].latency })

	var hits, misses, failed int
	entries := map[string]bool{}
	for i, r := range results {
		switch {
		case r.err != nil || r.status != http.StatusOK:
			failed++
			fmt.Printf("  [%2d] ERROR status=%d err=%v  %6d ms\n", i+1, r.status, r.err, r.latency.Milliseconds())
			continue
		case r.cache == "hit":
			hits++
		case r.cache == "miss":
			misses++
			if r.entryID != "" {
				entries[r.entryID] = true
			}
		}
		fmt.Printf("  [%2d] X-Cache:%-4s %6d ms  entry=%s\n", i+1, r.cache, r.latency.Milliseconds(), short(r.entryID))
	}

	lat := func(q float64) int64 {
		i := int(q*float64(len(results)-1) + 0.5)
		return results[i].latency.Milliseconds()
	}

	fmt.Println()
	fmt.Println("================ STAMPEDE REPORT ================")
	fmt.Printf(" Simultaneous requests:  %d\n", n)
	fmt.Printf(" LLM calls (misses):     %d   (with single-flight: 1)\n", misses)
	fmt.Printf(" Served from cache:      %d\n", hits)
	fmt.Printf(" Failed:                 %d\n", failed)
	fmt.Printf(" Cache entries created:  %d distinct\n", len(entries))
	if before.CacheEntries != nil && after.CacheEntries != nil {
		fmt.Printf(" Cache size:             %d -> %d\n", *before.CacheEntries, *after.CacheEntries)
	}
	fmt.Printf(" Latency, ms:            min %d, median %d, max %d\n", lat(0), lat(0.5), lat(1))
	fmt.Printf(" Wall time:              %d ms\n", wall.Milliseconds())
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
