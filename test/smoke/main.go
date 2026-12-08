// Smoke-бенчмарк семантического кэша.
// Запускает набор семантически кластеризованных запросов через прокси
// и распечатывает агрегированную статистику hit rate / latency из /stats.
//
// Использование:
//  1. Запустить прокси: `go run ./cmd`
//  2. Прогнать бенч:    `go run ./test/smoke`
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"time"
)

type queriesFile struct {
	Clusters []cluster `json:"clusters"`
}

type cluster struct {
	Topic   string   `json:"topic"`
	Queries []string `json:"queries"`
}

type chatRequest struct {
	Model    string    `json:"model"`
	Messages []message `json:"messages"`
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type latencyStats struct {
	Count int     `json:"count"`
	P50Ms float64 `json:"p50_ms"`
	P95Ms float64 `json:"p95_ms"`
	P99Ms float64 `json:"p99_ms"`
}

type snapshot struct {
	Requests    int64        `json:"requests"`
	Hits        int64        `json:"hits"`
	Misses      int64        `json:"misses"`
	HitRate     float64      `json:"hit_rate"`
	HitLatency  latencyStats `json:"hit_latency"`
	MissLatency latencyStats `json:"miss_latency"`
}

type clusterStat struct {
	topic             string
	total, hits, miss int
}

func main() {
	baseURL := flag.String("url", "http://localhost:8080", "proxy base URL")
	model := flag.String("model", "llama3.2", "LLM model name to forward")
	queriesPath := flag.String("queries", "test/smoke/queries.json", "path to queries.json")
	flag.Parse()

	raw, err := os.ReadFile(*queriesPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read queries: %v\n", err)
		os.Exit(1)
	}
	var qf queriesFile
	if err := json.Unmarshal(raw, &qf); err != nil {
		fmt.Fprintf(os.Stderr, "parse queries: %v\n", err)
		os.Exit(1)
	}

	client := &http.Client{Timeout: 5 * time.Minute}
	total := 0
	clusterStats := make([]clusterStat, 0, len(qf.Clusters))

	for _, c := range qf.Clusters {
		fmt.Printf("\n=== cluster: %s ===\n", c.Topic)
		cs := clusterStat{topic: c.Topic}
		for i, q := range c.Queries {
			total++
			cs.total++
			start := time.Now()
			cacheStatus, err := sendChat(client, *baseURL, *model, q)
			dur := time.Since(start)
			if err != nil {
				fmt.Printf("  [%d] ERROR: %v\n", i+1, err)
				continue
			}
			switch cacheStatus {
			case "hit":
				cs.hits++
			case "miss":
				cs.miss++
			}
			fmt.Printf("  [%d] %-7s %6d ms  %q\n", i+1, "X-Cache:"+cacheStatus, dur.Milliseconds(), trunc(q, 60))
		}
		clusterStats = append(clusterStats, cs)
	}

	fmt.Printf("\nsent %d requests, fetching /stats...\n", total)
	time.Sleep(200 * time.Millisecond) // дать серверу дописать метрики

	stats, err := fetchStats(client, *baseURL)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fetch stats: %v\n", err)
		os.Exit(1)
	}
	printReport(stats)
	printPerCluster(clusterStats)
}

func printPerCluster(cs []clusterStat) {
	fmt.Println()
	fmt.Println("================ PER-CLUSTER BREAKDOWN =============")
	fmt.Printf(" %-20s %5s %5s %7s %9s\n", "Cluster", "N", "hits", "misses", "hit_rate")
	fmt.Println("----------------------------------------------------")
	for _, c := range cs {
		var rate float64
		if c.total > 0 {
			rate = float64(c.hits) / float64(c.total) * 100
		}
		fmt.Printf(" %-20s %5d %5d %7d %8.1f%%\n", c.topic, c.total, c.hits, c.miss, rate)
	}
	fmt.Println("====================================================")
}

func sendChat(client *http.Client, baseURL, model, prompt string) (string, error) {
	body, _ := json.Marshal(chatRequest{
		Model:    model,
		Messages: []message{{Role: "user", Content: prompt}},
	})
	req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("status %d", resp.StatusCode)
	}
	return resp.Header.Get("X-Cache"), nil
}

func fetchStats(client *http.Client, baseURL string) (snapshot, error) {
	resp, err := client.Get(baseURL + "/stats")
	if err != nil {
		return snapshot{}, err
	}
	defer resp.Body.Close()
	var s snapshot
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return snapshot{}, err
	}
	return s, nil
}

func printReport(s snapshot) {
	fmt.Println()
	fmt.Println("================ SMOKE BENCH REPORT ================")
	fmt.Printf(" Total requests:  %d\n", s.Requests)
	fmt.Printf(" Cache hits:      %d\n", s.Hits)
	fmt.Printf(" Cache misses:    %d\n", s.Misses)
	fmt.Printf(" Hit rate:        %.1f%%\n", s.HitRate*100)
	fmt.Println("----------------------------------------------------")
	fmt.Printf(" HIT  latency  (n=%d): p50=%.1f ms  p95=%.1f ms  p99=%.1f ms\n",
		s.HitLatency.Count, s.HitLatency.P50Ms, s.HitLatency.P95Ms, s.HitLatency.P99Ms)
	fmt.Printf(" MISS latency  (n=%d): p50=%.1f ms  p95=%.1f ms  p99=%.1f ms\n",
		s.MissLatency.Count, s.MissLatency.P50Ms, s.MissLatency.P95Ms, s.MissLatency.P99Ms)
	fmt.Println("====================================================")
}

func trunc(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "…"
}
