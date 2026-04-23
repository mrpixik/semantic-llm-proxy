package main

import (
	"fmt"
	"semantic-llm-proxy/internal/adapters/logger/sl"
	"semantic-llm-proxy/internal/config"
)

func main() {
	cfg := config.MustLoad()

	fmt.Printf("%+v\n", cfg)

	log := sl.NewSlogLogger(cfg.Env)
	log.Info("logger initialized")
}
