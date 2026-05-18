package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/adapters/logger/sl"
	"semantic-llm-proxy/internal/cache/memory"
	"semantic-llm-proxy/internal/config"
	"semantic-llm-proxy/internal/handler/http/server"
	proxyhandler "semantic-llm-proxy/internal/handler/http/server/handler/proxy"
	statshandler "semantic-llm-proxy/internal/handler/http/server/handler/stats"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/provider/ollama"
	"semantic-llm-proxy/internal/service/proxy"
)

func main() {
	// CONFIG
	cfg := config.MustLoad()

	// LOGGER
	log := sl.NewSlogLogger(cfg.Env)
	log.Info("logger initialized")

	// GS context
	ctxApp, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// Provider lay
	llmClient := ollama.NewLLMClient(cfg.LLM.BaseURL, cfg.LLM.Model, cfg.LLM.RequestTimeout)
	embeddingClient := ollama.NewEmbeddingClient(cfg.Embedding.BaseURL, cfg.Embedding.Model, cfg.Embedding.RequestTimeout)
	log.Info("provider lay is initialized")

	// Cache
	cacheStore := memory.NewStore(cfg.Cache.MaxEntries)
	log.Info("cache initialized")

	// Metrics
	metrics := observability.NewMetrics()
	log.Info("metrics initialized")

	// Service lay
	proxyService := proxy.NewProxyService(log, llmClient, embeddingClient, cacheStore, metrics, cfg.Cache.Threshold)
	log.Info("service lay is initialized")

	// Controller lay
	proxyHandler := proxyhandler.NewProxyHandler(proxyService)
	statsHandler := statshandler.NewStatsHandler(metrics)
	log.Info("controller lay is initialized")

	// ROUTER & SERVER
	r := server.InitRouter(log, proxyHandler, statsHandler)

	srv := &http.Server{
		Addr:    ":" + cfg.HTTP.Port,
		Handler: r,
		BaseContext: func(net.Listener) context.Context {
			return ctxApp
		},
		ReadTimeout:  cfg.HTTP.ReadTimeout,
		WriteTimeout: cfg.HTTP.WriteTimeout,
		IdleTimeout:  cfg.HTTP.IdleTimeout,
	}
	go func() {
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error("server start up: " + err.Error())
			os.Exit(1)
		}
	}()
	log.Info("listening on: " + cfg.HTTP.Port)

	gracefulShutdown(ctxApp, cfg.HTTP, log, srv)
}

func gracefulShutdown(ctxApp context.Context, cfg config.HTTPServer, log logger.LoggerAdapter, srv *http.Server) {
	<-ctxApp.Done()
	log.Info("shutdown signal received. starting graceful shutdown")

	shutdownCtx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	defer cancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Error("server shutdown: " + err.Error())
	} else {
		log.Info("server gracefully stopped")
	}
}
