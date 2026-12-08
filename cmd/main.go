package main

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/adapters/logger/sl"
	"semantic-llm-proxy/internal/cache/memory"
	qdrantcache "semantic-llm-proxy/internal/cache/qdrant"
	"semantic-llm-proxy/internal/config"
	"semantic-llm-proxy/internal/handler/http/server"
	"semantic-llm-proxy/internal/handler/http/server/handler"
	proxyhandler "semantic-llm-proxy/internal/handler/http/server/handler/proxy"
	statshandler "semantic-llm-proxy/internal/handler/http/server/handler/stats"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/provider/ollama"
	"semantic-llm-proxy/internal/service/dep"
	"semantic-llm-proxy/internal/service/proxy"
)

// cacheBackend — хранилище кэша со служебными методами для healthcheck, /stats и завершения работы.
type cacheBackend interface {
	dep.CacheStore
	Len(ctx context.Context) (int64, error)
	Ping(ctx context.Context) error
	Close() error
}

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
	cacheStore, err := newCacheStore(ctxApp, cfg, log)
	if err != nil {
		log.Error("cache init: " + err.Error())
		os.Exit(1)
	}
	defer func() {
		if err := cacheStore.Close(); err != nil {
			log.Warn("cache close: " + err.Error())
		}
	}()
	log.Info("cache initialized", slog.String("type", cfg.Cache.Type), slog.Float64("threshold", float64(cfg.Cache.Threshold)))

	// Metrics
	metrics := observability.NewMetrics()
	log.Info("metrics initialized")

	// Service lay
	proxyService := proxy.NewProxyService(log, llmClient, embeddingClient, cacheStore, metrics, cfg.Cache.Threshold)
	log.Info("service lay is initialized")

	// Controller lay
	proxyHandler := proxyhandler.NewProxyHandler(proxyService)
	statsHandler := statshandler.NewStatsHandler(metrics, cacheStore)
	healthHandler := handler.NewHealthHandler(cacheStore)
	log.Info("controller lay is initialized")

	// ROUTER & SERVER
	r := server.InitRouter(log, proxyHandler, statsHandler, healthHandler)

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

// newCacheStore создаёт хранилище по CACHE_TYPE.
func newCacheStore(ctx context.Context, cfg config.Config, log logger.LoggerAdapter) (cacheBackend, error) {
	switch cfg.Cache.Type {
	case config.CacheTypeQdrant:
		store, err := qdrantcache.New(ctx, qdrantcache.Config{
			Host:       cfg.Qdrant.Host,
			Port:       cfg.Qdrant.Port,
			APIKey:     cfg.Qdrant.APIKey,
			Collection: cfg.Qdrant.Collection,
			VectorSize: cfg.Embedding.Dim,
			Timeout:    cfg.Qdrant.Timeout,
		}, log)
		if err != nil {
			return nil, err
		}
		return store, nil
	default:
		return memory.NewStore(cfg.Cache.MaxEntries), nil
	}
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
