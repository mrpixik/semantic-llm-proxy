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
	"time"

	"golang.org/x/net/netutil"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/adapters/logger/sl"
	"semantic-llm-proxy/internal/cache"
	"semantic-llm-proxy/internal/cache/eviction"
	"semantic-llm-proxy/internal/cache/memory"
	qdrantcache "semantic-llm-proxy/internal/cache/qdrant"
	"semantic-llm-proxy/internal/config"
	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/handler/http/server"
	"semantic-llm-proxy/internal/handler/http/server/handler"
	proxyhandler "semantic-llm-proxy/internal/handler/http/server/handler/proxy"
	statshandler "semantic-llm-proxy/internal/handler/http/server/handler/stats"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/provider/ollama"
	"semantic-llm-proxy/internal/service/dep"
	"semantic-llm-proxy/internal/service/proxy"
)

// cacheBackend — хранилище кэша со служебными методами для healthcheck, /stats,
// фоновой очистки по TTL и завершения работы.
type cacheBackend interface {
	dep.CacheStore
	Len(ctx context.Context) (int64, error)
	Ping(ctx context.Context) error
	PurgeExpired(ctx context.Context) (int, error)
	Close() error
}

func main() {
	// CONFIG
	cfg := config.MustLoad()

	// LOGGER
	log := sl.NewSlogLogger(cfg.Env)
	log.Info("logger initialized")

	// GS context: сигнал остановки. Запросы живут в своём контексте (newHTTPServer),
	// поэтому сигнал их не прерывает.
	ctxApp, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// Provider lay
	llmClient := ollama.NewLLMClient(cfg.LLM.BaseURL, cfg.LLM.Model, cfg.LLM.RequestTimeout)
	embeddingClient := ollama.NewEmbeddingClient(cfg.Embedding.BaseURL, cfg.Embedding.Model, cfg.Embedding.RequestTimeout)
	log.Info("provider lay is initialized")

	// Metrics
	metrics := observability.NewMetrics()
	log.Info("metrics initialized")

	// Cache
	evictionCfg := cfg.Cache.Eviction()
	cacheStore, err := newCacheStore(ctxApp, cfg, evictionCfg, metrics, log)
	if err != nil {
		log.Error("cache init: " + err.Error())
		os.Exit(1)
	}
	if evictionCfg.TTL > 0 {
		go cache.RunJanitor(ctxApp, cacheStore, cfg.Cache.CleanupInterval(), log)
	}
	log.Info("cache initialized",
		slog.String("type", cfg.Cache.Type),
		slog.Float64("threshold", float64(cfg.Cache.Threshold)),
		slog.String("eviction_policy", evictionCfg.Policy),
		slog.Int("max_entries", cfg.Cache.MaxEntries),
		slog.String("ttl", evictionCfg.TTL.String()),
	)

	// Service lay: сервис и механизмы параллельной обработки
	svc := newService(cfg, log, llmClient, embeddingClient, cacheStore, metrics)
	log.Info("service lay is initialized",
		slog.Bool("singleflight", cfg.Concurrency.Singleflight),
		slog.Bool("semantic_flight", cfg.Concurrency.SemanticFlight),
		slog.Int("embed_workers", cfg.Concurrency.EmbedWorkers),
		slog.Int("embed_batch_size", cfg.Concurrency.EmbedBatchSize),
		slog.Duration("embed_batch_wait", cfg.Concurrency.EmbedBatchWait),
		slog.Int("lookup_workers", cfg.Concurrency.LookupWorkers),
		slog.Int("embedding_cache_size", cfg.Embedding.CacheSize),
	)

	// Controller lay
	proxyHandler := proxyhandler.NewProxyHandler(svc.handler)
	statsHandler := statshandler.NewStatsHandler(metrics, cacheStore, statshandler.CacheInfo{
		Type:       cfg.Cache.Type,
		Policy:     evictionCfg.Policy,
		MaxEntries: cfg.Cache.MaxEntries,
	})
	healthHandler := handler.NewHealthHandler(cacheStore)
	log.Info("controller lay is initialized")

	// ROUTER & SERVER
	r := server.InitRouter(log, metrics, proxyHandler, statsHandler, healthHandler)
	srv, cancelRequests := newHTTPServer(cfg.HTTP, r)
	ln, err := listen(":"+cfg.HTTP.Port, cfg.HTTP.MaxConnections)
	if err != nil {
		log.Error("server start up: " + err.Error())
		os.Exit(1)
	}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error("server start up: " + err.Error())
			os.Exit(1)
		}
	}()
	log.Info("listening on: "+cfg.HTTP.Port, slog.Int("max_connections", cfg.HTTP.MaxConnections))

	<-ctxApp.Done()
	stop() // повторный Ctrl+C завершит процесс сразу
	gracefulShutdown(cfg.HTTP.ShutdownTimeout, log, metrics, srv, cancelRequests, svc, cacheStore)
}

// service — сервис прокси вместе с механизмами параллельной обработки, которые нужно
// дождаться и закрыть при остановке.
type service struct {
	handler   completer             // то, что вызывает HTTP-обработчик
	core      waiter                // proxyService: ждёт объединённые по близости вычисления
	flights   waiter                // SingleflightService или nil
	embedPool *proxy.EmbeddingPool  // nil — без пула
	embedLRU  *proxy.EmbeddingCache // nil — без кэша эмбеддингов
	workers   *proxy.CacheWorkers   // nil — без воркеров
}

type waiter interface {
	Wait(ctx context.Context) error
}

type completer interface {
	Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*model.CompletionResult, error)
}

// newService собирает сервис по конфигурации: кэш эмбеддингов, пул эмбеддингов и воркеры поиска
// подставляются вместо клиента модели и хранилища, single-flight оборачивает сервис целиком.
// Кэш эмбеддингов стоит перед пулом: повторный текст не попадает даже в очередь пула.
func newService(
	cfg config.Config,
	log logger.LoggerAdapter,
	llm dep.LLMProvider,
	embedder *ollama.EmbeddingClient,
	store dep.CacheStore,
	metrics *observability.Metrics,
) *service {
	cc := cfg.Concurrency
	s := &service{}

	var emb dep.EmbeddingProvider = embedder
	if cc.EmbedWorkers > 0 {
		s.embedPool = proxy.NewEmbeddingPool(embedder, metrics, proxy.EmbeddingPoolConfig{
			Workers:  cc.EmbedWorkers,
			Queue:    cc.EmbedQueue,
			MaxBatch: cc.EmbedBatchSize,
			MaxWait:  cc.EmbedBatchWait,
			Timeout:  cfg.Embedding.RequestTimeout,
		})
		emb = s.embedPool
	}
	if cfg.Embedding.CacheSize > 0 {
		s.embedLRU = proxy.NewEmbeddingCache(emb, cfg.Embedding.CacheSize, metrics)
		emb = s.embedLRU
	}

	lookup := store
	if cc.LookupWorkers > 0 {
		s.workers = proxy.NewCacheWorkers(store, metrics, cc.LookupWorkers, cc.LookupQueue)
		lookup = s.workers
	}

	var opts []proxy.Option
	if cc.SemanticFlight {
		opts = append(opts, proxy.WithSemanticFlight(cfg.FlightTimeout()))
	}
	core := proxy.NewProxyService(log, llm, emb, lookup, metrics, cfg.Cache.Threshold, opts...)
	s.core = core
	s.handler = core

	if cc.Singleflight {
		sf := proxy.NewSingleflightService(core, metrics, cfg.FlightTimeout())
		s.flights = sf
		s.handler = sf
	}
	return s
}

// close дожидается вычислений, начатых для уже ушедших клиентов, и останавливает воркеры:
// они дорабатывают задания из своих очередей.
func (s *service) close(ctx context.Context, log logger.LoggerAdapter) {
	for _, w := range []waiter{s.flights, s.core} {
		if w == nil {
			continue
		}
		if err := w.Wait(ctx); err != nil {
			log.Warn("abandoned requests did not finish before shutdown timeout: " + err.Error())
		}
	}
	if s.embedPool != nil {
		s.embedPool.Close()
	}
	if s.workers != nil {
		s.workers.Close()
	}
}

// newCacheStore создаёт хранилище по CACHE_TYPE с политикой вытеснения из конфигурации.
func newCacheStore(ctx context.Context, cfg config.Config, ev eviction.Config, rec eviction.Recorder, log logger.LoggerAdapter) (cacheBackend, error) {
	switch cfg.Cache.Type {
	case config.CacheTypeQdrant:
		store, err := qdrantcache.New(ctx, qdrantcache.Config{
			Host:       cfg.Qdrant.Host,
			Port:       cfg.Qdrant.Port,
			APIKey:     cfg.Qdrant.APIKey,
			Collection: cfg.Qdrant.Collection,
			VectorSize: cfg.Embedding.Dim,
			Timeout:    cfg.Qdrant.Timeout,
			MaxEntries: cfg.Cache.MaxEntries,
			Eviction:   ev,
			Recorder:   rec,
			TouchQueue: cfg.Qdrant.TouchQueue,
		}, log)
		if err != nil {
			return nil, err
		}
		return store, nil
	default:
		policy, err := eviction.New(ev)
		if err != nil {
			return nil, err
		}
		return memory.NewStore(cfg.Cache.MaxEntries,
			memory.WithPolicy(policy),
			memory.WithEvictionRecorder(rec),
		), nil
	}
}

// newHTTPServer создаёт сервер, запросы которого живут в собственном базовом контексте.
// Сигнал остановки этот контекст не отменяет: запросы в работе дорабатывают, пока
// Shutdown их ждёт. Отменяет его возвращённая функция — когда ждать больше нельзя.
func newHTTPServer(cfg config.HTTPServer, h http.Handler) (*http.Server, context.CancelFunc) {
	base, cancel := context.WithCancel(context.Background())
	return &http.Server{
		Addr:    ":" + cfg.Port,
		Handler: h,
		BaseContext: func(net.Listener) context.Context {
			return base
		},
		ReadTimeout:  cfg.ReadTimeout,
		WriteTimeout: cfg.WriteTimeout,
		IdleTimeout:  cfg.IdleTimeout,
	}, cancel
}

// listen открывает адрес и ограничивает число одновременных соединений: при maxConns > 0
// следующие соединения не принимаются, пока не закроется одно из открытых.
func listen(addr string, maxConns int) (net.Listener, error) {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	if maxConns > 0 {
		ln = netutil.LimitListener(ln, maxConns)
	}
	return ln, nil
}

// gracefulShutdown останавливает прокси: HTTP-сервер, затем сервис с его воркерами,
// затем хранилище кэша (оно дописывает накопленную статистику обращений).
func gracefulShutdown(
	timeout time.Duration,
	log logger.LoggerAdapter,
	metrics *observability.Metrics,
	srv *http.Server,
	cancelRequests context.CancelFunc,
	svc *service,
	store cacheBackend,
) {
	deadline := time.Now().Add(timeout)
	if err := shutdownHTTP(srv, cancelRequests, timeout, metrics.InFlight, log); err != nil {
		log.Error("server shutdown: " + err.Error())
	}

	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	svc.close(ctx, log)

	if err := store.Close(); err != nil {
		log.Warn("cache close: " + err.Error())
	}
	log.Info("shutdown complete")
}

// shutdownHTTP перестаёт принимать соединения и ждёт запросы в работе не дольше timeout.
// Если они не успели, отменяет их контексты и закрывает соединения.
func shutdownHTTP(srv *http.Server, cancelRequests context.CancelFunc, timeout time.Duration, inFlight func() int64, log logger.LoggerAdapter) error {
	log.Info("shutdown signal received, waiting for in-flight requests",
		slog.Int64("in_flight_requests", inFlight()),
		slog.Duration("timeout", timeout),
	)

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	err := srv.Shutdown(ctx)
	if err == nil {
		cancelRequests()
		log.Info("server gracefully stopped")
		return nil
	}

	log.Warn("shutdown timeout exceeded, cancelling remaining requests",
		slog.Int64("in_flight_requests", inFlight()),
		slog.String("err", err.Error()),
	)
	cancelRequests()
	return srv.Close()
}
