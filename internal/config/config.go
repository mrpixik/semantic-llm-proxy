package config

import (
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/caarlos0/env/v11"
	"github.com/joho/godotenv"

	"semantic-llm-proxy/internal/cache/eviction"
)

// Виды хранилища семантического кэша (CACHE_TYPE).
const (
	CacheTypeMemory = "memory" // in-memory список из семестра 1
	CacheTypeQdrant = "qdrant" // векторная БД Qdrant
)

type Config struct {
	Env         string      `env:"ENVIRONMENT"`
	HTTP        HTTPServer  `envPrefix:"HTTP_"`
	LLM         LLM         `envPrefix:"LLM_"`
	Embedding   Embedding   `envPrefix:"EMBEDDING_"`
	Cache       Cache       `envPrefix:"CACHE_"`
	Qdrant      Qdrant      `envPrefix:"QDRANT_"`
	Concurrency Concurrency `envPrefix:"CONCURRENCY_"`
}

type HTTPServer struct {
	Port string `env:"PORT" envDefault:"8080"`
	// ShutdownTimeout — сколько при остановке ждать запросы в работе; обращение к LLM длится
	// до LLM_REQUEST_TIMEOUT, поэтому по умолчанию столько же.
	ShutdownTimeout time.Duration `env:"SHUTDOWN_TIMEOUT" envDefault:"60s"`
	ReadTimeout     time.Duration `env:"READ_TIMEOUT" envDefault:"10s"`
	// WriteTimeout отсчитывается от чтения запроса и покрывает всю его обработку,
	// поэтому должен быть больше LLM_REQUEST_TIMEOUT.
	WriteTimeout time.Duration `env:"WRITE_TIMEOUT" envDefault:"120s"`
	IdleTimeout  time.Duration `env:"IDLE_TIMEOUT" envDefault:"60s"`
	// MaxConnections — предел одновременных TCP-соединений; следующие ждут в очереди
	// операционной системы, пока не освободится место. 0 — без предела.
	MaxConnections int `env:"MAX_CONNECTIONS" envDefault:"1000"`
}

type LLM struct {
	BaseURL        string        `env:"BASE_URL" envDefault:"http://localhost:11434/v1"`
	Model          string        `env:"MODEL" envDefault:"llama3.2"`
	RequestTimeout time.Duration `env:"REQUEST_TIMEOUT" envDefault:"60s"`
}

type Embedding struct {
	BaseURL        string        `env:"BASE_URL" envDefault:"http://localhost:11434/v1"`
	Model          string        `env:"MODEL" envDefault:"nomic-embed-text"`
	Dim            int           `env:"DIM" envDefault:"768"`
	RequestTimeout time.Duration `env:"REQUEST_TIMEOUT" envDefault:"10s"`
	// CacheSize — сколько текстов помнит кэш «точный текст → эмбеддинг»: повторный текст
	// не вычисляется моделью. 4096 векторов размерности 768 занимают около 13 МБ. 0 — без кэша.
	CacheSize int `env:"CACHE_SIZE" envDefault:"4096"`
}

type Cache struct {
	// Type — хранилище кэша: memory или qdrant.
	Type string `env:"TYPE" envDefault:"memory"`
	// 0.75 — рабочая точка, выбранная в семестре 1 по результатам sweep'а порога.
	Threshold float32 `env:"THRESHOLD" envDefault:"0.75"`
	// MaxEntries — предел числа записей; при переполнении работает EvictionPolicy. 0 — без предела.
	MaxEntries int `env:"MAX_ENTRIES" envDefault:"1000"`

	// EvictionPolicy — fifo, lru, ttl или hybrid. hybrid выбран по результатам симуляции
	// (docs/eviction): на малых ёмкостях он выигрывает у остальных, а TTL ограничивает возраст ответа.
	EvictionPolicy string `env:"EVICTION_POLICY" envDefault:"hybrid"`
	// TTLSeconds — срок жизни записи для ttl и hybrid.
	TTLSeconds int `env:"TTL_SECONDS" envDefault:"3600"`
	// CleanupIntervalSecs — как часто фоновая очистка удаляет истёкшие записи.
	CleanupIntervalSecs int `env:"CLEANUP_INTERVAL_SECS" envDefault:"60"`
	// Веса оценки hybrid: возраст записи, простой с последнего обращения, редкость обращений.
	// Значения по умолчанию подобраны симуляцией (cmd/evictsim).
	TTLWeight float64 `env:"TTL_WEIGHT" envDefault:"0.25"`
	LRUWeight float64 `env:"LRU_WEIGHT" envDefault:"0.25"`
	LFUWeight float64 `env:"LFU_WEIGHT" envDefault:"0.5"`
}

// Eviction — параметры политики вытеснения. TTL задаётся только политикам, которые его
// используют (ttl и hybrid): для fifo и lru записи не истекают.
func (c Cache) Eviction() eviction.Config {
	cfg := eviction.Config{
		Policy:  c.EvictionPolicy,
		Weights: eviction.Weights{TTL: c.TTLWeight, LRU: c.LRUWeight, LFU: c.LFUWeight},
	}
	if c.EvictionPolicy == eviction.TTL || c.EvictionPolicy == eviction.Hybrid {
		cfg.TTL = time.Duration(c.TTLSeconds) * time.Second
	}
	return cfg
}

// CleanupInterval — период фоновой очистки истёкших записей.
func (c Cache) CleanupInterval() time.Duration {
	return time.Duration(c.CleanupIntervalSecs) * time.Second
}

// Qdrant — подключение к Qdrant. Go-клиент работает по gRPC, поэтому порт по умолчанию 6334, а не 6333 (REST).
type Qdrant struct {
	// 127.0.0.1, а не localhost: на Windows localhost сначала резолвится в ::1, и gRPC-подключение
	// через проброс портов Docker Desktop по IPv6 устанавливается десятки секунд.
	Host       string        `env:"HOST" envDefault:"127.0.0.1"`
	Port       int           `env:"PORT" envDefault:"6334"`
	APIKey     string        `env:"API_KEY"`
	Collection string        `env:"COLLECTION" envDefault:"semantic_cache"`
	Timeout    time.Duration `env:"TIMEOUT" envDefault:"3s"` // таймаут одной операции с Qdrant
	// TouchQueue — очередь фонового обновления статистики обращений (время, счётчик, ключ
	// вытеснения): попадание не ждёт записи в Qdrant. 0 — обновлять синхронно при поиске.
	TouchQueue int `env:"TOUCH_QUEUE" envDefault:"1024"`
}

// Concurrency — параллельная обработка запросов: защита от лавины промахов, пул эмбеддингов
// и воркеры поиска в кэше. Нулевые значения выключают соответствующий механизм, чтобы его
// вклад можно было измерить отдельно (test/load).
type Concurrency struct {
	// Singleflight — объединять одновременные запросы с той же моделью и тем же текстом:
	// цепочку «эмбеддинг → поиск → LLM → запись» выполняет один из них.
	Singleflight bool `env:"SINGLEFLIGHT" envDefault:"true"`
	// SemanticFlight — объединять одновременные промахи с близкими эмбеддингами
	// (сходство не ниже CACHE_THRESHOLD): перефразировки ждут уже идущего обращения к LLM.
	SemanticFlight bool `env:"SEMANTIC_FLIGHT" envDefault:"true"`

	// LookupWorkers — горутины, выполняющие поиск в кэше; ограничивают одновременные поиски
	// в Qdrant. 0 — искать прямо в горутине запроса.
	LookupWorkers int `env:"LOOKUP_WORKERS" envDefault:"8"`
	LookupQueue   int `env:"LOOKUP_QUEUE" envDefault:"1024"`

	// EmbedWorkers — горутины пула эмбеддингов: каждая отправляет в модель пакет текстов.
	// 0 — без пула, каждый запрос строит эмбеддинг отдельно.
	EmbedWorkers   int `env:"EMBED_WORKERS" envDefault:"2"`
	EmbedQueue     int `env:"EMBED_QUEUE" envDefault:"1024"`
	EmbedBatchSize int `env:"EMBED_BATCH_SIZE" envDefault:"32"`
	// EmbedBatchWait — сколько ждать заполнения пакета. 0 — не ждать: в пакет попадают
	// запросы, уже накопившиеся в очереди, и одиночный запрос не получает задержки.
	EmbedBatchWait time.Duration `env:"EMBED_BATCH_WAIT" envDefault:"0s"`
}

// FlightTimeout — предел общего вычисления single-flight: эмбеддинг, два поиска (обычный
// и повторный), обращение к LLM и запись в кэш.
func (c Config) FlightTimeout() time.Duration {
	return c.Embedding.RequestTimeout + c.LLM.RequestTimeout + 3*c.Qdrant.Timeout
}

func MustLoad() Config {
	if err := godotenv.Load(); err != nil {
		log.Fatal("error loading .env file")
	}
	var config Config
	err := env.Parse(&config)

	if err != nil {
		log.Fatalf("error parsing config: \n%s", err.Error())
	}

	if err := config.Validate(); err != nil {
		log.Fatalf("invalid config: %s", err.Error())
	}

	return config
}

// Validate проверяет значения, которые env-парсер проверить не может.
func (c Config) Validate() error {
	var errs []error

	switch c.Cache.Type {
	case CacheTypeMemory:
	case CacheTypeQdrant:
		if c.Qdrant.Collection == "" {
			errs = append(errs, errors.New("QDRANT_COLLECTION must not be empty"))
		}
		if c.Qdrant.Port <= 0 {
			errs = append(errs, fmt.Errorf("QDRANT_PORT must be positive, got %d", c.Qdrant.Port))
		}
	default:
		errs = append(errs, fmt.Errorf("CACHE_TYPE must be %q or %q, got %q", CacheTypeMemory, CacheTypeQdrant, c.Cache.Type))
	}

	if c.Embedding.Dim <= 0 {
		errs = append(errs, fmt.Errorf("EMBEDDING_DIM must be positive, got %d", c.Embedding.Dim))
	}

	if c.Cache.MaxEntries < 0 {
		errs = append(errs, fmt.Errorf("CACHE_MAX_ENTRIES must not be negative, got %d", c.Cache.MaxEntries))
	}
	if c.HTTP.WriteTimeout > 0 && c.HTTP.WriteTimeout <= c.LLM.RequestTimeout {
		errs = append(errs, fmt.Errorf("HTTP_WRITE_TIMEOUT (%s) must exceed LLM_REQUEST_TIMEOUT (%s), otherwise slow answers are cut off",
			c.HTTP.WriteTimeout, c.LLM.RequestTimeout))
	}
	for name, v := range map[string]int{
		"HTTP_MAX_CONNECTIONS":         c.HTTP.MaxConnections,
		"EMBEDDING_CACHE_SIZE":         c.Embedding.CacheSize,
		"QDRANT_TOUCH_QUEUE":           c.Qdrant.TouchQueue,
		"CONCURRENCY_LOOKUP_WORKERS":   c.Concurrency.LookupWorkers,
		"CONCURRENCY_LOOKUP_QUEUE":     c.Concurrency.LookupQueue,
		"CONCURRENCY_EMBED_WORKERS":    c.Concurrency.EmbedWorkers,
		"CONCURRENCY_EMBED_QUEUE":      c.Concurrency.EmbedQueue,
		"CONCURRENCY_EMBED_BATCH_SIZE": c.Concurrency.EmbedBatchSize,
	} {
		if v < 0 {
			errs = append(errs, fmt.Errorf("%s must not be negative, got %d", name, v))
		}
	}
	if c.Concurrency.EmbedWorkers > 0 && c.Concurrency.EmbedBatchSize < 1 {
		errs = append(errs, errors.New("CONCURRENCY_EMBED_BATCH_SIZE must be at least 1 when the embedding pool is on"))
	}
	if c.Concurrency.EmbedBatchWait < 0 {
		errs = append(errs, fmt.Errorf("CONCURRENCY_EMBED_BATCH_WAIT must not be negative, got %s", c.Concurrency.EmbedBatchWait))
	}
	ev := c.Cache.Eviction()
	if err := ev.Validate(); err != nil {
		errs = append(errs, fmt.Errorf("CACHE_EVICTION_POLICY / CACHE_TTL_SECONDS / weights: %w", err))
	}
	if ev.TTL > 0 && (ev.Policy == eviction.TTL || ev.Policy == eviction.Hybrid) && c.Cache.CleanupIntervalSecs <= 0 {
		errs = append(errs, fmt.Errorf("CACHE_CLEANUP_INTERVAL_SECS must be positive, got %d", c.Cache.CleanupIntervalSecs))
	}

	return errors.Join(errs...)
}
