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
	Env       string     `env:"ENVIRONMENT"`
	HTTP      HTTPServer `envPrefix:"HTTP_"`
	LLM       LLM        `envPrefix:"LLM_"`
	Embedding Embedding  `envPrefix:"EMBEDDING_"`
	Cache     Cache      `envPrefix:"CACHE_"`
	Qdrant    Qdrant     `envPrefix:"QDRANT_"`
}

type HTTPServer struct {
	Port            string        `env:"PORT" envDefault:"8080"`
	ShutdownTimeout time.Duration `env:"SHUTDOWN_TIMEOUT" envDefault:"30s"`
	ReadTimeout     time.Duration `env:"READ_TIMEOUT" envDefault:"10s"`
	WriteTimeout    time.Duration `env:"WRITE_TIMEOUT" envDefault:"15s"`
	IdleTimeout     time.Duration `env:"IDLE_TIMEOUT" envDefault:"60s"`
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
	ev := c.Cache.Eviction()
	if err := ev.Validate(); err != nil {
		errs = append(errs, fmt.Errorf("CACHE_EVICTION_POLICY / CACHE_TTL_SECONDS / weights: %w", err))
	}
	if ev.TTL > 0 && (ev.Policy == eviction.TTL || ev.Policy == eviction.Hybrid) && c.Cache.CleanupIntervalSecs <= 0 {
		errs = append(errs, fmt.Errorf("CACHE_CLEANUP_INTERVAL_SECS must be positive, got %d", c.Cache.CleanupIntervalSecs))
	}

	return errors.Join(errs...)
}
