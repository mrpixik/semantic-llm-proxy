package config

import (
	"log"
	"time"

	"github.com/caarlos0/env/v11"
	"github.com/joho/godotenv"
)

type Config struct {
	Env       string     `env:"ENVIRONMENT"`
	HTTP      HTTPServer `envPrefix:"HTTP_"`
	LLM       LLM        `envPrefix:"LLM_"`
	Embedding Embedding  `envPrefix:"EMBEDDING_"`
	Cache     Cache      `envPrefix:"CACHE_"`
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
	// 0.75 — рабочая точка, выбранная по итогам sweep'а порога в семестре 1 (hit rate 70,8 %).
	Threshold  float32 `env:"THRESHOLD" envDefault:"0.75"`
	MaxEntries int     `env:"MAX_ENTRIES" envDefault:"1000"`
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

	return config
}
