package server

import (
	"net/http"

	"github.com/go-chi/chi/v5"

	"semantic-llm-proxy/internal/adapters/logger"
	"semantic-llm-proxy/internal/handler/http/middleware"
	"semantic-llm-proxy/internal/handler/http/server/handler"
)

type proxyHandler interface {
	Post(http.ResponseWriter, *http.Request)
}

type statsHandler interface {
	Get(http.ResponseWriter, *http.Request)
}

type healthHandler interface {
	Head(http.ResponseWriter, *http.Request)
}

func InitRouter(log logger.LoggerAdapter, proxyHandler proxyHandler, statsHandler statsHandler, healthHandler healthHandler) chi.Router {
	router := chi.NewRouter()

	router.Use(
		middleware.WithLogging(log),
	)

	router.Get("/ping", handler.PingGetHandler)
	router.Head("/healthcheck", healthHandler.Head)
	router.Get("/stats", statsHandler.Get)

	router.Route("/v1", func(r chi.Router) {
		r.Post("/chat/completions", proxyHandler.Post)
	})

	return router
}
