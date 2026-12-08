// Package cache — общее для хранилищ семантического кэша.
package cache

import (
	"context"
	"log/slog"
	"time"

	"semantic-llm-proxy/internal/adapters/logger"
)

// Purger — хранилище, которое умеет удалять записи с истёкшим TTL.
type Purger interface {
	PurgeExpired(ctx context.Context) (int, error)
}

// RunJanitor раз в interval удаляет истёкшие записи, пока ctx не отменён.
// Ошибка очистки не останавливает цикл: следующая попытка будет через interval.
func RunJanitor(ctx context.Context, p Purger, interval time.Duration, log logger.LoggerAdapter) {
	log = log.With(slog.String("component", "cache/janitor"))
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			n, err := p.PurgeExpired(ctx)
			if err != nil {
				log.Warn("ttl cleanup failed", slog.String("err", err.Error()))
				continue
			}
			if n > 0 {
				log.Info("ttl cleanup", slog.Int("removed", n))
			}
		}
	}
}
