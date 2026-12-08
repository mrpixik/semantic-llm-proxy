# semantic-llm-proxy

Прокси-сервер с семантическим кэшированием запросов к LLM на Go. НИРС.

Прокси принимает OpenAI-совместимые запросы, строит эмбеддинг последнего сообщения пользователя
и ищет в кэше похожий запрос. Если сходство не ниже порога, ответ отдаётся из кэша, иначе запрос
уходит в LLM, а ответ сохраняется.

## Требования

- Go 1.27+
- [Ollama](https://ollama.com/) запущен локально на `:11434`
- Установленные модели:
  - LLM (по умолчанию `llama3.2`): `ollama pull llama3.2`
  - Embedding (по умолчанию `nomic-embed-text`): `ollama pull nomic-embed-text`
- Docker — для кэша в Qdrant и для `go test -race` на Windows

## Запуск

```bash
cp .env.example .env
go run ./cmd
```

По умолчанию кэш хранится в памяти (`CACHE_TYPE=memory`). Чтобы хранить его в Qdrant:

```bash
docker compose up -d qdrant   # Qdrant 1.20.3, данные в томе qdrant_storage
# в .env: CACHE_TYPE=qdrant
go run ./cmd
```

При старте прокси создаёт коллекцию (`QDRANT_COLLECTION`, метрика Cosine, размерность `EMBEDDING_DIM`)
или проверяет, что у существующей та же размерность. Веб-панель Qdrant: http://localhost:6333/dashboard.

Сервер слушает `http://localhost:8080`. Принимает OpenAI-совместимые запросы:

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2","messages":[{"role":"user","content":"Say hi in 3 words"}]}'
```

## Конфигурация

Все переменные с комментариями — в [.env.example](.env.example).

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `CACHE_TYPE` | `memory` | `memory` — список в памяти, `qdrant` — векторная БД |
| `CACHE_THRESHOLD` | `0.75` | минимальное косинусное сходство для попадания |
| `CACHE_MAX_ENTRIES` | `1000` | предел записей; при переполнении работает политика вытеснения; 0 — без предела |
| `CACHE_EVICTION_POLICY` | `hybrid` | `fifo`, `lru`, `ttl` или `hybrid` |
| `CACHE_TTL_SECONDS` | `3600` | срок жизни записи для `ttl` и `hybrid` |
| `CACHE_CLEANUP_INTERVAL_SECS` | `60` | период фоновой очистки истёкших записей |
| `CACHE_TTL_WEIGHT`, `CACHE_LRU_WEIGHT`, `CACHE_LFU_WEIGHT` | `0.25`, `0.25`, `0.5` | веса оценки `hybrid` |
| `QDRANT_HOST` | `127.0.0.1` | хост Qdrant; не `localhost`, см. ниже |
| `QDRANT_PORT` | `6334` | gRPC-порт: Go-клиент работает по gRPC, а не по REST (6333) |
| `QDRANT_COLLECTION` | `semantic_cache` | коллекция с записями кэша |
| `QDRANT_TIMEOUT` | `3s` | таймаут одной операции с Qdrant |
| `QDRANT_API_KEY` | — | ключ, если Qdrant его требует |

Почему `127.0.0.1`: на Windows `localhost` сначала резолвится в IPv6 `::1`, и gRPC-подключение
через проброс портов Docker Desktop устанавливается десятки секунд.

Остальные переменные: `ENVIRONMENT`, `HTTP_*`, `LLM_*`, `EMBEDDING_*`.

## Вытеснение

| Политика | Кого вытесняет при переполнении | Срок жизни записи |
|---|---|---|
| `fifo` | самую старую запись | не ограничен |
| `lru` | запись, к которой дольше всех не обращались | не ограничен |
| `ttl` | самую старую запись | `CACHE_TTL_SECONDS` с момента создания |
| `hybrid` | запись с наибольшей оценкой: давно создана, давно не использовалась, редко запрашивается | `CACHE_TTL_SECONDS` с момента создания |

Истёкшие записи не отдаются клиенту и удаляются фоновой очисткой. В Qdrant состояние политики хранится
в payload с индексами, и жертвы выбираются сортировкой на стороне базы.

По умолчанию стоит `hybrid`: в симуляции на малых ёмкостях он выигрывает у остальных политик,
а TTL ограничивает возраст ответа. Модель, графики сравнения и подбор весов — в
[docs/eviction/README.md](docs/eviction/README.md); пересчитать их можно командой `go run ./cmd/evictsim`.

## Эндпоинты

- `POST /v1/chat/completions` — OpenAI-совместимый chat. Заголовки ответа:
  - `X-Cache: hit|miss`;
  - `X-Cache-Entry-Id` — ID записи кэша: найденной при hit или созданной при miss;
  - `X-Cache-Similarity` — сходство запроса с найденной записью, только при hit.
- `GET  /stats` — счётчики (requests, hits, misses, hit_rate), латентности (p50, p95, p99) отдельно по hit/miss,
  состояние кэша (`cache_type`, `cache_policy`, `cache_entries`, `cache_max_entries`, `cache_utilization`)
  и число вытесненных записей `evictions` — при переполнении и по истечении TTL.
- `GET  /ping` — процесс жив (liveness).
- `HEAD /healthcheck` — 204, если хранилище кэша доступно, иначе 503 (readiness).

Если хранилище кэша недоступно во время работы, прокси не падает: запрос уходит напрямую в LLM,
а в лог пишется предупреждение.

## Тесты

```bash
go test ./...                                 # unit-тесты
docker compose up -d qdrant
go test -tags=integration ./...               # интеграционные тесты на живом Qdrant
```

Детектору гонок нужен cgo. На Windows без gcc тесты с `-race` запускаются в контейнере:

```bash
docker run --rm -v "$(pwd):/src" -v semantic-llm-proxy-gomod:/go/pkg/mod -w /src golang:1.27 go test -race ./...
```

Те же команды есть в [Makefile](Makefile): `test`, `test-integration`, `test-race-docker`, `qdrant-up`, `qdrant-down`.

## Бенчмарк семантического кэша

В одном терминале — прокси:
```bash
go run ./cmd
```
В другом — прогон семантически кластеризованных запросов:
```bash
go run ./test/smoke
```
По завершении из `/stats` распечатывается hit rate и сравнение латентности hit / miss.
Бенч также считает ложные попадания: по `X-Cache-Entry-Id` он видит, из какого кластера пришла найденная запись,
и если из другого, значит, кэш вернул ответ на другой вопрос.
Запросы лежат в [test/smoke/queries.json](test/smoke/queries.json) — 6 кластеров по 4 переформулировки.

Перед замерами прогрейте модели Ollama: первые запросы после загрузки модели идут заметно дольше.
Методика и исходные цифры — в [docs/baseline-semester-1.md](docs/baseline-semester-1.md).
