# semantic-llm-proxy

Прокси-сервер с семантическим кэшированием запросов к LLM на Go. НИРС.

## Требования

- Go 1.25+
- [Ollama](https://ollama.com/) запущен локально на `:11434`
- Установленные модели:
  - LLM (по умолчанию `llama3.2`): `ollama pull llama3.2`
  - Embedding (по умолчанию `nomic-embed-text`): `ollama pull nomic-embed-text`

## Запуск

```bash
cp .env.example .env   # если есть пример; иначе используйте текущий .env
go run ./cmd
```

Сервер слушает `http://localhost:8080`. Принимает OpenAI-совместимые запросы:

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2","messages":[{"role":"user","content":"Say hi in 3 words"}]}'
```

## Конфигурация

См. `.env`. Основные переменные: `ENVIRONMENT`, `HTTP_PORT`, `LLM_BASE_URL`, `LLM_MODEL`.
