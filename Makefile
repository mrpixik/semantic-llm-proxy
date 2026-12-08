.PHONY: help run build test test-cover test-race test-race-docker test-integration qdrant-up qdrant-down tidy vet fmt clean smoke bench

APP_NAME := semantic-llm-proxy
BIN_DIR  := bin
BIN      := $(BIN_DIR)/$(APP_NAME)


run: ## Run the application (cmd/main.go)
	go run ./cmd

build: ## Build the binary into bin/
	go build -o $(BIN) ./cmd

test: ## Run all unit tests
	go test ./...

test-cover: ## Run tests and print coverage summary
	go test -cover ./...

test-race: ## Run tests with the race detector (needs cgo: gcc on Windows)
	go test -race ./...

test-race-docker: ## Run tests with the race detector inside a golang container (no gcc needed)
	docker run --rm -v "$(CURDIR):/src" -v semantic-llm-proxy-gomod:/go/pkg/mod -w /src golang:1.27 go test -race -count=1 ./...

test-integration: ## Run integration tests against Qdrant (run qdrant-up first)
	go test -tags=integration -count=1 ./...

qdrant-up: ## Start Qdrant in Docker (data persists in the qdrant_storage volume)
	docker compose up -d qdrant

qdrant-down: ## Stop Qdrant (the data volume is kept)
	docker compose down

tidy: ## Tidy go.mod / go.sum
	go mod tidy

vet: ## Run go vet
	go vet ./...

fmt: ## Format the code with gofmt
	gofmt -s -w .

clean: ## Remove build artifacts
	rm -rf $(BIN_DIR)

smoke: ## Send a sample chat request to the running proxy (server must be up)
	curl -s -X POST http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"llama3.2\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in 3 words\"}]}"

bench: ## Run the semantic-cache smoke benchmark (proxy must be up)
	go run ./test/smoke
