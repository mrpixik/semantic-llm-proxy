.PHONY: help run build test test-cover test-race tidy vet fmt clean smoke bench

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

test-race: ## Run tests with the race detector
	go test -race ./...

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
