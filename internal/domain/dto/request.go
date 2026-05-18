package dto

// ChatCompletionRequest запрос на инференс LLM, OpenAI-совместимый формат.
type ChatCompletionRequest struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Temperature *float64  `json:"temperature,omitempty"`
	TopP        *float64  `json:"top_p,omitempty"`
	MaxTokens   *int      `json:"max_tokens,omitempty"`
	Stream      bool      `json:"stream,omitempty"`
	Stop        []string  `json:"stop,omitempty"`
}

// Message одно сообщение в диалоге.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}
