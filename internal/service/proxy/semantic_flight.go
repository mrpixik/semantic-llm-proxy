package proxy

import (
	"context"
	"sync"
	"time"

	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/vecmath"
)

// semanticGroup — второй уровень защиты от лавины промахов. Ключ single-flight объединяет
// только буквально совпадающие запросы, а перефразировки одного вопроса получают разные ключи.
// Группа хранит реестр выполняющихся обращений к LLM вместе с эмбеддингами их запросов:
// запрос с промахом сравнивается с ними и при сходстве не ниже порога кэша ждёт ответа
// ближайшего, как если бы тот уже лежал в кэше. Проверка стоит O(F·d), где F — число
// выполняющихся обращений к LLM, d — размерность эмбеддинга.
type semanticGroup struct {
	timeout time.Duration

	mu    sync.Mutex
	calls []*semanticCall
	wg    sync.WaitGroup // выполняющиеся вычисления ведущих
}

// semanticCall — выполняющееся вычисление ведущего. res и err записываются до закрытия done.
type semanticCall struct {
	embedding []float32
	done      chan struct{}
	res       *model.CompletionResult
	err       error
}

func newSemanticGroup(timeout time.Duration) *semanticGroup {
	return &semanticGroup{timeout: timeout}
}

// do ищет среди выполняющихся вычислений ближайшее к embedding со сходством не ниже threshold.
// Если оно есть, ждёт его результата (shared = true, sim — сходство с запросом ведущего).
// Иначе регистрирует новое вычисление и выполняет fn. fn работает в контексте, отвязанном
// от ctx вызвавшего запроса, со своим таймаутом: отключение клиента ведущего не прерывает
// вычисление для ведомых.
func (g *semanticGroup) do(
	ctx context.Context,
	embedding []float32,
	threshold float32,
	fn func(context.Context) (*model.CompletionResult, error),
) (res *model.CompletionResult, sim float32, shared bool, err error) {
	g.mu.Lock()
	if c, s := g.nearest(embedding, threshold); c != nil {
		g.mu.Unlock()
		select {
		case <-c.done:
			return c.res, s, true, c.err
		case <-ctx.Done():
			return nil, 0, true, ctx.Err()
		}
	}
	c := &semanticCall{embedding: embedding, done: make(chan struct{})}
	g.calls = append(g.calls, c)
	g.wg.Add(1)
	g.mu.Unlock()

	go func() {
		defer g.wg.Done()
		fctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), g.timeout)
		defer cancel()
		c.res, c.err = fn(fctx)

		// Сначала убираем вычисление из реестра, потом будим ведомых: запрос, который придёт
		// между этими шагами, станет ведущим сам, но его повторный поиск найдёт сохранённый ответ.
		g.mu.Lock()
		g.remove(c)
		g.mu.Unlock()
		close(c.done)
	}()

	select {
	case <-c.done:
		return c.res, 0, false, c.err
	case <-ctx.Done():
		return nil, 0, false, ctx.Err()
	}
}

// nearest возвращает вычисление с наибольшим сходством не ниже threshold. Вызывается под mu.
func (g *semanticGroup) nearest(embedding []float32, threshold float32) (*semanticCall, float32) {
	var best *semanticCall
	var bestSim float32
	for _, c := range g.calls {
		if s := vecmath.Cosine(embedding, c.embedding); s >= threshold && (best == nil || s > bestSim) {
			best, bestSim = c, s
		}
	}
	return best, bestSim
}

// remove удаляет вычисление из реестра. Вызывается под mu.
func (g *semanticGroup) remove(c *semanticCall) {
	for i, x := range g.calls {
		if x == c {
			last := len(g.calls) - 1
			g.calls[i] = g.calls[last]
			g.calls[last] = nil
			g.calls = g.calls[:last]
			return
		}
	}
}

// inFlight — число выполняющихся вычислений (для тестов).
func (g *semanticGroup) inFlight() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.calls)
}

// wait ждёт завершения всех вычислений не дольше, чем живёт ctx.
func (g *semanticGroup) wait(ctx context.Context) error {
	return waitGroup(ctx, &g.wg)
}
