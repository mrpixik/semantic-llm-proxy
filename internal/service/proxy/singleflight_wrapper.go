package proxy

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"

	"semantic-llm-proxy/internal/domain/dto"
	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/observability"
	"semantic-llm-proxy/internal/service/dep"
)

// completer — сервис, обрабатывающий запрос целиком: proxyService или его обёртка.
type completer interface {
	Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*model.CompletionResult, error)
}

// SingleflightService — первый уровень защиты от лавины промахов (cache stampede):
// одновременные запросы с одинаковым ключом (та же модель и тот же текст последнего
// user-сообщения) обрабатываются одним вызовом сервиса. Первый запрос (ведущий) выполняет
// всю цепочку «эмбеддинг → поиск → LLM → запись в кэш», остальные (ведомые) ждут его
// результата и получают копию ответа.
//
// Общее вычисление выполняется в контексте, отвязанном от запроса ведущего, со своим
// таймаутом: если клиент ведущего отключится, ведомые всё равно получат ответ, а ответ
// попадёт в кэш. Ошибка вычисления передаётся всем его участникам и не запоминается:
// следующий запрос с тем же ключом начнёт новое вычисление.
type SingleflightService struct {
	next    completer
	metrics dep.Metrics
	timeout time.Duration
	group   singleflight.Group
	wg      sync.WaitGroup // участники вычислений, которые ещё не завершились
}

// NewSingleflightService оборачивает сервис next. timeout ограничивает одно общее вычисление.
func NewSingleflightService(next completer, metrics dep.Metrics, timeout time.Duration) *SingleflightService {
	return &SingleflightService{next: next, metrics: metrics, timeout: timeout}
}

// flight — результат общего вычисления вместе с токеном ведущего: по нему каждый
// участник узнаёт, выполнялась ли функция именно его вызова.
type flight struct {
	res    *model.CompletionResult
	leader *byte
}

// Complete обрабатывает запрос, объединяя его с одновременными запросами с тем же ключом.
// Метрики попадания и промаха ведущего записывает обёрнутый сервис, метрики ведомых — эта обёртка.
func (s *SingleflightService) Complete(ctx context.Context, req *dto.ChatCompletionRequest) (*model.CompletionResult, error) {
	key, ok := flightKey(req)
	if !ok {
		// Стриминг и запросы без user-сообщения сервис отклонит сам; объединять их незачем.
		return s.next.Complete(ctx, req)
	}

	start := time.Now()
	me := new(byte)
	fn := func() (any, error) {
		fctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), s.timeout)
		defer cancel()
		res, err := s.next.Complete(fctx, req)
		return flight{res: res, leader: me}, err
	}

	// Участник ждёт вычисления в своей горутине: если клиент отключится, горутина дождётся
	// конца вычисления, и Wait при остановке сервера учтёт его.
	results := make(chan singleflight.Result, 1)
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		v, err, shared := s.group.Do(key, fn)
		results <- singleflight.Result{Val: v, Err: err, Shared: shared}
	}()

	select {
	case r := <-results:
		f, _ := r.Val.(flight)
		if f.leader == me {
			return f.res, r.Err
		}
		s.metrics.RecordCoalesced(observability.CoalescedExact)
		if r.Err != nil {
			return nil, r.Err
		}
		return shareResult(f.res, f.res.Similarity, time.Since(start), s.metrics), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Wait ждёт завершения всех начатых вычислений, в том числе тех, чьи клиенты уже отключились.
// Вызывается при остановке сервера, когда новые запросы уже не принимаются.
func (s *SingleflightService) Wait(ctx context.Context) error {
	return waitGroup(ctx, &s.wg)
}

// flightKey — ключ single-flight: хеш имени модели и нормализованного (без лишних пробелов)
// текста последнего user-сообщения, κ(q) = hash(model ‖ normalize(q)). Кэш сопоставляет запросы
// тоже только по последнему user-сообщению, поэтому объединение не меняет того, какой ответ
// получит клиент. ok = false для запросов, которые сервис отклонит.
func flightKey(req *dto.ChatCompletionRequest) (string, bool) {
	if req.Stream {
		return "", false
	}
	msg, ok := lastUserMessage(req.Messages)
	if !ok {
		return "", false
	}
	h := sha256.New()
	h.Write([]byte(req.Model))
	h.Write([]byte{0})
	h.Write([]byte(strings.Join(strings.Fields(msg), " ")))
	return hex.EncodeToString(h.Sum(nil)), true
}

// shareResult готовит ответ ведомому: копию результата с отметкой Shared и сходством sim
// с запросом ведущего. Ведомый вычисления, закончившегося попаданием в кэш, учитывается
// как попадание, а вычисления с обращением к LLM — как общий ответ.
func shareResult(res *model.CompletionResult, sim float32, elapsed time.Duration, metrics dep.Metrics) *model.CompletionResult {
	out := *res
	if res.Response != nil {
		resp := *res.Response
		out.Response = &resp
	}
	out.Shared = true
	out.Similarity = sim
	if out.CacheHit {
		metrics.RecordHit(elapsed)
	} else {
		metrics.RecordShared(elapsed)
	}
	return &out
}

// waitGroup ждёт wg не дольше, чем живёт ctx.
func waitGroup(ctx context.Context, wg *sync.WaitGroup) error {
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
