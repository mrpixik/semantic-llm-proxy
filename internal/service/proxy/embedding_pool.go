package proxy

import (
	"context"
	"errors"
	"sync"
	"time"

	"semantic-llm-proxy/internal/domain/errors/service"
)

// ErrPoolClosed — пул остановлен и новые задания не принимает.
var ErrPoolClosed = errors.New("worker pool is closed")

// BatchEmbedder строит эмбеддинги нескольких текстов одним запросом к модели.
type BatchEmbedder interface {
	EmbedBatch(ctx context.Context, texts []string) ([][]float32, error)
}

// embeddingMetrics — метрики пула: очередь и размер отправленных пакетов.
type embeddingMetrics interface {
	AddPendingEmbeddings(delta int)
	RecordEmbeddingBatch(size int)
}

// EmbeddingPoolConfig — параметры пула эмбеддингов.
type EmbeddingPoolConfig struct {
	Workers  int           // горутины, отправляющие пакеты; одновременно в модели не больше Workers пакетов
	Queue    int           // ёмкость буферизованного канала заданий
	MaxBatch int           // предел текстов в пакете
	MaxWait  time.Duration // сколько ждать заполнения пакета; 0 — брать только то, что уже в очереди
	Timeout  time.Duration // таймаут одного пакетного запроса к модели
}

// EmbeddingPool объединяет одновременные запросы эмбеддингов в пакеты (request pooling).
// Запросы приходят в буферизованный канал; воркер забирает первое задание и добирает к нему
// следующие, пока пакет не заполнится или не истечёт MaxWait, и отправляет пакет одним
// запросом к модели. При MaxWait = 0 воркер берёт только задания, уже стоящие в очереди:
// одиночный запрос уходит сразу и не ждёт попутчиков, а под нагрузкой, пока воркеры заняты
// предыдущими пакетами, очередь копится и следующий пакет получается крупнее.
//
// Пул реализует dep.EmbeddingProvider и подставляется в сервис вместо клиента модели.
type EmbeddingPool struct {
	embedder BatchEmbedder
	metrics  embeddingMetrics
	cfg      EmbeddingPoolConfig

	jobs chan *embedJob
	done chan struct{}
	wg   sync.WaitGroup

	// mu упорядочивает постановку заданий и закрытие: задание, принятое в очередь,
	// попадает в неё до закрытия done, и воркеры обработают его при остановке.
	mu     sync.RWMutex
	closed bool
}

type embedJob struct {
	ctx  context.Context
	text string
	res  chan embedResult // буфер 1: воркер никогда не блокируется на ответе
}

type embedResult struct {
	vec []float32
	err error
}

// NewEmbeddingPool запускает воркеры пула. metrics может быть nil.
func NewEmbeddingPool(embedder BatchEmbedder, metrics embeddingMetrics, cfg EmbeddingPoolConfig) *EmbeddingPool {
	cfg.Workers = max(cfg.Workers, 1)
	cfg.Queue = max(cfg.Queue, 0)
	cfg.MaxBatch = max(cfg.MaxBatch, 1)
	if cfg.Timeout <= 0 {
		cfg.Timeout = 10 * time.Second
	}
	p := &EmbeddingPool{
		embedder: embedder,
		metrics:  metrics,
		cfg:      cfg,
		jobs:     make(chan *embedJob, cfg.Queue),
		done:     make(chan struct{}),
	}
	p.wg.Add(cfg.Workers)
	for range cfg.Workers {
		go p.worker()
	}
	return p
}

// Embed ставит текст в очередь и ждёт его эмбеддинг. Если ctx отменён раньше, чем
// подошла очередь, текст в модель не отправляется.
func (p *EmbeddingPool) Embed(ctx context.Context, text string) ([]float32, error) {
	job := &embedJob{ctx: ctx, text: text, res: make(chan embedResult, 1)}
	if err := p.enqueue(ctx, job); err != nil {
		return nil, err
	}
	select {
	case r := <-job.res:
		return r.vec, r.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (p *EmbeddingPool) enqueue(ctx context.Context, job *embedJob) error {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed {
		return ErrPoolClosed
	}
	p.pending(1)
	select {
	case p.jobs <- job:
		return nil
	case <-ctx.Done():
		p.pending(-1)
		return ctx.Err()
	}
}

// Close перестаёт принимать задания, дорабатывает уже поставленные в очередь и ждёт
// завершения воркеров. Вызывается после остановки HTTP-сервера.
func (p *EmbeddingPool) Close() {
	p.mu.Lock()
	if !p.closed {
		p.closed = true
		close(p.done)
	}
	p.mu.Unlock()
	p.wg.Wait()
}

func (p *EmbeddingPool) worker() {
	defer p.wg.Done()
	for {
		select {
		case first := <-p.jobs:
			p.pending(-1)
			p.process(p.collect(first))
		case <-p.done:
			p.drain()
			return
		}
	}
}

// collect добирает к первому заданию следующие, пока пакет не заполнится или не истечёт MaxWait.
func (p *EmbeddingPool) collect(first *embedJob) []*embedJob {
	batch := []*embedJob{first}
	if p.cfg.MaxWait <= 0 {
		for len(batch) < p.cfg.MaxBatch {
			select {
			case j := <-p.jobs:
				p.pending(-1)
				batch = append(batch, j)
			default:
				return batch
			}
		}
		return batch
	}

	timer := time.NewTimer(p.cfg.MaxWait)
	defer timer.Stop()
	for len(batch) < p.cfg.MaxBatch {
		select {
		case j := <-p.jobs:
			p.pending(-1)
			batch = append(batch, j)
		case <-timer.C:
			return batch
		case <-p.done:
			return batch
		}
	}
	return batch
}

// drain обрабатывает задания, оставшиеся в очереди после Close.
func (p *EmbeddingPool) drain() {
	for {
		select {
		case first := <-p.jobs:
			p.pending(-1)
			p.process(p.collect(first))
		default:
			return
		}
	}
}

// process отправляет пакет в модель и раздаёт векторы. Задания, чьи клиенты уже ушли,
// из пакета исключаются.
func (p *EmbeddingPool) process(batch []*embedJob) {
	live := batch[:0]
	for _, j := range batch {
		if err := j.ctx.Err(); err != nil {
			j.res <- embedResult{err: err}
			continue
		}
		live = append(live, j)
	}
	if len(live) == 0 {
		return
	}

	texts := make([]string, len(live))
	for i, j := range live {
		texts[i] = j.text
	}

	vecs, err := p.embed(texts)
	if err != nil && len(live) > 1 && errors.Is(err, service.ErrInvalidRequest) {
		// Модель отклонила пакет — возможно, из-за одного текста. Повторяем по одному,
		// чтобы ошибка досталась только своему запросу, а не всем соседям по пакету.
		for _, j := range live {
			v, err := p.embed([]string{j.text})
			if err != nil {
				j.res <- embedResult{err: err}
				continue
			}
			j.res <- embedResult{vec: v[0]}
		}
		return
	}

	for i, j := range live {
		if err != nil {
			j.res <- embedResult{err: err}
			continue
		}
		j.res <- embedResult{vec: vecs[i]}
	}
}

// embed отправляет пакет в модель. Пакет общий для нескольких запросов, поэтому
// отправляется в своём контексте: отмена одного запроса не срывает эмбеддинги остальных.
func (p *EmbeddingPool) embed(texts []string) ([][]float32, error) {
	ctx, cancel := context.WithTimeout(context.Background(), p.cfg.Timeout)
	defer cancel()
	vecs, err := p.embedder.EmbedBatch(ctx, texts)
	if p.metrics != nil {
		p.metrics.RecordEmbeddingBatch(len(texts))
	}
	if err == nil && len(vecs) != len(texts) {
		err = service.ErrEmbeddingUnavailable
	}
	return vecs, err
}

func (p *EmbeddingPool) pending(delta int) {
	if p.metrics != nil {
		p.metrics.AddPendingEmbeddings(delta)
	}
}
