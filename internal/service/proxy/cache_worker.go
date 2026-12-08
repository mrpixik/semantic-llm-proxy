package proxy

import (
	"context"
	"sync"

	"semantic-llm-proxy/internal/domain/model"
	"semantic-llm-proxy/internal/service/dep"
)

// lookupMetrics — длина очереди к воркерам поиска (pending_cache_lookups в /stats).
type lookupMetrics interface {
	AddPendingLookups(delta int)
}

// CacheWorkers — пул горутин, выполняющих поиск в кэше. Запрос кладёт задание в буферизованный
// канал и ждёт ответа; поиск выполняет один из воркеров. Число воркеров ограничивает число
// одновременных поисков в Qdrant: при всплеске нагрузки запросы ждут в очереди прокси, а не
// перегружают базу, и длина очереди видна в метриках. Запись (Store) выполняется напрямую:
// она случается только после обращения к LLM, то есть в сотни раз реже поиска.
//
// CacheWorkers реализует dep.CacheStore и подставляется в сервис вместо хранилища.
type CacheWorkers struct {
	store   dep.CacheStore
	metrics lookupMetrics

	jobs chan *lookupJob
	done chan struct{}
	wg   sync.WaitGroup

	// mu упорядочивает постановку заданий и закрытие, как в EmbeddingPool.
	mu     sync.RWMutex
	closed bool
}

type lookupJob struct {
	ctx       context.Context
	embedding []float32
	threshold float32
	res       chan lookupResult // буфер 1: воркер никогда не блокируется на ответе
}

type lookupResult struct {
	match model.CacheMatch
	hit   bool
	err   error
}

// NewCacheWorkers запускает workers воркеров с очередью ёмкостью queue. metrics может быть nil.
func NewCacheWorkers(store dep.CacheStore, metrics lookupMetrics, workers, queue int) *CacheWorkers {
	workers = max(workers, 1)
	w := &CacheWorkers{
		store:   store,
		metrics: metrics,
		jobs:    make(chan *lookupJob, max(queue, 0)),
		done:    make(chan struct{}),
	}
	w.wg.Add(workers)
	for range workers {
		go w.worker()
	}
	return w
}

// Lookup ставит поиск в очередь и ждёт результата. Если ctx отменён раньше, чем
// подошла очередь, поиск не выполняется.
func (w *CacheWorkers) Lookup(ctx context.Context, embedding []float32, threshold float32) (model.CacheMatch, bool, error) {
	job := &lookupJob{ctx: ctx, embedding: embedding, threshold: threshold, res: make(chan lookupResult, 1)}
	if err := w.enqueue(ctx, job); err != nil {
		return model.CacheMatch{}, false, err
	}
	select {
	case r := <-job.res:
		return r.match, r.hit, r.err
	case <-ctx.Done():
		return model.CacheMatch{}, false, ctx.Err()
	}
}

// Store сохраняет запись напрямую, минуя очередь.
func (w *CacheWorkers) Store(ctx context.Context, entry model.CacheEntry) error {
	return w.store.Store(ctx, entry)
}

// Close перестаёт принимать задания, выполняет уже поставленные и ждёт завершения воркеров.
func (w *CacheWorkers) Close() {
	w.mu.Lock()
	if !w.closed {
		w.closed = true
		close(w.done)
	}
	w.mu.Unlock()
	w.wg.Wait()
}

func (w *CacheWorkers) enqueue(ctx context.Context, job *lookupJob) error {
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.closed {
		return ErrPoolClosed
	}
	w.pending(1)
	select {
	case w.jobs <- job:
		return nil
	case <-ctx.Done():
		w.pending(-1)
		return ctx.Err()
	}
}

func (w *CacheWorkers) worker() {
	defer w.wg.Done()
	for {
		select {
		case j := <-w.jobs:
			w.pending(-1)
			w.run(j)
		case <-w.done:
			for {
				select {
				case j := <-w.jobs:
					w.pending(-1)
					w.run(j)
				default:
					return
				}
			}
		}
	}
}

func (w *CacheWorkers) run(j *lookupJob) {
	if err := j.ctx.Err(); err != nil {
		j.res <- lookupResult{err: err}
		return
	}
	m, hit, err := w.store.Lookup(j.ctx, j.embedding, j.threshold)
	j.res <- lookupResult{match: m, hit: hit, err: err}
}

func (w *CacheWorkers) pending(delta int) {
	if w.metrics != nil {
		w.metrics.AddPendingLookups(delta)
	}
}
