package qdrant

import (
	"context"
	"log/slog"

	qc "github.com/qdrant/go-client/qdrant"

	"semantic-llm-proxy/internal/domain/model"
)

// touchBatch — предел обновлений, которые воркер забирает из очереди за один проход.
const touchBatch = 256

// touchOp — обновление статистики обращений к записи или барьер Flush (flushed != nil).
type touchOp struct {
	entry   model.CacheEntry // ID, время создания и новые время обращения и счётчик
	flushed chan struct{}    // закрывается, когда применены все обновления, поставленные до барьера
}

// Фоновое обновление статистики обращений.
//
// При попадании нужно записать в payload время обращения, счётчик и ключ вытеснения.
// Синхронная запись добавляет к задержке попадания ещё один запрос к Qdrant, поэтому при
// Config.TouchQueue > 0 попадание только кладёт обновление в буферизованный канал, а пишет
// его отдельный воркер. Он забирает всё, что накопилось в очереди, объединяет обновления
// одной записи и отправляет их одним пакетным запросом (UpdateBatch).
//
// Если очередь переполнена, обновление отбрасывается: ответ клиенту важнее точности LRU/LFU.
// Объединение повышает точность счётчика: k попаданий в запись за один проход увеличивают
// его на k, даже если все k поисков прочитали одно и то же старое значение.

// enqueueTouch ставит обновление в очередь без ожидания.
func (s *Store) enqueueTouch(e model.CacheEntry) {
	s.touchMu.RLock()
	defer s.touchMu.RUnlock()
	if s.touchClosed {
		return
	}
	select {
	case s.touches <- touchOp{entry: e}:
	default:
		if n := s.touchesDropped.Add(1); n == 1 || n%1000 == 0 {
			s.log.Warn("qdrant: access stats queue is full, updates dropped", slog.Int64("dropped_total", n))
		}
	}
}

// Flush ждёт, пока применятся все обновления статистики, поставленные в очередь до вызова.
// Без фоновой очереди сразу возвращает nil.
func (s *Store) Flush(ctx context.Context) error {
	if s.touches == nil {
		return nil
	}
	done := make(chan struct{})
	if err := s.sendBarrier(ctx, done); err != nil {
		return err
	}
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *Store) sendBarrier(ctx context.Context, done chan struct{}) error {
	s.touchMu.RLock()
	defer s.touchMu.RUnlock()
	if s.touchClosed {
		close(done) // Close уже применил всё, что было в очереди
		return nil
	}
	select {
	case s.touches <- touchOp{flushed: done}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// TouchesDropped — сколько обновлений статистики отброшено из-за переполненной очереди.
func (s *Store) TouchesDropped() int64 {
	return s.touchesDropped.Load()
}

func (s *Store) touchWorker() {
	defer s.touchWG.Done()
	for {
		select {
		case op := <-s.touches:
			s.applyTouches(s.collectTouches(op))
		case <-s.touchDone:
			for {
				select {
				case op := <-s.touches:
					s.applyTouches(s.collectTouches(op))
				default:
					return
				}
			}
		}
	}
}

// collectTouches добирает к первому обновлению те, что уже стоят в очереди.
func (s *Store) collectTouches(first touchOp) []touchOp {
	ops := []touchOp{first}
	for len(ops) < touchBatch {
		select {
		case op := <-s.touches:
			ops = append(ops, op)
		default:
			return ops
		}
	}
	return ops
}

// applyTouches объединяет обновления одной записи и записывает их одним запросом.
func (s *Store) applyTouches(ops []touchOp) {
	merged := mergeTouches(ops)
	if len(merged) > 0 {
		batch := make([]*qc.PointsUpdateOperation, len(merged))
		for i, e := range merged {
			batch[i] = qc.NewPointsUpdateSetPayload(&qc.PointsUpdateOperation_SetPayload{
				PointsSelector: qc.NewPointsSelector(qc.NewIDUUID(e.ID)),
				Payload:        s.touchPayload(e),
			})
		}
		ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
		// wait=true: к моменту ответа обновления применены, поэтому Flush гарантирует,
		// что следующий выбор жертв их увидит. Задержку клиента это не увеличивает.
		_, err := s.client.UpdateBatch(ctx, &qc.UpdateBatchPoints{
			CollectionName: s.collection,
			Wait:           qc.PtrOf(true),
			Operations:     batch,
		})
		cancel()
		if err != nil {
			s.log.Warn("qdrant: access stats not updated", slog.Int("points", len(merged)), slog.String("err", err.Error()))
		}
	}
	for _, op := range ops {
		if op.flushed != nil {
			close(op.flushed)
		}
	}
}

// mergeTouches сводит обновления одной записи в одно: время обращения — самое позднее,
// счётчик — наибольшее прочитанное значение плюс число попаданий. Каждое обновление несёт
// прочитанное при поиске значение, увеличенное на 1, поэтому k попаданий, прочитавших одно
// и то же значение v, дают v + k, а не v + 1. Порядок записей — порядок первого обновления.
func mergeTouches(ops []touchOp) []model.CacheEntry {
	type acc struct {
		entry   model.CacheEntry
		maxSeen int64 // наибольшее прочитанное значение счётчика (до увеличения)
		hits    int64
	}
	byID := make(map[string]*acc)
	order := make([]string, 0, len(ops))
	for _, op := range ops {
		if op.flushed != nil {
			continue
		}
		e := op.entry
		a, ok := byID[e.ID]
		if !ok {
			byID[e.ID] = &acc{entry: e, maxSeen: e.AccessCount - 1, hits: 1}
			order = append(order, e.ID)
			continue
		}
		a.hits++
		a.maxSeen = max(a.maxSeen, e.AccessCount-1)
		if e.LastAccessAt.After(a.entry.LastAccessAt) {
			a.entry.LastAccessAt = e.LastAccessAt
		}
	}

	out := make([]model.CacheEntry, len(order))
	for i, id := range order {
		a := byID[id]
		a.entry.AccessCount = a.maxSeen + a.hits
		out[i] = a.entry
	}
	return out
}

// touchPayload — поля payload, которые меняются при обращении к записи.
func (s *Store) touchPayload(e model.CacheEntry) map[string]*qc.Value {
	return map[string]*qc.Value{
		fieldLastAccessAt: qc.NewValueInt(e.LastAccessAt.UnixMilli()),
		fieldAccessCount:  qc.NewValueInt(e.AccessCount),
		fieldEvictKey:     qc.NewValueDouble(s.evictKey(e)),
	}
}

// closeTouches перестаёт принимать обновления, применяет накопленные и ждёт воркер.
func (s *Store) closeTouches() {
	if s.touches == nil {
		return
	}
	s.touchMu.Lock()
	if !s.touchClosed {
		s.touchClosed = true
		close(s.touchDone)
	}
	s.touchMu.Unlock()
	s.touchWG.Wait()
}
