package eviction

import (
	"container/heap"
	"container/list"
	"time"
)

// hybrid — вытеснение по оценке HybridScore плюс TTL.
//
// Записи лежат в max-куче по ключу HybridKey, который не зависит от текущего момента
// и меняется только при попадании, поэтому Victim — O(1), Add/Touch/Remove — O(log n).
// Для поиска истёкших записей отдельно хранится список в порядке создания.
type hybrid struct {
	ttl     time.Duration
	weights Weights
	heap    keyHeap
	byID    map[string]*hybridItem
	created *list.List // значения — *hybridItem, от старых к новым
}

type hybridItem struct {
	id         string
	created    time.Time
	lastAccess time.Time
	hits       int64
	key        float64
	index      int           // позиция в куче
	createdEl  *list.Element // элемент в списке created
}

func newHybrid(ttl time.Duration, w Weights) *hybrid {
	return &hybrid{ttl: ttl, weights: w, byID: make(map[string]*hybridItem), created: list.New()}
}

func (p *hybrid) Name() string       { return Hybrid }
func (p *hybrid) TTL() time.Duration { return p.ttl }
func (p *hybrid) Len() int           { return len(p.byID) }

func (p *hybrid) Add(id string, created time.Time) {
	p.Remove(id)
	it := &hybridItem{id: id, created: created, lastAccess: created}
	it.key = HybridKey(it.created, it.lastAccess, it.hits, p.ttl, p.weights)
	it.createdEl = p.created.PushBack(it)
	p.byID[id] = it
	heap.Push(&p.heap, it)
}

func (p *hybrid) Touch(id string, now time.Time) {
	it, ok := p.byID[id]
	if !ok {
		return
	}
	it.hits++
	it.lastAccess = now
	it.key = HybridKey(it.created, it.lastAccess, it.hits, p.ttl, p.weights)
	heap.Fix(&p.heap, it.index)
}

func (p *hybrid) Remove(id string) {
	it, ok := p.byID[id]
	if !ok {
		return
	}
	heap.Remove(&p.heap, it.index)
	p.created.Remove(it.createdEl)
	delete(p.byID, id)
}

func (p *hybrid) Victim() (string, bool) {
	if len(p.heap) == 0 {
		return "", false
	}
	return p.heap[0].id, true
}

func (p *hybrid) Expired(now time.Time) []string {
	var expired []string
	for el := p.created.Front(); el != nil; el = el.Next() {
		it := el.Value.(*hybridItem)
		if now.Sub(it.created) < p.ttl {
			break
		}
		expired = append(expired, it.id)
	}
	return expired
}

// keyHeap — max-куча по ключу; при равных ключах раньше вытесняется более старая запись.
type keyHeap []*hybridItem

func (h keyHeap) Len() int { return len(h) }

func (h keyHeap) Less(i, j int) bool {
	if h[i].key != h[j].key {
		return h[i].key > h[j].key
	}
	return h[i].created.Before(h[j].created)
}

func (h keyHeap) Swap(i, j int) {
	h[i], h[j] = h[j], h[i]
	h[i].index = i
	h[j].index = j
}

func (h *keyHeap) Push(x any) {
	it := x.(*hybridItem)
	it.index = len(*h)
	*h = append(*h, it)
}

func (h *keyHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	old[n-1] = nil
	it.index = -1
	*h = old[:n-1]
	return it
}
