package eviction

import (
	"container/list"
	"time"
)

// ordered — записи в порядке создания: политика TTL (ttl > 0) и её частный случай FIFO (ttl = 0).
// При едином TTL записи истекают в том же порядке, в каком созданы, поэтому
// и жертва при переполнении, и истёкшие записи берутся с начала списка.
// Все операции — O(1), Expired — O(k) для k истёкших записей.
type ordered struct {
	name  string
	ttl   time.Duration
	order *list.List // элементы *orderedItem, от старых к новым
	items map[string]*list.Element
}

type orderedItem struct {
	id      string
	created time.Time
}

func newOrdered(name string, ttl time.Duration) *ordered {
	return &ordered{name: name, ttl: ttl, order: list.New(), items: make(map[string]*list.Element)}
}

func (p *ordered) Name() string       { return p.name }
func (p *ordered) TTL() time.Duration { return p.ttl }
func (p *ordered) Len() int           { return len(p.items) }

func (p *ordered) Add(id string, created time.Time) {
	p.Remove(id)
	p.items[id] = p.order.PushBack(&orderedItem{id: id, created: created})
}

// Touch не меняет порядок: для FIFO и TTL обращения значения не имеют.
func (p *ordered) Touch(string, time.Time) {}

func (p *ordered) Remove(id string) {
	if el, ok := p.items[id]; ok {
		p.order.Remove(el)
		delete(p.items, id)
	}
}

func (p *ordered) Victim() (string, bool) {
	front := p.order.Front()
	if front == nil {
		return "", false
	}
	return front.Value.(*orderedItem).id, true
}

func (p *ordered) Expired(now time.Time) []string {
	if p.ttl <= 0 {
		return nil
	}
	var expired []string
	for el := p.order.Front(); el != nil; el = el.Next() {
		it := el.Value.(*orderedItem)
		if now.Sub(it.created) < p.ttl {
			break
		}
		expired = append(expired, it.id)
	}
	return expired
}
