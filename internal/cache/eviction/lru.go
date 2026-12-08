package eviction

import (
	"container/list"
	"time"
)

// lru — двусвязный список от давно использованных к недавно использованным плюс map
// для доступа по ID. Попадание переносит запись в конец списка, жертва — начало списка.
// Все операции — O(1).
type lru struct {
	order *list.List // значения — ID записей
	items map[string]*list.Element
}

func newLRU() *lru {
	return &lru{order: list.New(), items: make(map[string]*list.Element)}
}

func (p *lru) Name() string       { return LRU }
func (p *lru) TTL() time.Duration { return 0 }
func (p *lru) Len() int           { return len(p.items) }

func (p *lru) Add(id string, _ time.Time) {
	p.Remove(id)
	p.items[id] = p.order.PushBack(id)
}

func (p *lru) Touch(id string, _ time.Time) {
	if el, ok := p.items[id]; ok {
		p.order.MoveToBack(el)
	}
}

func (p *lru) Remove(id string) {
	if el, ok := p.items[id]; ok {
		p.order.Remove(el)
		delete(p.items, id)
	}
}

func (p *lru) Victim() (string, bool) {
	front := p.order.Front()
	if front == nil {
		return "", false
	}
	return front.Value.(string), true
}

func (p *lru) Expired(time.Time) []string { return nil }
