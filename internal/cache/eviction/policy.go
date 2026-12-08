// Package eviction — стратегии вытеснения записей семантического кэша.
//
// Политика решает две задачи: какую запись удалить, когда кэш заполнен (Victim),
// и какие записи устарели по сроку жизни (Expired). Сами записи хранит хранилище;
// политика знает только их ID и время событий. Реализации не потокобезопасны:
// синхронизацию обеспечивает хранилище.
package eviction

import (
	"errors"
	"fmt"
	"time"
)

// Имена политик (значения CACHE_EVICTION_POLICY).
const (
	FIFO   = "fifo"   // вытесняется самая старая запись
	LRU    = "lru"    // вытесняется запись, к которой дольше всех не обращались
	TTL    = "ttl"    // запись живёт TTL с момента создания; при переполнении — как FIFO
	Hybrid = "hybrid" // TTL + вытеснение по взвешенной оценке возраста, простоя и частоты
)

// Names — все поддерживаемые политики.
func Names() []string { return []string{FIFO, LRU, TTL, Hybrid} }

// Причины вытеснения для метрик.
const (
	ReasonCapacity = "capacity" // кэш переполнен
	ReasonExpired  = "expired"  // истёк срок жизни
)

// Recorder учитывает вытеснения (реализуется сборщиком метрик).
type Recorder interface {
	RecordEviction(reason string, n int)
}

// Policy — стратегия вытеснения.
type Policy interface {
	// Name — имя политики.
	Name() string
	// TTL — срок жизни записи; 0, если политика время жизни не ограничивает.
	TTL() time.Duration
	// Add регистрирует запись, созданную в момент created. Повторный Add того же ID
	// регистрирует запись заново.
	Add(id string, created time.Time)
	// Touch отмечает попадание в запись в момент now. Неизвестный ID игнорируется.
	Touch(id string, now time.Time)
	// Remove забывает запись, удалённую по любой причине.
	Remove(id string)
	// Victim — запись, которую следует вытеснить при переполнении. Политика её не удаляет:
	// хранилище удаляет запись и вызывает Remove.
	Victim() (string, bool)
	// Expired — записи, срок жизни которых истёк к моменту now, в порядке создания.
	Expired(now time.Time) []string
	// Len — число отслеживаемых записей.
	Len() int
}

// Weights — веса компонент оценки гибридной политики.
type Weights struct {
	TTL float64 // возраст записи (время с создания), доля от TTL
	LRU float64 // простой (время с последнего обращения), доля от TTL
	LFU float64 // редкость обращений: 1 / (1 + число попаданий)
}

// Config — параметры политики.
type Config struct {
	Policy  string
	TTL     time.Duration // обязателен для ttl и hybrid
	Weights Weights       // только для hybrid
}

// Validate проверяет согласованность параметров.
func (c Config) Validate() error {
	switch c.Policy {
	case FIFO, LRU:
		return nil
	case TTL:
		if c.TTL <= 0 {
			return fmt.Errorf("policy %q needs a positive TTL, got %s", c.Policy, c.TTL)
		}
		return nil
	case Hybrid:
		if c.TTL <= 0 {
			return fmt.Errorf("policy %q needs a positive TTL, got %s", c.Policy, c.TTL)
		}
		w := c.Weights
		if w.TTL < 0 || w.LRU < 0 || w.LFU < 0 {
			return fmt.Errorf("hybrid weights must be non-negative, got %+v", w)
		}
		if w.TTL+w.LRU+w.LFU == 0 {
			return errors.New("hybrid weights must not all be zero")
		}
		return nil
	default:
		return fmt.Errorf("unknown eviction policy %q (want one of %v)", c.Policy, Names())
	}
}

// New создаёт политику по конфигурации.
func New(cfg Config) (Policy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	switch cfg.Policy {
	case FIFO:
		return newOrdered(FIFO, 0), nil
	case LRU:
		return newLRU(), nil
	case TTL:
		return newOrdered(TTL, cfg.TTL), nil
	default: // Hybrid
		return newHybrid(cfg.TTL, cfg.Weights), nil
	}
}

// HybridScore — оценка «вытесняемости» записи в момент now: чем больше, тем раньше запись вытесняется.
//
//	S(e, t) = wTTL·(t − c)/T + wLRU·(t − a)/T + wLFU/(1 + h),
//
// где c — время создания, a — время последнего обращения, h — число попаданий, T — TTL.
func HybridScore(created, lastAccess time.Time, hits int64, now time.Time, ttl time.Duration, w Weights) float64 {
	t := seconds(ttl)
	return w.TTL*seconds(now.Sub(created))/t + w.LRU*seconds(now.Sub(lastAccess))/t + w.LFU/(1+float64(hits))
}

// HybridKey — не зависящая от текущего момента часть оценки:
//
//	S(e, t) = K(e) + (wTTL + wLRU)·t/T,  K(e) = wLFU/(1 + h) − (wTTL·c + wLRU·a)/T.
//
// Второе слагаемое одинаково для всех записей, поэтому порядок записей по S в любой момент
// совпадает с порядком по K, а K меняется только при попадании. Это позволяет держать
// записи в куче (O(log n) на операцию) вместо пересчёта оценок всех записей (O(n)).
func HybridKey(created, lastAccess time.Time, hits int64, ttl time.Duration, w Weights) float64 {
	t := seconds(ttl)
	return w.LFU/(1+float64(hits)) - (w.TTL*unixSeconds(created)+w.LRU*unixSeconds(lastAccess))/t
}

func seconds(d time.Duration) float64 { return d.Seconds() }

func unixSeconds(t time.Time) float64 { return float64(t.UnixNano()) / 1e9 }
