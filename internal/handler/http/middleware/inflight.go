package middleware

import "net/http"

// InFlightTracker учитывает запросы, которые обрабатываются сейчас.
type InFlightTracker interface {
	RequestStarted()
	RequestFinished()
}

// WithInFlight отмечает начало и конец обработки каждого запроса: из этих отметок
// складываются метрики current_in_flight_requests и peak_concurrency в /stats.
// Запрос считается завершённым и тогда, когда обработчик паникует.
func WithInFlight(t InFlightTracker) func(next http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.RequestStarted()
			defer t.RequestFinished()
			next.ServeHTTP(w, r)
		})
	}
}
