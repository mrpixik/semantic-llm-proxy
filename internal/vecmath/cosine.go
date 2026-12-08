// Package vecmath — операции над векторами эмбеддингов.
package vecmath

import "math"

// Cosine вычисляет косинусное сходство двух векторов одинаковой размерности.
// Возвращает 0 если один из векторов нулевой или длины не совпадают.
func Cosine(a, b []float32) float32 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}

	var dot, normA, normB float32
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return float32(dot / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB)))))
}
