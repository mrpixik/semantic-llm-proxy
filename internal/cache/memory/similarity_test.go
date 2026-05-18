package memory

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCosineSimilarity_IdenticalVectors(t *testing.T) {
	v := []float32{1, 2, 3}
	got := cosineSimilarity(v, v)
	assert.InDelta(t, 1.0, got, 1e-6)
}

func TestCosineSimilarity_OppositeVectors(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{-1, 0, 0}
	got := cosineSimilarity(a, b)
	assert.InDelta(t, -1.0, got, 1e-6)
}

func TestCosineSimilarity_OrthogonalVectors(t *testing.T) {
	a := []float32{1, 0}
	b := []float32{0, 1}
	got := cosineSimilarity(a, b)
	assert.InDelta(t, 0.0, got, 1e-6)
}

func TestCosineSimilarity_KnownAngle(t *testing.T) {
	// 45° → cos(45°) ≈ 0.7071
	a := []float32{1, 0}
	b := []float32{1, 1}
	got := cosineSimilarity(a, b)
	want := float32(math.Cos(math.Pi / 4))
	assert.InDelta(t, want, got, 1e-5)
}

func TestCosineSimilarity_ZeroVector(t *testing.T) {
	a := []float32{0, 0, 0}
	b := []float32{1, 2, 3}
	assert.Equal(t, float32(0), cosineSimilarity(a, b))
	assert.Equal(t, float32(0), cosineSimilarity(b, a))
}

func TestCosineSimilarity_EmptyVectors(t *testing.T) {
	assert.Equal(t, float32(0), cosineSimilarity(nil, nil))
	assert.Equal(t, float32(0), cosineSimilarity([]float32{}, []float32{}))
}

func TestCosineSimilarity_LengthMismatch(t *testing.T) {
	assert.Equal(t, float32(0), cosineSimilarity([]float32{1, 2}, []float32{1, 2, 3}))
}
