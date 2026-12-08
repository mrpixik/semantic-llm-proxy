package vecmath

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCosine_IdenticalVectors(t *testing.T) {
	v := []float32{1, 2, 3}
	got := Cosine(v, v)
	assert.InDelta(t, 1.0, got, 1e-6)
}

func TestCosine_OppositeVectors(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{-1, 0, 0}
	got := Cosine(a, b)
	assert.InDelta(t, -1.0, got, 1e-6)
}

func TestCosine_OrthogonalVectors(t *testing.T) {
	a := []float32{1, 0}
	b := []float32{0, 1}
	got := Cosine(a, b)
	assert.InDelta(t, 0.0, got, 1e-6)
}

func TestCosine_KnownAngle(t *testing.T) {
	// 45° → cos(45°) ≈ 0.7071
	a := []float32{1, 0}
	b := []float32{1, 1}
	got := Cosine(a, b)
	want := float32(math.Cos(math.Pi / 4))
	assert.InDelta(t, want, got, 1e-5)
}

func TestCosine_ZeroVector(t *testing.T) {
	a := []float32{0, 0, 0}
	b := []float32{1, 2, 3}
	assert.Equal(t, float32(0), Cosine(a, b))
	assert.Equal(t, float32(0), Cosine(b, a))
}

func TestCosine_EmptyVectors(t *testing.T) {
	assert.Equal(t, float32(0), Cosine(nil, nil))
	assert.Equal(t, float32(0), Cosine([]float32{}, []float32{}))
}

func TestCosine_LengthMismatch(t *testing.T) {
	assert.Equal(t, float32(0), Cosine([]float32{1, 2}, []float32{1, 2, 3}))
}
