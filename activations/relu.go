package activations

import "math"

func Relu(x float64) float64 {
	return math.Max(0, x)
}
