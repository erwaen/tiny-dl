package activations

import "math"


// using the approximation of math.Erf (0.044715) to make it faster
func Gelu(x float64) float64 {
	return 0.5 * x * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(x+0.044715*math.Pow(x, 3))))
}
