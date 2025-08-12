package activations

import "math"


const (
	k = 0.7978845608 //k = math.Sqrt(2.0 / math.Pi) // √(2/π)
	a = 0.044715
)

func Gelu(x float64) float64 {
	return 0.5 * x * (1.0 + math.Tanh(k*(x+a*math.Pow(x, 3))))
}

func GeluPrime(x float64) float64 {
	u := k * (x + a*math.Pow(x, 3))
	tanhU := math.Tanh(u)
	sech2U := 1 - tanhU*tanhU
	return 0.5*(1+tanhU) + 0.5*x*sech2U*k*(1+3*a*x*x)
}
