package layers

type Layer interface {
	ForwardPass(inputs []float64) []float64
	BackwardPass(gradients []float64) []float64
}
