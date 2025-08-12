package lossfunctions

func MSELoss(yTrue, yPred []float64) (float64, []float64) {
	grad := make([]float64, len(yTrue))
	sum := 0.0
	for i := range yTrue {
		diff := yPred[i] - yTrue[i]
		sum += diff * diff
		grad[i] = 2 * diff / float64(len(yTrue))
	}
	return sum / float64(len(yTrue)), grad
}
