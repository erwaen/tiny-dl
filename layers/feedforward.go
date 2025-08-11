package layers

import (
	"math/rand"
	"sync"
	"time"

	"github.com/erwaen/tiny-dl/activations"
)

type FeedForwardLayer struct {
	Weights [][]float64
	Bias    []float64
	Inputs  []float64
	Outputs []float64
}

func NewFeedForwardLayer(inputSize, outputSize int, seed ...int64) *FeedForwardLayer {
	var rng *rand.Rand
	if len(seed) > 0 {
		rng = rand.New(rand.NewSource(seed[0]))
	} else {
		rng = rand.New(rand.NewSource(time.Now().UnixNano()))
	}

	weights := make([][]float64, outputSize)
	for i := range weights {
		weights[i] = make([]float64, inputSize)
		for j := range weights[i] {
			weights[i][j] = rng.NormFloat64() * 0.01 // low random values
		}
	}

	bias := make([]float64, outputSize)

	return &FeedForwardLayer{
		Weights: weights,
		Bias:    bias,
	}
}

func (l *FeedForwardLayer) ForwardPass(inputs []float64) []float64 {
	l.Inputs = inputs
	outputs := make([]float64, len(l.Weights))

	var wg sync.WaitGroup
	wg.Add(len(l.Weights))

	for i := range l.Weights {
		go func(i int) {
			defer wg.Done()

			sum := l.Bias[i]
			for j, w := range l.Weights[i] {
				sum += w * inputs[j]
			}

			outputs[i] = activations.Gelu(sum)
		}(i)
	}

	wg.Wait()

	l.Outputs = outputs
	return outputs
}
