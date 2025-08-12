package models

import (
	"github.com/erwaen/tiny-dl/layers"
)

type Model struct {
	Layers []layers.Layer
}

func (m *Model) ForwardPass(inputs []float64) []float64 {
	out := inputs
	for _, layer := range m.Layers {
		out = layer.ForwardPass(out)
	}
	return out
}

func (m *Model) BackwardPass(gradients []float64) {
	for i := len(m.Layers) - 1; i>=0; i--{
		gradients = m.Layers[i].BackwardPass(gradients)
	}
}
