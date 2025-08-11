package main

import (
	"fmt"
	"github.com/erwaen/tiny-dl/layers"
)

func main() {
	seed := int64(42) 
	inputs := []float64{0.3, 0.4, 0.3}
	firstHidden := layers.NewFeedForwardLayer(3, 4, seed)
	output := firstHidden.ForwardPass(inputs)
	fmt.Println(output)
}
