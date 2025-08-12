package main

import (
	"fmt"
	"github.com/erwaen/tiny-dl/layers"
	"github.com/erwaen/tiny-dl/loss-functions"
	"github.com/erwaen/tiny-dl/models"
	"math"
	"math/rand"
	"time"
)

func makeXORData(n int) ([][]float64, [][]float64) {
	x := make([][]float64, n)
	y := make([][]float64, n)
	for i := 0; i < n; i++ {
		a := float64(rand.Intn(2))
		b := float64(rand.Intn(2))
		x[i] = []float64{a, b}
		y[i] = []float64{math.Mod(a+b, 2)} // XOR
	}
	return x, y
}
func main() {
	rand.Seed(time.Now().UnixNano())

	// Create dataset
	xTrain, yTrain := makeXORData(200)
	xVal, yVal := makeXORData(50)

	// Build model with two feedforward layers
	lr := 0.1
	model := models.Model{
		Layers: []layers.Layer{
			layers.NewFeedForwardLayer(2, 8, lr), // 2 -> 8
			layers.NewFeedForwardLayer(8, 1, lr), // 8 -> 1
		},
	}

	fmt.Println("Before training")
	// 0 and 0 -> 0
	fmt.Printf("model prediction for input 0 and 0: ")
	res:= model.ForwardPass([]float64{0,0})
	fmt.Printf("%f\n",res)

	// 0 and 1 -> 1
	fmt.Printf("model prediction for input 0 and 1: ")
	res= model.ForwardPass([]float64{0,1})
	fmt.Printf("%f\n",res)

	// 1 and 0 -> 1
	fmt.Printf("model prediction for input 1 and 0: ")
	res= model.ForwardPass([]float64{1,0})
	fmt.Printf("%f\n",res)

	// 1 and 1 ->0 
	fmt.Printf("model prediction for input 1 and 1: ")
	res= model.ForwardPass([]float64{1,1})
	fmt.Printf("%f\n",res)

	epochs := 50
	for epoch := 1; epoch <= epochs; epoch++ {
		trainLoss := 0.0

		for i := range xTrain {
			pred := model.ForwardPass(xTrain[i])

			// Loss and gradient
			loss, grad := lossfunctions.MSELoss(yTrain[i], pred)
			trainLoss += loss

			// Backward pass
			model.BackwardPass(grad)
		}
		trainLoss /= float64(len(xTrain))

		// Validation
		valLoss := 0.0
		for i := range xVal {
			pred := model.ForwardPass(xVal[i])
			loss, _ := lossfunctions.MSELoss(yVal[i], pred)
			valLoss += loss
		}
		valLoss /= float64(len(xVal))

		fmt.Printf("Epoch %d: Train Loss = %.4f, Val Loss = %.4f\n", epoch, trainLoss, valLoss)
	}
	

	// 0 and 0 -> 0
	fmt.Printf("model prediction for input 0 and 0: ")
	res= model.ForwardPass([]float64{0,0})
	fmt.Printf("%f\n",res)

	// 0 and 1 -> 1
	fmt.Printf("model prediction for input 0 and 1: ")
	res= model.ForwardPass([]float64{0,1})
	fmt.Printf("%f\n",res)

	// 1 and 0 -> 1
	fmt.Printf("model prediction for input 1 and 0: ")
	res= model.ForwardPass([]float64{1,0})
	fmt.Printf("%f\n",res)

	// 1 and 1 ->0 
	fmt.Printf("model prediction for input 1 and 1: ")
	res= model.ForwardPass([]float64{1,1})
	fmt.Printf("%f\n",res)

}
