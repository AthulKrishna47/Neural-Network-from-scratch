from layers import Dense
from activations import reLU, sigmoid, softmax, tanh
from activations import reLU_backward, sigmoid_backward, tanh_backward


class NeuralNetwork:

    def __init__(self,layer_sizes, activation):
        self.layers = []
        self.activations = activation
        
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Dense(layer_sizes[i], layer_sizes[i + 1]))

        
    def forward(self, X):
        self.Z = []
        self.A = [X]
        A = X

        for i,layer in enumerate(self.layers[:-1]):
            Z = layer.forward(A)
            self.Z.append(Z)

            if self.activations[i] == "relu":
                A = reLU(Z)
            elif self.activations[i] == "sigmoid":
                A = sigmoid(Z)
            elif self.activations[i] == "softmax":
                A = softmax(Z)

            self.A.append(A)

        Z = self.layers[-1].forward(A)
        self.Z.append(Z)

        A = sigmoid(Z)
        self.A.append(A)

        return A

    def backward(self, Y):
        dZ = self.A[-1] - Y
        dA = self.layers[-1].backward(dZ)

        for i in range(len(self.layers) - 2, -1, -1):
            act_name = self.activations[i]

            if act_name == 'relu':
                dZ = reLU_backward(dA, self.Z[i])
            elif act_name == 'sigmoid':
                dZ = sigmoid_backward(dA, self.Z[i])
            elif act_name == 'tanh':
                dZ = tanh_backward(dA, self.Z[i])
            else:
                raise ValueError(f"Unsupported activation: {act_name}")

            dA = self.layers[i].backward(dZ)

    def update(self, optimizer):
        optimizer.update(self.layers)