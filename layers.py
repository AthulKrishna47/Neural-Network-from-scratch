import numpy as np

class Dense:
    def __init__(self, input_size, output_size, initialization="he"):
        """
        initialization: 'he', 'xavier', or 'random'
        """
        if initialization == "he":
            self.W = np.random.randn(output_size, input_size) * np.sqrt(2.0 / input_size)
        elif initialization == "xavier":
            self.W = np.random.randn(output_size, input_size) * np.sqrt(1.0 / input_size)
        else:
            self.W = np.random.randn(output_size, input_size) * 0.01
            
        self.b = np.zeros((output_size, 1))

    def forward(self, X):
        self.X = X
        self.Z = np.dot(self.W, X) + self.b
        return self.Z
    
    def backward(self, dZ):
        m = self.X.shape[1]
        self.dW = 1/m * np.dot(dZ, self.X.T)
        self.db = 1/m * np.sum(dZ, axis=1, keepdims=True)
        self.dA = np.dot(self.W.T, dZ)
        return self.dA
    
    def update_parameters(self, learning_rate=0.1):
        self.W = self.W - learning_rate * self.dW
        self.b = self.b - learning_rate * self.db