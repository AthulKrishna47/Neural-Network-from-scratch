import numpy as np

class SGD:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v_W = {}
        self.v_b = {}

    def update(self, layers):
        for idx, layer in enumerate(layers):
            if idx not in self.v_W:
                self.v_W[idx] = np.zeros_like(layer.W)
                self.v_b[idx] = np.zeros_like(layer.b)

            self.v_W[idx] = self.momentum * self.v_W[idx] + self.lr * layer.dW
            self.v_b[idx] = self.momentum * self.v_b[idx] + self.lr * layer.db

            layer.W -= self.v_W[idx]
            layer.b -= self.v_b[idx]


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        self.m_W, self.v_W = {}, {}
        self.m_b, self.v_b = {}, {}
        self.t = 0 

    def update(self, layers):
        self.t += 1
        for idx, layer in enumerate(layers):
            if idx not in self.m_W:
                self.m_W[idx] = np.zeros_like(layer.W)
                self.v_W[idx] = np.zeros_like(layer.W)
                self.m_b[idx] = np.zeros_like(layer.b)
                self.v_b[idx] = np.zeros_like(layer.b)

            self.m_W[idx] = self.beta1 * self.m_W[idx] + (1 - self.beta1) * layer.dW
            self.m_b[idx] = self.beta1 * self.m_b[idx] + (1 - self.beta1) * layer.db

            self.v_W[idx] = self.beta2 * self.v_W[idx] + (1 - self.beta2) * (layer.dW ** 2)
            self.v_b[idx] = self.beta2 * self.v_b[idx] + (1 - self.beta2) * (layer.db ** 2)

            m_W_corrected = self.m_W[idx] / (1 - self.beta1 ** self.t)
            m_b_corrected = self.m_b[idx] / (1 - self.beta1 ** self.t)

            v_W_corrected = self.v_W[idx] / (1 - self.beta2 ** self.t)
            v_b_corrected = self.v_b[idx] / (1 - self.beta2 ** self.t)

            layer.W -= self.lr * m_W_corrected / (np.sqrt(v_W_corrected) + self.epsilon)
            layer.b -= self.lr * m_b_corrected / (np.sqrt(v_b_corrected) + self.epsilon)