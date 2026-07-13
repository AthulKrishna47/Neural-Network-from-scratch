import numpy as np

def reLU(Z):
    return np.maximum(0,Z)

def reLU_backward(dA, Z):
    dZ = np.array(dA, copy=True)
    dZ[Z <= 0] = 0
    return dZ

def tanh(Z):
    return np.tanh(Z)

def tanh_backward(dA, Z):
    val = tanh(Z)
    return dA*(1-(val**2))

def sigmoid(Z):
    res = 1/(1+np.exp(-Z))
    return res

def sigmoid_backward(dA, Z):
    val = sigmoid(Z)
    return dA*val*(1-val)

def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)