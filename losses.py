import numpy as np

def binary_cross_entropy(y, y_hat):
    m = y.shape[1]

    epsilon = 1e-15
    y_hat = np.clip(y_hat, epsilon, 1-epsilon) #to prevent log(0)

    loss = -1/m*np.sum(y*np.log(y_hat)+(1-y)*np.log(1-y_hat))

    return loss

def categorical_cross_entropy(y, y_hat):
    m = y.shape[1]

    epsilon = 1e-15
    y_hat = np.clip(y_hat, epsilon, 1-epsilon) #to prevent log(0)
    
    loss = -1/m*np.sum(y*np.log(y_hat))

    return loss
