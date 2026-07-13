import numpy as np
from tensorflow.keras.datasets import mnist

def load_and_preprocess_mnist():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train_flatten = X_train.reshape(X_train.shape[0], -1).T / 255.0
    X_test_flatten = X_test.reshape(X_test.shape[0], -1).T / 255.0

    num_classes = 10
    Y_train_hot = np.eye(num_classes)[y_train].T
    Y_test_hot = np.eye(num_classes)[y_test].T

    return X_train_flatten, Y_train_hot, X_test_flatten, Y_test_hot

def create_mini_batches(X, Y, batch_size):
    m = X.shape[1]
    mini_batches = []
    
    permutation = list(np.random.permutation(m))
    shuffled_X = X[:, permutation]
    shuffled_Y = Y[:, permutation]
    
    n_batches = m // batch_size
    for k in range(n_batches):
        mini_batch_X = shuffled_X[:, k * batch_size : (k + 1) * batch_size]
        mini_batch_Y = shuffled_Y[:, k * batch_size : (k + 1) * batch_size]
        mini_batches.append((mini_batch_X, mini_batch_Y))
        
    if m % batch_size != 0:
        mini_batch_X = shuffled_X[:, n_batches * batch_size : ]
        mini_batch_Y = shuffled_Y[:, n_batches * batch_size : ]
        mini_batches.append((mini_batch_X, mini_batch_Y))
        
    return mini_batches