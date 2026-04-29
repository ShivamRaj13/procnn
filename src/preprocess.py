import numpy as np

def preprocess_data(x_train, x_test):

    # Normalize (0-255 → 0-1)
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # Reshape for CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    return x_train, x_test