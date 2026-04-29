from tensorflow.keras.datasets import mnist

def load_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("Training data shape:", x_train.shape)
    print("Testing data shape:", x_test.shape)

    return (x_train, y_train), (x_test, y_test)