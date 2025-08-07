import numpy as np

#creates dense layer for neural net
class DenseLayer:
    #initializes dense layer object and its data fields
    def __init__(self, n_inputs, n_neurons, l2_lambda = 0.0):
        #initializes weights with Xavier initialization from a normal distribution
        self.weights = np.random.randn(n_inputs, n_neurons) * np.sqrt(1. / n_inputs)
        self.biases = np.zeros((1, n_neurons))
        self.l2_lambda = l2_lambda
    #defines the forward pass for the dense layer
    def forward(self, input_data):
        self.input = input_data
        #calculates linear equation for each neuron
        self.output = np.dot(input_data, self.weights) + self.biases
        return self.output
    #defines the backward pass for the dense layer
    def backward(self, output_gradient, learning_rate):
        #calculates gradients used to optimize weights and biases in respective linear equations
        weight_gradient = np.dot(self.input.T, output_gradient) + self.l2_lambda * self.weights
        bias_gradient = np.sum(output_gradient, axis =0, keepdims = True)
        #calculates output gradient for next layer in backward pass
        input_gradient = np.dot(output_gradient, self.weights.T)
        #adjusts weights and biases using gradient descent
        self.weights -= learning_rate * weight_gradient
        self.biases -= learning_rate * bias_gradient

        return input_gradient


#Softmax function
class SoftmaxLayer:
    #forward pass for softmax. Turns final dense layer into probabilities
    def forward(self, input_data):
        exp = np.exp(input_data - np.max(input_data, axis = 1, keepdims = True))
        self.output = exp / np.sum(exp, axis = 1, keepdims = True)
        return self.output
    #backward pass for softmax
    def backward(self, output_gradient, learning_rate):
        #Gradient is handled in cross entropy Loss for simplification

        return output_gradient



#Loss functions
class CrossEntropyLoss:
    # forward pass for cross Entropy Loss layer. returns average loss every epoch
    def forward(self, y_true, y_pred):
        #makes sure any predicted values that were 0 aren't zero to avoid log(0)
        y_pred = np.clip(y_pred, 1e-12, 1. - 1e-12)
        self.y_pred = y_pred
        self.y_true = y_true
        loss = -np.sum(y_true * np.log(y_pred), axis = 1)
        return np.mean(loss)
    #backward pass for cross Entropy Loss layer. returns matrix where - values were underestimated and + values were overestimated
    def backward(self):
        return (self.y_pred - self.y_true) / self.y_true.shape[0]





#Activation functions
class ReLULayer:
    #forward pass for ReLU layer. returns matrix where values < 0 become 0. helps model learn in a non-linear way
    def forward(self, input_data):
        self.input = input_data
        return np.maximum(0, input_data)
    #backward pass fo rReLU layer.
    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.input > 0)


class TanhLayer:
    #forward pass for Tanh layer. makes all values in input_data between -1 and 1. Also helps model learn in a non-linear way
    def forward(self, input_data):
        self.output = np.tanh(input_data)
        return self.output
    #backward pass for Tanh layer. returns output_gradient times derivative of Tanh function
    def backward(self, output_gradient, learning_rate):
        return output_gradient * (1. - self.output ** 2)



