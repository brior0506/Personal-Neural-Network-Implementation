from layers import *
import numpy as np
import matplotlib.pyplot as plt

#allows you to build neural network with any number of layers.
class NeuralNetwork:
    #initializes data fields for neural network
    def __init__(self):
        self.layers = []
        self.loss_function = None
        self.loss = None
    #adds layers to neural network
    def add(self, layer):
        self.layers.append(layer)
    #allows user to specify which loss function they want to use
    def use(self, loss_function):
        self.loss_function = loss_function
    #predicts a specified input after training
    def predict(self, input_data):
        results = input_data
        #loops through each layer with a forward pass until outputs are reached
        for layer in self.layers:
            results = layer.forward(results)
        return results
    #trains specified data
    def train(self, x_train, y_train, epochs, learning_rate, verbose = True):
        self.loss_history = []
        #loops through epochs
        for epoch in range(epochs):
            #forward pass
            output = x_train
            for layer in self.layers:
                output = layer.forward(output)
            loss = self.loss_function.forward(y_train, output)

            #accounts for l2 regularization if specified in dense layer
            l2_penalty = 0
            for layer in self.layers:
                if isinstance(layer, DenseLayer):
                    l2_penalty += layer.l2_lambda * np.sum(layer.weights ** 2)
            loss += l2_penalty

            #appends loss each epoch for visualization
            self.loss_history.append(loss)

            #backward pass
            gradient = self.loss_function.backward()
            for layer in reversed(self.layers):
                gradient = layer.backward(gradient, learning_rate)


            #print process
            if verbose and (epoch+1) % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}')

    #prints a loss vs epoch function to visualize efficiency of training
    def plot_loss(self):
        plt.plot(self.loss_history)
        plt.title('Loss Function')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.show()



