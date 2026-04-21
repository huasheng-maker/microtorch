import numpy as np
import random

#The function implementations in this code file are from 3Blue1Brown


class Network:

    def __init__(self,size,activation = "sigmoid"):
        self.num_layers = len(size)
        self.size = size
        #We assume that both input x and output y  are  column vectors ,
        #so the shape of W is a matrix[output layer * input layer],shape of b 
        #is a column vector likes output y 
        self.weights = [np.random.randn(y,x) / np.sqrt(x) for x, y in zip(size[:-1],size[1:])]
        self.biases = [np.random.randn(y,1) for y in (size[1:])]
        
        #activate function 
        self.non_linearity,self.d_non_linearity = ACTIVATIONS[activation]

    def SGD(self,training_data,epoch,mini_batch_size,eta,test_data=None):
        """The ``traning_data`` is a list of tuple (x,y),the ``mini_batch_size``
        is the number of samples in a single gradient descend,and the ``eta`` is the learning
        rate.if ``test_data`` is provided then the network will be evaluated against the test data after each
        epoch."""
        if test_data:n_test = len(test_data)
        n = len(training_data)
        for i in range(epoch):
            random.shuffle(training_data)
            mini_batches = [training_data[k:k+mini_batch_size] for k in range(0,n-(n % mini_batch_size),mini_batch_size)] #ignore the last mini_batch_size
            
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch,eta)

            if test_data:
                print(r"Epoch {0}:{1} % accuracy".format(i,(self.evaluate(test_data) / n_test) * 100))
            else:
                print(r"Epoch {0}".format(i))
 

    def update_mini_batch(self,mini_batch,eta):
        """Update the network's weights and bias by applying 
        gradient descend using backpropagation to a single mini batch
        The ``mini_batch`` is a list of tuple (x,y),and ``eta`` is the
        learning rate.""" 

        #zero_grad
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        #add_grad
        for x,y in mini_batch:
            delta_nabla_b , delta_nabla_w = self.backprop(x,y)
            nabla_b = [nb + dnb for nb,dnb in zip(nabla_b,delta_nabla_b)]
            nabla_w = [nw + dnw for nw,dnw in zip(nabla_w,delta_nabla_w)]
        
        #update_grad
        self.biases = [b - (eta/len(mini_batch))*nb for b,nb in zip(self.biases,nabla_b)]
        self.weights = [w - (eta/len(mini_batch))*nw for w,nw in zip(self.weights,nabla_w)]


    def backprop(self,x,y):
        """Return a tuple ``(nabla_b,nabla_w)`` representing the
        gradient for the cost function C_x.``nabla_b`` and ``nabla_w`` are
        layer-by-layer lists of numpy arrays,similar to ``self.biases`` and ``self.weights.``"""

        #zero_grad
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        #feedforward
        activation = x
        activations = [x] #list to store all the activations,layer-by-layer
        zs = [] #list to store all the z vectors,layer-by-layer , as the temp values when feedforward
        for b,w in zip(self.biases,self.weights):
            z = np.dot(w,activation) + b
            zs.append(z)
            activation = self.non_linearity(z)
            activations.append(activation)


        # backward pass(the last layer)
        delta = self.cost_derivative(activations[-1],y) * \
            self.d_non_linearity(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta,activations[-2].transpose())

        # The core is the chain rule!  
        #"just representing the damn thing is where it gets all muddled and confusing." a comment from 3b1b
        #l = 1 means the last layer of neurons , l = 2 is ther second-last layer,and so on.
        for l in range(2,self.num_layers):
            z = zs[-l]
            sp = self.d_non_linearity(z)
            delta = np.dot(self.weights[-l+1].transpose(),delta)*sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta,activations[-l-1].transpose())
            
        return nabla_b , nabla_w
    
    def feedforward(self,a):
        """ a is the input,return the network's output which is 
        considered as prediction given by the nerual network 
        """
        for w,b in zip(self.weights,self.biases):
            a = self.non_linearity(np.dot(w,a) + b)

        return a
    
    def evaluate(self,test_data):
        """Return the number of test inputs for whicherver 
        neural network outputs the correct result.Note that
        the neural network's output is assumed to be the index of
        whichever neuron in the last layer has the highest activation."""

        test_results=[(np.argmax(self.feedforward(x)),y) for (x,y) in test_data]

        return sum((int(x == y)) for (x,y) in test_results)

    def cost_derivative(self,yp,yt):
        return (yp-yt)

def linear(x):
    return x

def d_linear(x):
    return np.ones_like(x)

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0/(1.0+np.exp(-z))


def d_sigmoid(z):
    return sigmoid(z)*(1-sigmoid(z))

ACTIVATIONS = {
    "sigmoid": (sigmoid, d_sigmoid),
    "linear": (linear, d_linear)
}