import numpy as np

#The function implementations in this code file are from 3Blue1Brown


class SGD:

    def __init__(self,weights=[],biases=[]):
        self.weights = weights
        self.biases = biases
    
    def SGD(self,):
        pass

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
        self.weights = [b - (eta/len(mini_batch))*nb for b,nb in zip[self.biases,nabla_b]]
        self.biases = [w - (eta/len(mini_batch))*nw for w,nw in zip[self.weights,nabla_w]]


    def backprop(self,x,y):
        """Return a tuple ``(nabla_b,nabla_w)`` representing the
        gradient for the cost function C_x.``nabla_b`` and ``nabla_w`` are
        layer-by-layer lists of numpy arrays,similar to ``self.biases`` and ``self.weights.``"""

        #zero_grad
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        #feedforward
        activation = x
        activations = [x]
        zs = []
        for b,w in zip(self.biases,self.weights):
            z = np.dot(w,activation) + b
            zs.append(z)
            activation = self.non_linearity(z)
            activations.append(activation)

        # backward pass(the last layer)
        delta = self.cost_derivative(activations[-1],y) * \
            self.d_non_liearity(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta,activations[-2].transpose())

        # The core is the chain rule!  
        #"just representing the damn thing is where it gets all muddled and confusing." a comment from 3b1b
        for l in range(2,self.num_layers):
            z = zs[-l]
            sp = self.d_non_linearity(z)
            delta = np.dot(self.weights[-l+1].transpose(),delta)*sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta,activations[-l-1].transpose())

        return nabla_b , nabla_w