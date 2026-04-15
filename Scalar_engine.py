import numpy as np

# define the Value class
class Value:
    """
    A Scalar object supporting autograd

    >>> a = Value(2.0)
    >>> b = Value(3.0)
    >>> c1 = a + b
    >>> c1.data
    5.0
    >>> c1.backward()
    >>> a.grad
    1.0
    >>> c2 = a * b
    >>> c2.data
    6.0
    >>> c2.backward()
    >>> a.grad
    4.0
    >>> d = Value(4.0)
    >>> e = d ** 2
    >>> e.data
    16.0
    >>> e.backward()
    >>> d.grad
    8.0
    """
    def __init__(self,data,_children=(),_op=''):
        self.data = data
        self.grad = 0
        #Inline
        self._prev = _children
        self._backward = lambda: None
        self._op = _op
    
    # Add operator
    def __add__(self,other):
        #ensure other is an instance of Value
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data + other.data,(self,other),'+')
        
        def _backward():
            #consider c = a + b dl/da = dc/da*1 
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        
        return out
    
    # multiply operator
    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data * other.data,(self,other),'*')

        def _backward():
            #consider c = a * b ,then dl/da = dc/da * b
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad 
        out._backward = _backward
        
        return out
    
    def __pow__(self,other):
        assert isinstance(other,(int,float)) # Only supporting int/float powers for now
        out = Value(self.data ** other,(self,),f'^{other}')

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward        
        return out
    
    def relu(self):
        #_children(self,) is considered as an array
        out = Value(max(0,self.data),(self,),'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out
    
    def backward(self):
        #topological order all of the children in the graph
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)

        #zero_grad
        #for t in reversed(topo):
        #    t.grad = 0.0

        #We assume that the backward point is Loss,dL/dL = 1
        self.grad = 1.0

        #visit topo in reversed order
        for t in reversed(topo):
            t._backward()

    #operator overloading

    def __neg__(self): # -self
        return self * -1
    
    def __radd__(self,other): # other + self
        return self + other        
    
    def __sub__(self,other): # self - other
        return self + (-other)

    def __rsub__(self,other): # other - self
        return other + (-self)

    def __truediv__(self,other):# self/other
        return self * (other ** -1)

    def __rtruediv__(self,other):# other/self
        return other * (self ** -1)
 
    def __repr__(self):
        return f"Value(data={self.data},grad={self.grad})"
    