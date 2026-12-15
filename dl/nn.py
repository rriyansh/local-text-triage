"""Fully connected scalar networks backed by Value."""
import math
import random

from .autograd import Value


class Neuron:
    def __init__(self, input_size, *, activation="tanh", rng=None):
        if type(input_size) is not int or input_size < 1:
            raise ValueError("input_size must be a positive integer")
        if activation not in {"tanh", "relu", "linear"}:
            raise ValueError("unsupported activation")
        rng = rng if rng is not None else random.Random()
        bound = math.sqrt(3 / input_size)
        self.weights = [Value(rng.uniform(-bound, bound)) for _ in range(input_size)]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError("input width does not match the neuron")
        result = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        return result if self.activation == "linear" else getattr(result, self.activation)()

    def parameters(self):
        return [*self.weights, self.bias]


class Layer:
    def __init__(self, input_size, width, *, activation="tanh", rng=None):
        if type(width) is not int or width < 1:
            raise ValueError("layer width must be a positive integer")
        self.neurons = [Neuron(input_size, activation=activation, rng=rng) for _ in range(width)]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]


class MLP:
    def __init__(self, input_size, widths, *, seed=0):
        widths = list(widths)
        if not widths:
            raise ValueError("add at least one layer")
        rng = random.Random(seed)
        self.layers = [
            Layer(i, o, activation="linear" if n == len(widths) - 1 else "tanh", rng=rng)
            for n, (i, o) in enumerate(zip([input_size, *widths[:-1]], widths))
        ]

    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def parameters(self):
        return [parameter for layer in self.layers for parameter in layer.parameters()]
