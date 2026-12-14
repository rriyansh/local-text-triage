"""Reverse-mode differentiation over a graph of scalar operations."""
import math


class Value:
    def __init__(self, data, parents=(), op="input"):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents  # Tuples of (parent, local derivative) at forward time.
        self.op = op

    @staticmethod
    def coerce(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = self.coerce(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)), "+")

    __radd__ = __add__

    def __mul__(self, other):
        other = self.coerce(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)), "*")

    __rmul__ = __mul__

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            raise TypeError("power requires a constant real exponent")
        if self.data < 0 and not float(exponent).is_integer():
            raise ValueError("fractional powers need a nonnegative base")
        result = self.data ** exponent
        slope = 0.0 if exponent == 0 else exponent * self.data ** (exponent - 1)
        return Value(result, ((self, slope),), "**")

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.coerce(other)

    def __rsub__(self, other):
        return self.coerce(other) - self

    def exp(self):
        result = math.exp(self.data)
        return Value(result, ((self, result),), "exp")

    def log(self):
        if self.data <= 0:
            raise ValueError("log requires a positive input")
        return Value(math.log(self.data), ((self, 1.0 / self.data),), "log")

    def tanh(self):
        result = math.tanh(self.data)
        return Value(result, ((self, 1.0 - result * result),), "tanh")

    def relu(self):
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),), "relu")

    def nodes(self):
        """Return unique nodes in forward topological order without recursion."""
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in reversed(node.parents))
        return order

    def backward(self):
        """Differentiate this result; replace previous gradients on its graph."""
        order = self.nodes()
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.parents:
                parent.grad += slope * node.grad
