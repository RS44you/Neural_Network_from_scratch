# neural_net/gradients.py
from typing import Callable
import numpy as np

from .network import Network
from .calculation import Calculation

class Gradients:
    """ gradients """
    def __init__(self, model: Network, train: Calculation, f: Callable[[np.ndarray], np.ndarray], y: np.ndarray) -> None:
        delta3 = 2 * (train.a3 - y) * f(train.z3)
        delta2 = (model.W3.T @ delta3) * f(train.z2)
        delta1 = (model.W2.T @ delta2) * f(train.z1)

        self.grad_W3 = delta3 @ train.a2.T
        self.grad_W2 = delta2 @ train.a1.T
        self.grad_W1 = delta1 @ train.input.T

        self.grad_b3 = delta3
        self.grad_b2 = delta2
        self.grad_b1 = delta1