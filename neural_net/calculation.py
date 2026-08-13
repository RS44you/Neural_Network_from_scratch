# neural_net/calculation.py
from typing import Callable
import numpy as np

from .network import Network

class Calculation:
    """ évaluation du réseau pour une donnée """
    def __init__(self, x: np.ndarray, f: Callable[[np.ndarray], np.ndarray], model: Network) -> None:
        self.input = x
        self.z1 = np.dot(model.W1, x) + model.b1
        self.a1 = f(self.z1)
        self.z2 = np.dot(model.W2, self.a1) + model.b2
        self.a2 = f(self.z2)
        self.z3 = np.dot(model.W3, self.a2) + model.b3
        self.a3 = f(self.z3)