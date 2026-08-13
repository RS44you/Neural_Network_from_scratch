# neural_net/activations.py
import numpy as np

def sigma(x: np.ndarray) -> np.ndarray:
    """ bijection de R dans [0; 1] """
    return 1 / (1 + np.exp(-x))

def deriv_sigma(x: np.ndarray) -> np.ndarray:
    """ sigma dérivée """
    return np.exp(-x) / (1 + np.exp(-x)) ** 2

def relu(x: np.ndarray) -> np.ndarray:
    """ Rectified Linear Unit, appliqué élément par élément """
    return np.maximum(0, x)

def relu_prime(x: np.ndarray) -> np.ndarray:
    """ dérivée de ReLU """
    return (x > 0).astype(np.float32)