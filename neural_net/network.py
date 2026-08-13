# neural_net/network.py
import csv
from typing import Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .gradients import Gradients

def init_layer(i: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """ initialisation des poids et biais d'une couche """
    W: np.ndarray = np.random.uniform(-0.1, 0.1, (i, n))
    b: np.ndarray = np.random.uniform(-0.1, 0.1, (i, 1))
    return W, b

class Network:
    """ réseau de neurone de 2 couches de 16 neurones """
    def __init__(self) -> None:
        self.W1, self.b1 = init_layer(16, 784)
        self.W2, self.b2 = init_layer(16, 16)
        self.W3, self.b3 = init_layer(10, 16)

    def update(self, g: "Gradients", lr: float) -> None:
        """ update Network with gradient and its weight """
        self.W1 -= lr * g.grad_W1
        self.b1 -= lr * g.grad_b1
        self.W2 -= lr * g.grad_W2
        self.b2 -= lr * g.grad_b2
        self.W3 -= lr * g.grad_W3
        self.b3 -= lr * g.grad_b3

    def __save_one_matrix(self, filename: str, m: np.ndarray) -> None:
        with open(filename, 'w', encoding='utf-8', newline='') as csvfile:
            csv.writer(csvfile).writerows(m)

    def save_matrix(self, base_name: str = "") -> None:
        """ sauvegarder les matrices d'un réseau """
        self.__save_one_matrix(f"{base_name}W1.csv", self.W1)
        self.__save_one_matrix(f"{base_name}W2.csv", self.W2)
        self.__save_one_matrix(f"{base_name}W3.csv", self.W3)
        self.__save_one_matrix(f"{base_name}b1.csv", self.b1)
        self.__save_one_matrix(f"{base_name}b2.csv", self.b2)
        self.__save_one_matrix(f"{base_name}b3.csv", self.b3)

    def __load_one_matrix(self, filename: str) -> np.ndarray:
        return np.genfromtxt(filename, delimiter=',', ndmin=2)

    def load_matrix(self, base_name: str = "") -> None:
        """ charger les matrices d'un réseau entraîné """
        self.W1 = self.__load_one_matrix(f"{base_name}W1.csv")
        self.W2 = self.__load_one_matrix(f"{base_name}W2.csv")
        self.W3 = self.__load_one_matrix(f"{base_name}W3.csv")
        self.b1 = self.__load_one_matrix(f"{base_name}b1.csv")
        self.b2 = self.__load_one_matrix(f"{base_name}b2.csv")
        self.b3 = self.__load_one_matrix(f"{base_name}b3.csv")