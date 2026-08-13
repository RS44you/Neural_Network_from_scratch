# neural_net/data_utils.py
import csv
import numpy as np

def load_file(filename: str) -> np.ndarray:
    """ charge fichier """
    return np.genfromtxt(filename, delimiter=',')

def convert_line_to_matrix(l: np.ndarray, n: int) -> np.ndarray:
    """ ligne de data en matrice """
    m = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            m[i, j] = l[n * i + j]
    return m

def one_hot(label: float) -> np.ndarray:
    """ tableau idéal de prédiction """
    y = np.zeros((10, 1))
    y[int(label)] = 1
    return y

def loss(a3: np.ndarray, y: np.ndarray) -> float:
    """ erreur quadratique moyenne pour une prédiction """
    return float(np.sum((a3 - y) ** 2))

def save_matrix(filename: str, m: np.ndarray) -> None:
    """ sauvegarder les paramètres d'un réseau """
    with open(filename, 'w', encoding='utf-8', newline='') as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerows(m)