# test_model.py
from typing import Callable, Tuple
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from neural_net import Network, Calculation, sigma, load_file, one_hot, loss, convert_line_to_matrix



def show_image(matrix: np.ndarray) -> None:
    """ show an image from data """
    img = Image.fromarray(matrix)
    img.show()

def test_model(
    data: np.ndarray,
    model: Network,
    f: Callable[[np.ndarray], np.ndarray],
	) -> Tuple[float, float, np.ndarray,  np.ndarray,  np.ndarray]:
    """ évalue un modèle entraîné sur un jeu de test, sans entraînement """
    total_loss = 0.0
    correct = 0
    confusion = np.zeros((10, 10), dtype=int)

    fail = []
    succes = []

    for i, d in enumerate(data):
        x = d[1:].reshape(784, 1) / 255
        label = int(d[0])
        y = one_hot(label)

        forward = Calculation(x, f, model)
        prediction = int(np.argmax(forward.a3))

        total_loss += loss(forward.a3, y)
        if prediction == label:
            correct += 1
            succes.append(i)
        else:
            fail.append(i)

        confusion[label, prediction] += 1

    avg_loss = total_loss / len(data)
    accuracy = correct / len(data)
    return avg_loss, accuracy, confusion, np.array(fail), np.array(succes)


def plot_confusion_matrix(confusion: np.ndarray, normalize: bool = True) -> None:
    """ affiche la matrice de confusion """
    if normalize:
        display_matrix = confusion / confusion.sum(axis=1, keepdims=True)
        fmt = lambda v: f"{v:.1%}"
        cmap = 'Blues'
    else:
        display_matrix = confusion
        fmt = lambda v: str(int(v))
        cmap = 'Blues'

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(display_matrix, cmap=cmap)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vraie classe")
    ax.set_title("Matrice de confusion" + (" (normalisée)" if normalize else ""))

    threshold = display_matrix.max() / 2
    for i in range(10):
        for j in range(10):
            value = display_matrix[i, j]
            color = 'white' if value > threshold else 'black'
            ax.text(j, i, fmt(value), ha='center', va='center', color=color, fontsize=8)

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

def plot_confusion_errors(confusion: np.ndarray) -> None:
    """ affiche uniquement les erreurs de classification (diagonale masquée) """
    errors_only = confusion.copy().astype(float)
    np.fill_diagonal(errors_only, 0)

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(errors_only, cmap='Reds')

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vraie classe")
    ax.set_title("Erreurs de classification (diagonale exclue)")

    threshold = errors_only.max() / 2 if errors_only.max() > 0 else 1
    for i in range(10):
        for j in range(10):
            value = int(errors_only[i, j])
            color = 'white' if value > threshold else 'black'
            ax.text(j, i, str(value), ha='center', va='center', color=color, fontsize=8)

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """ main """
    data: np.ndarray = load_file('data/mnist_test.csv')
    model: Network = Network()
    model.load_matrix('models/')

    matrix: np.ndarray = convert_line_to_matrix(data[18][1:], 28 )
    show_image(matrix)

    avg_loss, accuracy, confusion, fail, succes = test_model(data, model, sigma)
    print(f"Test — loss: {avg_loss:.4f} — accuracy: {accuracy:.2%}")

    print(fail)

    plot_confusion_matrix(confusion, normalize=True)
    plot_confusion_errors(confusion)


if __name__ == "__main__":
    main()