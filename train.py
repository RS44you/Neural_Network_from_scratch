# train.py
from typing import Tuple, Callable
import numpy as np
from matplotlib import pyplot as plt

from neural_net import (
    Network,
    Calculation,
    Gradients,
    sigma,
    deriv_sigma,
    load_file,
    one_hot,
    loss,
)


def train_model(
    data: np.ndarray,
    model: Network,
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    lr: float = 0.01,
    epochs: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """ train a model with data set, renvoie (loss, accuracy) par epoch """

    loss_history = []
    accuracy_history = []

    for e in range(epochs):
        total_loss = 0.0
        correct = 0

        for d in data:
            x = d[1:].reshape(784, 1) / 255
            label = int(d[0])
            y = one_hot(label)

            forward = Calculation(x, f, model)
            grads = Gradients(model, forward, df, y)
            model.update(grads, lr)

            total_loss += loss(forward.a3, y)
            if np.argmax(forward.a3) == label:
                correct += 1

        avg_loss = total_loss / len(data)
        accuracy = correct / len(data)

        loss_history.append(avg_loss)
        accuracy_history.append(accuracy)

        print(f"Epoch {e + 1}/{epochs} — loss: {avg_loss:.4f} — accuracy: {accuracy:.2%}")

    model.save_matrix('models/')
    return np.array(loss_history), np.array(accuracy_history)


def plot_training(loss_history: np.ndarray, accuracy_history: np.ndarray) -> None:
    """ plot the evolution of loss and accuracy by epoch """

    epochs_range = range(1, len(loss_history) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, loss_history, marker='o', color='b', linestyle='-')
    plt.title("Loss moyenne par epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, accuracy_history, marker='o', color='g', linestyle='-')
    plt.title("Accuracy par epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid()

    plt.tight_layout()
    plt.show()


def main() -> None:
    """ main """
    data: np.ndarray = load_file('data/mnist_train.csv')
    model: Network = Network()
    loss_history, accuracy_history = train_model(data, model, sigma, deriv_sigma)
    plot_training(loss_history, accuracy_history)


def main_short() -> None:
    """ main sur un jeu de données réduit """
    data: np.ndarray = load_file('data/mnist_train_short.csv')
    model: Network = Network()
    loss_history, accuracy_history = train_model(data, model, sigma, deriv_sigma)
    plot_training(loss_history, accuracy_history)


if __name__ == "__main__":
    main()