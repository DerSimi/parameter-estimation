from typing import Callable, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.nn import Linear
from jaxtyping import PRNGKeyArray

from utils import compute_value_grad, jit_with_static, load_pickle, save_pickle

"""
In the context of this thesis are x1 the model parameters, and x2 the representation of the current state.

The first loss function is for approxmating the physics simulator,
with the second one, the gradient is then formed w.r.t x_1
"""


class NeuralNetwork(eqx.Module):
    layers: list

    x1_num: int = eqx.field(static=True)
    x2_num: int = eqx.field(static=True)

    def __init__(
        self,
        init_key: PRNGKeyArray,
        hidden_layers: int,
        hidden_width: int,
        x1_num: int,
        x2_num: int,
        res_num: int,
    ):
        """
        Initializes the NeuralNetwork class.

        Args:
            init_key (PRNGKeyArray): JAX random key for initializing the network parameters.
            hidden_layers (int): The number of hidden layers in the neural network.
            hidden_width (int): The number of neurons in each hidden layer.
            x1_num (int): The dimension of the first input.
            x2_num (int): The dimension of the second input.
            res_num (int): The dimension of the output.

        Returns:
            None
        """
        self.x1_num = x1_num
        self.x2_num = x2_num

        random_keys = jax.random.split(
            init_key, hidden_layers + 2
        )  # hidden + input + output

        # Define the layers
        self.layers = [Linear(x1_num + x2_num, hidden_width, key=random_keys[0])]

        for random_key in random_keys[1:-1]:
            self.layers.append(Linear(hidden_width, hidden_width, key=random_key))

        self.layers.append(Linear(hidden_width, res_num, key=random_keys[-1]))

    def net(self, x1: jax.Array, x2: jax.Array) -> jax.Array:
        """
        Forward pass through the neural network.

        Args:
            x1 (jax.Array): The first input array with a length matching x1_num.
            x2 (jax.Array): The second input array with a length matching x2_num.

        Returns:
            jax.Array: The output of the neural network after passing through all layers.
        """
        assert len(x1) == self.x1_num, "Invalid x1 input length"
        assert len(x2) == self.x2_num, "Invalid x2 input length"

        x = jnp.concatenate([x1, x2])

        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))

        return self.layers[-1](x)


@jit_with_static(static_argnames=["loss_fn"])
@jax.value_and_grad
def optimized_train_loss(
    model: NeuralNetwork,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    x1: jax.Array,
    x2: jax.Array,
    y: jax.Array,
) -> Tuple[float, NeuralNetwork]:
    """Optimized loss function with respect to the model parameters.

    Args:
        model (NeuralNetwork): The neural network model.
        loss_fn (Callable[[jax.Array, jax.Array], jax.Array]): The loss function to be optimized.
        x1 (jax.Array): The first input array.
        x2 (jax.Array): The second input array.
        y (jax.Array): The target output array.

    Returns:
        Tuple[float, NeuralNetwork]: The loss value and model representing the gradient.
    """
    prediction = jax.vmap(model.net, in_axes=(0))(x1, x2)
    return jnp.mean(loss_fn(prediction, y))


#@jit_with_static(static_argnames=["loss_fn"])
@compute_value_grad(argnums=2)
def optimized_estimation_loss(
    model: NeuralNetwork,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    x1: jax.Array,
    x2: jax.Array,
    y: jax.Array,
) -> Tuple[float, jax.Array]:
    """Optimized loss function with respect to first input of the NN.

    Args:
        model (NeuralNetwork): The neural network model.
        loss_fn (Callable[[jax.Array, jax.Array], jax.Array]): The loss function to be optimized.
        x1 (jax.Array): One-dimensional array of the current model x1 belief.
        x2 (jax.Array): Two-dimensional array with x2 data.
        y (jax.Array): Ground truth values.

    Returns:
        Tuple[float, jax.Array]: Loss and gradient in form of x1.shape
    """

    assert x1.ndim == 1, "x1 must be one dimensional"  # TODO: fix to work with jit
    assert x2.ndim == 2, "x2 must be two dimensional"
    assert y.ndim == 2, "y must be two dimensional"

    prediction = jax.vmap(model.net, in_axes=(None, 0))(x1, x2)
    return jnp.mean(loss_fn(prediction, y))


def load_network(name: str) -> NeuralNetwork:
    """Load network from pickle file
    Args:
        name (str): File name
    Returns:
        (NeuralNetwork): Returns neural network
    """
    return load_pickle(f"{name}.pkl")


def save_network(network: NeuralNetwork, name: str):
    """Save network to pickle file
    Args:
        network (NeuralNetwork): Neural network
        name (str): File name
    """
    save_pickle(network, f"{name}.pkl")
