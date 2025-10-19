import os
import pickle
from typing import Callable

import jax
import jax.numpy as jnp


def compute_value_grad(argnums=0):
    """A decorator making interaction with jax easier by returning both the value and gradient of a function.

    Args:
        argnums (int or Sequence[int], optional): The argument indices to differentiate with respect to. Defaults to 0.

    Returns:
        function: A decorator that wraps the original function to return both its value and gradient.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            value, grads = jax.value_and_grad(func, argnums=argnums)(*args, **kwargs)
            return value, grads

        return wrapper

    return decorator


def jit_with_static(static_argnames: list):
    """A decorator that jits a function and sets the static_argnames to the provided list.

    Args:
        static_argnames (list): The list of static argument names.

    Returns:
        function: A decorator that wraps the original function and jits it with the provided static_arg
    """

    def decorator(func: Callable):
        jitted_func = jax.jit(func, static_argnames=static_argnames)

        def wrapper(*args, **kwargs):
            return jitted_func(*args, **kwargs)

        return wrapper

    return decorator


def norm(x, mean, std):
    """Normalizes an array x with mean and std via broadcasting:
    https://numpy.org/doc/stable/user/basics.broadcasting.html

    This function is from René Geist
    """
    return (x - mean) / std


def unnorm(x, mean, std):
    """Reverses the normalization of an array x with mean and std via broadcasting."""
    return x * std + mean


def load_pickle(path: str) -> dict:
    """Load pickle file

    This function is from René Geist
    Args:
        path (str): File path
    Returns:
        (dict): Returns content of file
    """

    with open(path, "rb") as file:
        res = pickle.load(file)
    return res


def save_pickle(cfg, path: str):
    """Saves to pickle file

    This function is from René Geist
    Args:
        cfg (dict): Configuration
        path (str): File path
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(cfg, file, protocol=pickle.HIGHEST_PROTOCOL)


def blackbox_find_init_param(
    key, ground_truth: jax.Array, lower_bound: float, upper_bound: float
):
    perturbation_key, sign_key = jax.random.split(key)
    perturbations = jax.random.uniform(
        perturbation_key,
        shape=ground_truth.shape,
        minval=lower_bound,
        maxval=upper_bound,
    )
    signs = jax.random.choice(
        sign_key, jnp.array([-1.0, 1.0]), shape=ground_truth.shape
    )
    modified = ground_truth + signs * perturbations
    return jnp.maximum(modified, 0.0)


def numdiff_find_init_param(
    key, ground_truth: jax.Array, lower_bound: float, upper_bound: float
):
    perturbation_key, sign_key = jax.random.split(key)
    perturbations = jax.random.uniform(
        perturbation_key,
        shape=ground_truth.shape,
        minval=lower_bound,
        maxval=upper_bound,
    )
    # signs = jax.random.choice(
    #    sign_key, jnp.array([-1.0, 1.0]), shape=ground_truth.shape
    # )
    modified = ground_truth + perturbations  # ONLY ADD NO SUBTRACTIONS
    return jnp.maximum(modified, 0.0)

def to_quaternion(x: float, y: float, z: float) -> jnp.ndarray:
    half_x = x * 0.5
    half_y = y * 0.5
    half_z = z * 0.5

    cr = jnp.cos(half_x)
    sr = jnp.sin(half_x)
    cp = jnp.cos(half_y)
    sp = jnp.sin(half_y)
    cy = jnp.cos(half_z)
    sy = jnp.sin(half_z)

    q_w = cr * cp * cy + sr * sp * sy
    q_x = sr * cp * cy - cr * sp * sy
    q_y = cr * sp * cy + sr * cp * sy
    q_z = cr * cp * sy - sr * sp * cy

    return jnp.array([q_w, q_x, q_y, q_z])