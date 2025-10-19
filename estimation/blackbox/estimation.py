from typing import Callable, Optional, Union

import jax
import wandb
from jax_dataloader import DataLoader
from jaxtyping import PyTree
from optax import GradientTransformation, apply_updates
from tqdm import tqdm

from blackbox.network import NeuralNetwork, optimized_estimation_loss


def estimate_param(
    model: NeuralNetwork,
    data_loader: DataLoader,
    optimizer: GradientTransformation,
    epochs: int,
    param: jax.Array,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    early_stopping: Optional[Union[None, float]] = None,
    precision=5,
    use_wandb=False,
) -> jax.Array:
    """
    Trains the network using loss_2, meaning it forms the gradient w.r.t the given param.

    Args:
        model (NeuralNetwork): The neural network, which keeps unchanged.
        data_loader (DataLoader): The DataLoader containing the estimation data.
        optimizer (GradientTransformation): The optimizer from the optax library used for training.
        epochs (int): The number of epochs to estimate parameters.
        param (jax.Array): The randomly initialized robot parameter.
        loss_fn (Callable): The loss function used for estimation.
        early_stopping (Optional[Union[None, float]]): Stops estimation if the validation loss is below this value. If None, early stopping is deactivated.
        precision (int): The number of decimal places to display the loss.
        use_wandb: Enables logging with wandb.
    Returns:
        jax.Array: The optimized parameter after estimation.
    """

    assert param.ndim == 1, "param must be one dimensional"

    def loss(model, x1, x2, y):
        return optimized_estimation_loss(model, loss_fn, x1, x2, y)

    opt_state = optimizer.init(param)
    best_param = (None, float("inf"), None)

    print("[ParamEst] Start estimation with init parameter", param)

    @jax.jit
    def make_step(
        model: NeuralNetwork,
        opt_state: PyTree,
        param: jax.Array,
        x: jax.Array,
        y: jax.Array,
    ):
        _loss, grads = loss(model, param, x, y)  # this returns already the gradients!!!
        updates, opt_state = optimizer.update(grads, opt_state, param)

        return apply_updates(param, updates), opt_state, _loss

    bar_format = (
        "{l_bar}{bar} | Batch: {n_fmt}/{total_fmt} | Elapsed: {elapsed} | {unit}"
    )

    # Set initial loss
    avg_loss = 0
    for x, y in data_loader:
        avg_loss += loss(model, param, x, y)[0]

    avg_loss /= len(data_loader)

    if use_wandb:
        wandb.log({"loss": avg_loss})
        
    print("[ParamEst] Initial loss:", avg_loss)
        
    batches = len(data_loader)

    for epoch in range(epochs):
        tqdm_handler = tqdm(
            data_loader,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=True,
            bar_format=bar_format,
        )

        avg_loss = 0

        for i, (x, y) in enumerate(tqdm_handler):
            param, opt_state, _loss = make_step(model, opt_state, param, x, y)
            avg_loss += _loss
            
            tqdm_handler.unit = f"Loss: {_loss:.{precision}f} " + (
                f"| Avg-Loss: {(avg_loss / batches):.{precision}f}"
                if i == batches - 1
                else ""
            )
            tqdm_handler.refresh()

        avg_loss /= batches

        if avg_loss < best_param[1]:
            best_param = (param, avg_loss, epoch)

        if use_wandb:
            wandb.log({"loss": avg_loss})

        if early_stopping is not None and avg_loss <= early_stopping:
            tqdm_handler.close()
            print(f"[ParamEst] Early stopping: Loss: {avg_loss:.{precision}f}")
            return param

        tqdm_handler.close()

    print(
        f"[ParamEst] Estimation finished: Best Epoch: {best_param[2]}, Loss: {best_param[1]:.{precision}f}"
    )

    if use_wandb:
        wandb.log(
            {
                "best_loss": best_param[1],
                "best_epoch": best_param[2],
            }
        )

    return best_param[0]
