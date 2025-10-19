from typing import Callable, Optional, Union

import equinox as eqx
import jax
import wandb
from jax_dataloader import ArrayDataset, DataLoader
from jaxtyping import PyTree
from optax import GradientTransformation
from tqdm import tqdm

from blackbox.network import NeuralNetwork, optimized_train_loss


def train_net(
    model: NeuralNetwork,
    train_loader: DataLoader,
    val_dataset: ArrayDataset,
    test_dataset: ArrayDataset,
    optimizer: GradientTransformation,
    epochs: int,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    early_stopping: Optional[Union[None, float]] = None,
    precision: int = 5,
    use_wandb=False,
) -> NeuralNetwork:
    """
    Trains the network using loss_fn, meaning it forms the gradient w.r.t weights.

    Args:
        model (NeuralNetwork): The neural network model to be trained.
        train_loader (DataLoader): The DataLoader containing the training data.
        val_dataset (ArrayDataset): The DataLoader containing validation data, used for model selection.
        test_dataset (ArrayDataset): The DataLoader containing test data for evaluating the model after training.
        optimizer (GradientTransformation): The optimizer from the optax library used for training.
        epochs (int): The number of epochs to train the model.
        early_stopping (Optional[Union[None, float]]): Stops the training if the validation loss is below this value. If None, early stopping is deactivated.
        loss_fn (Callable): The loss function used for training.
        precision (int): The number of decimal places to display the loss.
        use_wandb: Enables logging with wandb.
    Returns:
        NeuralNetwork: The trained neural network model.
    """

    def loss(model, x1, x2, y):
        return optimized_train_loss(model, loss_fn, x1, x2, y)

    opt_state = optimizer.init(model)
    best_model = (None, float("inf"), None, float("inf"))

    @jax.jit
    def make_step(
        model: NeuralNetwork,
        opt_state: PyTree,
        params: jax.Array,
        x: jax.Array,
        y: jax.Array,
    ):
        _loss, grads = loss(
            model, params, x, y
        )  # this returns already the gradients!!!
        updates, opt_state = optimizer.update(grads, opt_state, model)

        return eqx.apply_updates(model, updates), opt_state, _loss

    def loss_evaluate(model: NeuralNetwork, dataset: ArrayDataset):
        return loss(model, *tuple(dataset.arrays))[0]

    print(
        f"[Train] Start training with initial Val: {loss_evaluate(model, val_dataset):.{precision}f} Test: {loss_evaluate(model, test_dataset):.{precision}f}"
    )

    bar_format = (
        "{l_bar}{bar} | Batch: {n_fmt}/{total_fmt} | Elapsed: {elapsed} | {unit}"
    )
    batches = len(train_loader)

    # Set initial loss
    if use_wandb:
        val_loss = loss_evaluate(model, val_dataset)

        train_loss = 0
        for params, x, y in train_loader:
            batch_loss, _ = loss(model, params, x, y)
            train_loss += batch_loss
        train_loss /= batches

        wandb.log(
            {
                "val_loss": val_loss,
                "train_loss": train_loss,
                "test_loss": loss_evaluate(model, test_dataset),
            }
        )

    for epoch in range(epochs):
        tqdm_handler = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=True,
            bar_format=bar_format,
        )

        train_loss = 0

        for i, (params, x, y) in enumerate(tqdm_handler):
            model, opt_state, batch_loss = make_step(model, opt_state, params, x, y)

            train_loss += batch_loss

            tqdm_handler.unit = f"Batch: {batch_loss:.{precision}f} " + (
                f"| Val: {loss_evaluate(model, val_dataset):.{precision}f}"
                if i == batches - 1
                else ""
            )
            tqdm_handler.refresh()

        train_loss /= batches
        val_loss = loss_evaluate(model, val_dataset)

        if use_wandb:
            wandb.log(
                {
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "test_loss": loss_evaluate(model, test_dataset),
                }
            )

        if val_loss < best_model[1]:
            best_model = (model, val_loss, epoch, train_loss)

        if early_stopping is not None and val_loss <= early_stopping:
            tqdm_handler.close()
            print(
                f"[Train] Early stopping: Train: {train_loss}, Val: {val_loss:.{precision}f}, Test: {loss_evaluate(model, test_dataset):.{precision}f}"
            )
            return model

        tqdm_handler.close()

    model = best_model[0]
    print(
        f"[Train] Training finished: Best Epoch {best_model[2]}, Train: {best_model[3]}, Val: {best_model[1]:.{precision}f}, Test: {loss_evaluate(model, test_dataset):.{precision}f}"
    )

    if use_wandb:
        wandb.log(
            {
                "final_val_loss": best_model[1],
                "final_train_loss": best_model[3],
                "final_test_loss": loss_evaluate(model, test_dataset),
                "best_epoch": best_model[2],
            }
        )

    return model
