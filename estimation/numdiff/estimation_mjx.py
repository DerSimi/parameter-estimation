from typing import Callable, Optional, Tuple, Union
import jax
from jax_dataloader import DataLoader
import jax.numpy as jnp
from jaxtyping import PyTree
from mujoco import mjx, MjModel, MjData
from optax import GradientTransformation, apply_updates
from utils import jit_with_static
from tqdm import tqdm
import wandb
import finitediffx as fdx

jit_step = jax.jit(mjx.step)
jit_forward = jax.jit(mjx.forward)


@jax.jit
def calc_step(mjx_model: mjx.Model, mjx_data: mjx.Data, state: jax.Array) -> jax.Array:
    tmp = jit_forward(mjx_model, mjx_data.replace(qpos=state[:7], qvel=state[7:13]))
    result = jit_step(mjx_model, tmp)
    return jnp.concatenate([result.qpos, result.qvel]) - state


# @jit_with_static(static_argnames=["param_inj", "loss_fn"])
def general_loss(
    mjx_model: mjx.Model,
    mjx_data: mjx.Data,
    param_inj: Callable[[mjx.Model, jax.Array], mjx.Model],
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    param: jax.Array,
    state: jax.Array,
    
    y: jax.Array,
) -> float:
    assert param.ndim == 1, "param must be one dimensional"
    assert state.ndim == 2, "state must be two dimensional"
    assert y.ndim == 2, "y must be two dimensional"

    mjx_model = param_inj(mjx_model, param)

    mjx_data = jit_forward(mjx_model, mjx_data)  # inserted

    prediction = jax.vmap(calc_step, in_axes=(None, None, 0))(
        mjx_model, mjx_data, state
    )

    return jnp.mean(loss_fn(prediction, y))

general_loss = jax.jit(general_loss, static_argnames=["param_inj", "loss_fn"])
general_loss = jax.jit(fdx.value_and_fgrad(func=general_loss, argnums=4), static_argnames=["param_inj", "loss_fn"])


def estimate_param(
    model: MjModel,
    data_loader: DataLoader,
    optimizer: GradientTransformation,
    epochs: int,
    param: jax.Array,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    param_inj: Callable[[MjModel, jax.Array], MjModel],
    early_stopping: Optional[Union[None, float]] = None,
    precision=5,
    use_wandb=False,
) -> jax.Array:
    assert param.ndim == 1, "param must be one dimensional"

    def loss(param, state, y):
        return general_loss(
            mjx.put_model(model),
            mjx.put_data(model, MjData(model)),
            param_inj,
            loss_fn,
            param,
            state,
            y,
        )

    opt_state = optimizer.init(param)
    best_param = (None, float("inf"), None)

    print("[ParamEst] Start estimation with init parameter", param)

    @jax.jit
    def make_step(opt_state: PyTree, param: jax.Array, x: jax.Array, y: jax.Array):
        _loss, grads = loss(param, x, y)  # this returns already the gradients!!!
        updates, opt_state = optimizer.update(grads, opt_state, param)

        return apply_updates(param, updates), opt_state, _loss

    bar_format = (
        "{l_bar}{bar} | Batch: {n_fmt}/{total_fmt} | Elapsed: {elapsed} | {unit}"
    )

    # Set initial loss
    avg_loss = 0
    for x, y in data_loader:
        avg_loss += loss(param, x, y)[0]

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
            param, opt_state, _loss = make_step(opt_state, param, x, y)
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
