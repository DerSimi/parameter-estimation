from typing import Callable, Optional, Tuple, Union
import jax
from jax_dataloader import DataLoader
import jax.numpy as jnp
from jaxtyping import PyTree
from mujoco import mjx, MjModel, MjData
from optax import GradientTransformation, apply_updates
from utils import compute_value_grad
from tqdm import tqdm

jit_step = jax.jit(mjx.step)

# TODO:
# CODE BASE OUTDATED, FIX AVERAGE LOSS, INSERT WANDB LOGGING


# state: pos, quaternion, velocity, angular velocity (13)
# @jax.jit
# state difference = next_state - state
def calc_step(mjx_model: mjx.Model, mjx_data: mjx.Data, state: jax.Array) -> jax.Array:
    result = jit_step(mjx_model, mjx_data.replace(qpos=state[:7], qvel=state[7:13]))

    return (
        jnp.concatenate(
            [result.qpos[:3], result.qpos[3:7], result.qvel[:3], result.qvel[3:6]]
        )
        - state
    )


# @jit_with_static(static_argnames=["param_inj", "loss_fn"])
@compute_value_grad(argnums=4)
def general_loss(
    mjx_model: mjx.Model,
    mjx_data: mjx.Data,
    param_inj: Callable[[mjx.Model, jax.Array], mjx.Model],
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    param: jax.Array,
    x: jax.Array,
    y: jax.Array,
) -> Tuple[float, jax.Array]:
    assert param.ndim == 1, "x1 must be one dimensional"
    assert x.ndim == 2, "x2 must be two dimensional"
    assert y.ndim == 2, "y must be two dimensional"

    mjx_model = param_inj(mjx_model, param)
    prediction = jax.vmap(calc_step, in_axes=(None, None, 0))(mjx_model, mjx_data, x)
    return jnp.mean(loss_fn(prediction, y))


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
) -> jax.Array:
    assert param.ndim == 1, "param must be one dimensional"

    def loss(x1, x2, y):
        return general_loss(mjx.put_model(model), mjx.put_data(model, MjData(model)), param_inj, loss_fn, x1, x2, y)

    opt_state = optimizer.init(param)
    best_param = (None, float("inf"), None)

    print("[ParamEst] Start estimation with init parameter", param)

    @jax.jit
    def make_step(
        opt_state: PyTree,
        param: jax.Array,
        x: jax.Array,
        y: jax.Array,
    ):
        _loss, grads = loss(param, x, y)  # this returns already the gradients!!!
        print("ES RETURNED:", _loss, grads)
        updates, opt_state = optimizer.update(grads, opt_state, param)

        return apply_updates(param, updates), opt_state, _loss

    bar_format = (
        "{l_bar}{bar} | Batch: {n_fmt}/{total_fmt} | Elapsed: {elapsed} | {unit}"
    )

    for epoch in range(epochs):
        tqdm_handler = tqdm(
            data_loader,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=True,
            bar_format=bar_format,
        )
        _loss = 0

        for x, y in tqdm_handler:
            param, opt_state, _loss = make_step(opt_state, param, x, y)

            tqdm_handler.unit = f"Loss: {_loss:.{precision}f}"
            tqdm_handler.refresh()

        if _loss < best_param[1]:
            best_param = (param, _loss, epoch)

        if early_stopping is not None and _loss <= early_stopping:
            tqdm_handler.close()
            print(f"[ParamEst] Early stopping: Loss: {_loss:.{precision}f}")
            return param

        tqdm_handler.close()

    print(
        f"[ParamEst] Estimation finished: Best Epoch: {best_param[2]}, Loss: {best_param[1]:.{precision}f}"
    )

    return best_param[0]
