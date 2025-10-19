from typing import Callable, Optional, Tuple, Union
import jax
from jax_dataloader import DataLoader
from jaxtyping import PyTree
from mujoco import mjx, MjModel, MjData
from optax import GradientTransformation, apply_updates
from tqdm import tqdm
import wandb
import numpy as np
import jax.numpy as jnp
from scipy.optimize import approx_fprime

jit_step = jax.jit(mjx.step)
jit_forward = jax.jit(mjx.forward)


@jax.jit
def calc_step(mjx_model: mjx.Model, mjx_data: mjx.Data, state: jax.Array) -> jax.Array:
    tmp = jit_forward(mjx_model, mjx_data.replace(qpos=state[:7], qvel=state[7:13]))
    result = jit_step(mjx_model, tmp)
    return jnp.concatenate([result.qpos, result.qvel]) - state


def general_loss(
    mj_model: MjModel,
    param_inj: Callable[[MjModel, any], MjModel],
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    param,
    state: jax.Array,
    y: jax.Array,
) -> float:
    assert param.ndim == 1, "param must be one dimensional"
    assert state.ndim == 2, "state must be two dimensional"
    assert y.ndim == 2, "y must be two dimensional"

    mj_model = param_inj(mj_model, param)
    mj_data = MjData(mj_model)

    mjx_model = mjx.put_model(mj_model)
    mjx_data = mjx.put_data(mj_model, mj_data)

    prediction = jax.vmap(calc_step, in_axes=(None, None, 0))(
        mjx_model, mjx_data, state
    )

    return jnp.mean(loss_fn(prediction, y))


def value_and_grad_loss(
    mj_model: MjModel,
    param_inj: Callable[[MjModel, any], MjModel],
    loss_fn: Callable[[np.ndarray, np.ndarray], float],
    param: np.ndarray,
    x,
    y,
    max_epoch: int,
    epoch: int,
    lower_epsilon: float = 1e-7,
    upper_epsilon: float = 1e-4,
) -> Tuple[float, np.ndarray]:
    epsilon = lower_epsilon * (epoch / max_epoch) + upper_epsilon * (
        1 - epoch / max_epoch
    )

    param = np.asarray(param, dtype=float)

    loss_value = general_loss(mj_model, param_inj, loss_fn, param, x, y)

    gradient = np.zeros_like(param)

    def wrapper(p: np.ndarray) -> float:
        return general_loss(mj_model, param_inj, loss_fn, p, x, y)

    gradient = approx_fprime(param, wrapper, epsilon)

    return loss_value, gradient


def estimate_param(
    model: MjModel,
    data_loader: DataLoader,
    optimizer: GradientTransformation,
    epochs: int,
    param,
    loss_fn: Callable[[jax.Array, jax.Array], jax.Array],
    param_inj: Callable[[MjModel, any], MjModel],
    early_stopping: Optional[Union[None, float]] = None,
    precision=5,
    use_wandb=False,
) -> jax.Array:
    assert param.ndim == 1, "param must be one dimensional"

    def loss(x1, x2, y):
        return value_and_grad_loss(model, param_inj, loss_fn, x1, x2, y)

    opt_state = optimizer.init(param)
    best_param = (None, float("inf"), None)

    print("[ParamEst] Start estimation with init parameter", param)

    def make_step(
        opt_state: PyTree, param: jax.Array, x: jax.Array, y: jax.Array, epoch: int
    ):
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
            param, opt_state, _loss = make_step(opt_state, param, x, y, epoch=epoch)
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
