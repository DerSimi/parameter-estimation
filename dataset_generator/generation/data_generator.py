from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm
from jaxtyping import PRNGKeyArray
import mujoco
from mujoco import mjx, MjModel
from generation.trajectory_randomization import TrajectoryRandomization
from einops import rearrange
from generation.debugging import *
from dataclasses import dataclass
from utils import save_pickle
import pickle


@dataclass
class StorageContainer:
    """
    This class is used for storing generated data.

    It is mostly from René Geist.
    """

    def __init__(
        self,
        model: mujoco.MjData,
        name: str,
        frames: int,
        random_models: int,
        trajectories: int,
        param_dim: int,
    ):
        self.name = name
        self.frames = frames
        self.random_models = random_models
        self.trajectories = trajectories
        self.nq, self.nv, self.nu = model.qpos.size, model.qvel.size, model.ctrl.size

        # State data
        self.time = np.empty((random_models, trajectories, frames))
        self.pvc = np.empty(
            (random_models, trajectories, frames, self.nq + self.nv + self.nu)
        )
        self.parameters = np.empty((random_models, param_dim))

    def save(self):
        path = f"./models/raw-data/{self.name}.pkl"
        save_pickle(self.__dict__, path)

    @classmethod
    def load(cls, path):
        my_model = {}
        for name in cls.__annotations__:
            file_name = "./models/raw-data/".join((name, "pkl"))
            with open("/".join((path, file_name)), "rb") as f:
                my_model[name] = pickle.load(f)
        return cls(**my_model)


""""
This function inserts randomized starting points into mjx.Data.

mjx_data: Mjx data
key: Jax random key
trajectories: Amount of trajectories
function: The function which discribes what part of the model is randomized
"""


def randomize_mjstate(
    mjx_data: mjx.Data,
    key: PRNGKeyArray,
    trajectories: int,
    function: Callable[[PRNGKeyArray, mjx.Data], mjx.Data],
) -> mjx.Data:
    """
    Randomizes the state of the MuJoCo model.

    This function is from René Geist

    Args:
        key (PRNGKeyArray): A JAX random key to ensure reproducibility.
        model (MjModel): The MuJoCo model whose state will be randomized.
        data (mjx.MjData): The MuJoCo data object to be modified with the random state.

    Returns:
        mjx.MjData: The modified MuJoCo data object with the randomized state.
    """

    rng = jax.random.split(key, trajectories)
    return jax.vmap(function, in_axes=(0, None))(rng, mjx_data)


def generate(
    name: str,
    trajRand: TrajectoryRandomization,
    key: PRNGKeyArray,
    random_models: int,
    duration: int,
    trajectories: int,
    save_as: str = None,
    bypass_injection=None,
) -> np.ndarray:
    """
    Generates data by simulating trajectories using the provided TrajectoryRandomization instance, which also enables
    randomization of model parameters.

    Args:
        name (str): Name of the model in the raw-data folder.
        trajRand (TrajectoryRandomization): An instance of the TrajectoryRandomization class used to randomize trajectories.
        key (PRNGKeyArray): A JAX random key to ensure reproducibility.
        random_models (int): Number of random models to generate.
        duration (int): Duration of each trajectory in time steps.
        trajectories (int): Number of trajectories per model.
        save_as (str, optional): Custom file name to save the generated dataset. Defaults to None.

    Returns:
        None
    """
    mj_model = MjModel.from_xml_path(f"models/{name}.xml")
    mj_model.opt.timestep = 0.006756756756756757  # set to 100hz

    print(
        f"[Data] Loading model: {name}",
        f"but save as {save_as}" if save_as != None else "",
    )
    name = name if save_as == None else save_as

    key, seed = jax.random.split(key)
    trajRand = trajRand(mj_model, seed, random_models)

    frequency = int(1 / mj_model.opt.timestep)
    frames = frequency * duration
    mj_data = mujoco.MjData(mj_model)

    jit_forward = jax.jit(jax.vmap(mjx.forward, in_axes=(None, 0)))
    jit_step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))

    sc = StorageContainer(
        mj_data,
        name,
        frames,
        trajRand.num,
        trajectories,
        len(trajRand.jax_representation()),
    )

    print(
        f"[Data] Starting generation: Freq: {frequency} Hz, Models: {trajRand.num}, Traj: {trajectories}, Duration: {duration} s"
    )

    for model_idx, mj_model in tqdm(
        enumerate(trajRand), total=trajRand.num, desc="Model Progress"
    ):  # iterate over randomized model parameters
        if bypass_injection is not None:
            # mj_model.geom("cube").friction = bypass_injection[:3]
            mj_model.geom("cube").size = bypass_injection[:3]

        mjx_model = mjx.put_model(mj_model)
        mjx_data = mjx.put_data(mj_model, mj_data)

        key, seed = jax.random.split(key)

        batched_mjx_data = randomize_mjstate(
            mjx_data, seed, trajectories, trajRand.generate_traj_start
        )  # split this trajectory later on to safe memory
        batched_mjx_data = jit_forward(mjx_model, batched_mjx_data)

        def jit_step_scan(mjx_data_batched, _):
            mjx_data_batched = jit_step(mjx_model, mjx_data_batched)
            return (
                mjx_data_batched,
                jnp.c_[
                    mjx_data_batched.qpos,
                    mjx_data_batched.qvel,
                    mjx_data_batched.ctrl,
                    mjx_data_batched.time,
                ],
            )

        data_pvct = jax.lax.scan(
            jit_step_scan,
            batched_mjx_data,
            xs=None,
            length=int(duration / mj_model.opt.timestep),
        )[1]
        data_pvct = jnp.transpose(data_pvct, (1, 0, 2))  # trajectories, frames, pvct

        sc.pvc[model_idx] = data_pvct[..., :13]
        sc.time[model_idx] = data_pvct[..., 13]

        if bypass_injection is not None:
            sc.parameters[model_idx] = jax.numpy.array(bypass_injection)
        else:
            sc.parameters[model_idx] = trajRand.jax_representation()
    sc.save()

    print("[Data] Generated models:")
    for param in sc.parameters:
        print(param)

    # Run Renés debug methods
    sc.pvc = rearrange(
        sc.pvc, "model trajectory frame data -> (model trajectory) frame data"
    )
    sc.time = rearrange(sc.time, "model trajectory frame -> (model trajectory) frame")

    # trajectories_stacked = rearrange(sc.pvc[:3], "x frame data -> (x frame) data")
    # # # this of course can't reflext the varring size :)
    # render_trajectory(trajectories_stacked, mj_model, fps=frequency, path="./trajectory.mp4")

    # plot_trajectory(sc.pvc, plotNtraj=10)
    # plot_timesteps(sc.time)
