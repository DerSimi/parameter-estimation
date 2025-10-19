import wandb
from utils import *
from jax_dataloader import ArrayDataset, DataLoader
import jax
import jax.numpy as jnp
from numdiff.estimation_mjx import estimate_param
import optax.losses
from time import sleep
from mujoco import MjModel, mjx
import numpy as np

wandb.login()


def estimate(
    ground_truth: jax.Array,
    estimation_set: ArrayDataset,
    init_param=np.array([0.1, 0.1, 0.1]),
    epochs: int = 25,
    batch_size: int = 256,
    alpha: float = 0.01,
    decay_steps: int = 100000,
    initial_lr: float = 0.0001,
):
    estimation_loader = DataLoader(
        estimation_set, batch_size=batch_size, shuffle=True, backend="jax"
    )

    scheduler = optax.cosine_decay_schedule(
        initial_lr, decay_steps=decay_steps, alpha=alpha
    )

    optim = optax.chain(
        optax.inject_hyperparams(optax.adamw)(learning_rate=scheduler),
    )

    model = MjModel.from_xml_path(f"data/cube.xml")
    model.opt.timestep = 0.01  # IMPORTANT CHANGE!!!!!!!!!!!!!!

    def param_inj(mjx_model: mjx.Model, param: jax.Array) -> mjx.Model:
        return mjx_model.replace(geom_size=mjx_model.geom_size.at[1].set(param))

    result = estimate_param(
        model=model,
        data_loader=estimation_loader,
        optimizer=optim,
        epochs=epochs,
        param=init_param,
        loss_fn=optax.losses.huber_loss,
        param_inj=param_inj,
        use_wandb=True,
    )

    error = ground_truth - result
    absolute_error = np.linalg.norm(error)
    aboslute_error_without_converge = np.linalg.norm(ground_truth - init_param)

    estimation_table = wandb.Table(
        columns=[
            "init_param",
            "result",
            "ground_truth",
            "error",
            "abs_error",
            "abs_error_without_converge",
            "epochs",
            "batch_size",
            "alpha",
            "decay_steps",
            "initial_lr",
        ],
        data=[
            [
                str(init_param.tolist()),
                str(result.tolist()),
                str(ground_truth.tolist()),
                str(error.tolist()),
                absolute_error,
                aboslute_error_without_converge,
                epochs,
                batch_size,
                alpha,
                decay_steps,
                initial_lr,
            ]
        ],
    )

    wandb.log({"estimation_properties": estimation_table})
    wandb.log({"absolute_error": absolute_error})

    return result


# PROJECT_NAME = "cube-numdiff-estimation-small-seeds-influence"
# PROJECT_NAME = "cube-numdiff-estimation-models-small-init"
PROJECT_NAME = "test-numdiff"

counter = 0

key = jax.random.PRNGKey(42)
key, split = jax.random.split(key)  # ignore


def sweep_models_estimation():
    global counter
    global key

    key, split = jax.random.split(key)

    with wandb.init(project=PROJECT_NAME) as run:
        run.name = f"est_{counter}"
        counter += 1
        config = wandb.config

        data_small_data = load_pickle(f"data/simulator/{config.dataset}.pkl")

        dx = data_small_data["dx"]
        dy = data_small_data["dy"]

        ground_truth = jax.numpy.array(dx[:, :3][0])

        state = dx[:, 3:]

        estimation_set = ArrayDataset(state, dy)

        init_param = np.array(
            numdiff_find_init_param(split, ground_truth, 0.05, 0.1)
        )  # find_init_param(split, ground_truth, 0.05, 0.1)
        # small: 0.05, 0.1
        # big: 0.2, 0.3
        estimate(ground_truth, estimation_set, init_param=init_param)
        sleep(1)


def sweep_seeds_estimation():
    global counter

    with wandb.init(project=PROJECT_NAME) as run:
        run.name = f"param_{counter}"
        counter += 1
        config = wandb.config

        data_small_data = load_pickle(
            f"data/simulator/cube_simulator_2.pkl"
        )  # est 2 with 0.09 x 0.09 x 0.09

        dx = data_small_data["dx"]
        dy = data_small_data["dy"]

        ground_truth = jax.numpy.array(dx[:, :3][0])

        state = dx[:, 3:]

        estimation_set = ArrayDataset(state, dy)

        init_param = numdiff_find_init_param(
            jax.random.PRNGKey(config.seed), ground_truth, 0.05, 0.1
        )
        # extra small: 0.01, 0.03
        # small: 0.05, 0.1
        # big: 0.2, 0.3

        estimate(ground_truth, estimation_set, init_param=init_param)
        sleep(1)


# 2: Define the search space
different_models_estimation_configuration = {
    "method": "grid",
    "metric": {"goal": "minimize", "name": "best_loss"},
    "parameters": {
        "dataset": {
            "values": [
                "cube_simulator_0",
                "cube_simulator_1",
                "cube_simulator_2",
                "cube_simulator_3",
                "cube_simulator_4",
                "cube_simulator_5",
                "cube_simulator_6",
                "cube_simulator_7",
                "cube_simulator_8",
                "cube_simulator_9",
                "cube_simulator_10",
                "cube_simulator_11",
                "cube_simulator_12",
                "cube_simulator_13",
                "cube_simulator_14",
                "cube_simulator_15",
                "cube_simulator_16",
            ]
        },
    },
}

different_seeds_estimation_configuration = {
    "method": "grid",
    "metric": {"goal": "minimize", "name": "best_loss"},
    "parameters": {
        "seed": {"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
    },
}

# 3: Start the sweep
sweep_id = wandb.sweep(
    sweep=different_models_estimation_configuration, project=PROJECT_NAME
)

wandb.agent(sweep_id, function=sweep_models_estimation, count=20)
