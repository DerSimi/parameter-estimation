import wandb
from utils import *
from jax_dataloader import ArrayDataset, DataLoader
import numpy as np
import jax
import jax.numpy as jnp
from blackbox.network import NeuralNetwork, save_network, load_network
from blackbox.training import train_net
from blackbox.estimation import estimate_param
import optax.losses
from time import sleep

wandb.login()

large_data = load_pickle("data/simulator/training_chunk.pkl")

dx_large = large_data["dx"]
dy_large = large_data["dy"]

# Split dx into parameter and state data
parameter = dx_large[
    :, :3
]  # in my example the two other values are always 0, so choose '1'
state = dx_large[:, 3:]

# Shuffle data
np.random.seed(42)
indices = np.random.permutation(parameter.shape[0])

parameter = parameter[indices]
state = state[indices]
dy_large = dy_large[indices]

split_index_train = int(0.8 * parameter.shape[0])
split_index_val = int(0.9 * parameter.shape[0])

# Split the data into training, validation, and test sets (80:10:10)
param_train, param_val, param_test = (
    parameter[:split_index_train],
    parameter[split_index_train:split_index_val],
    parameter[split_index_val:],
)
state_train, state_val, state_test = (
    state[:split_index_train],
    state[split_index_train:split_index_val],
    state[split_index_val:],
)
dy_train, dy_val, dy_test = (
    dy_large[:split_index_train],
    dy_large[split_index_train:split_index_val],
    dy_large[split_index_val:],
)

# Print the shapes to verify
print("Dataset shapes:")
print(param_train.shape, state_train.shape, dy_train.shape)
print(param_val.shape, state_val.shape, dy_val.shape)
print(param_test.shape, state_test.shape, dy_test.shape)

train_set = ArrayDataset(param_train, state_train, dy_train)
val_set = ArrayDataset(param_val, state_val, dy_val)
test_set = ArrayDataset(param_test, state_test, dy_test)

d_mean_x = large_data["mean_x"]
d_std_x = large_data["std_x"]
d_mean_y = large_data["mean_y"]
d_std_y = large_data["std_y"]

print("Normalization:", d_mean_x.shape, d_std_x.shape, d_mean_y.shape, d_std_y.shape)


# Trains the neural network
def train(
    seed: int = 42,
    hidden_width: int = 400,
    hidden_layers: int = 5,
    epochs: int = 50,
    batch_size: int = 256,
    alpha: float = 0.01,
    decay_steps: int = 100000,
    initial_lr: float = 0.001,
) -> NeuralNetwork:
    train_table = wandb.Table(
        columns=[
            "seed",
            "hidden_width",
            "hidden_layers",
            "epochs",
            "batch_size",
            "alpha",
            "decay_steps",
            "initial_lr",
        ],
        data=[
            [
                seed,
                hidden_width,
                hidden_layers,
                epochs,
                batch_size,
                alpha,
                decay_steps,
                initial_lr,
            ]
        ],
    )

    wandb.log({"train_properties": train_table})

    nn = NeuralNetwork(jax.random.PRNGKey(seed), hidden_layers, hidden_width, 3, 13, 13)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, backend="jax"
    )

    lr = optax.cosine_decay_schedule(initial_lr, decay_steps=decay_steps, alpha=alpha)
    optim = optax.inject_hyperparams(optax.adamw)(learning_rate=lr)

    nn = train_net(
        nn,
        train_loader,
        val_set,
        test_set,
        optim,
        epochs=epochs,
        loss_fn=optax.losses.huber_loss,
        use_wandb=True,
    )

    save_network(nn, f"data/simulator/blackbox_{wandb.run.name}")

    return nn


def estimate(
    nn: NeuralNetwork,
    ground_truth: jax.Array,
    estimation_set: ArrayDataset,
    init_param: jax.Array = jax.numpy.array([0.1, 0.1, 0.1]),
    epochs: int = 50,
    batch_size: int = 256,
    alpha: float = 0.01,
    decay_steps: int = 100000,
    initial_lr: float = 0.001,
):
    estimation_loader = DataLoader(
        estimation_set, batch_size=batch_size, shuffle=True, backend="jax"
    )

    lr = optax.cosine_decay_schedule(initial_lr, decay_steps=decay_steps, alpha=alpha)
    optim = optax.inject_hyperparams(optax.adamw)(learning_rate=lr)

    result = estimate_param(
        nn,
        estimation_loader,
        optimizer=optim,
        epochs=epochs,
        param=norm(init_param, d_mean_x[:3], d_std_x[:3]),
        loss_fn=optax.losses.huber_loss,
        use_wandb=True,
    )
    # Normalize initial param,
    # this isn't necessary, but make things more intutive.
    
    result = unnorm(result, d_mean_x[:3], d_std_x[:3])

    error = ground_truth - result
    absolute_error = jnp.linalg.norm(error)
    aboslute_error_without_converge = jnp.linalg.norm(ground_truth - init_param)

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


# PROJECT_NAME = "cube-blackbox-estimation-small-seeds-influence"
# PROJECT_NAME = "finalist-simulator-influence-sweep"
PROJECT_NAME = "test-blackbox"
# PROJECT_NAME = "cube-blackbox-network-sweep"

counter = 0


def sweep_network():
    global counter

    with wandb.init(project=PROJECT_NAME) as run:
        run.name = f"nn_{counter}"
        counter += 1
        config = wandb.config

        train(seed=config.seed)

        sleep(5)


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

        # Normalize data w.r.t. training data
        dx = norm(dx, d_mean_x, d_std_x)
        dy = norm(dy, d_mean_y, d_std_y)

        state = dx[:, 3:]

        estimation_set = ArrayDataset(state, dy)

        init_param = blackbox_find_init_param(split, ground_truth, 0.05, 0.1)
        # extra small: 0.01, 0.03
        # small: 0.05, 0.1
        # big: 0.2, 0.3
        nn = load_network(f"data/simulator/blackbox_nn_1")
        estimate(nn, ground_truth, estimation_set, init_param=init_param)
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

        # Normalize data w.r.t. training data
        dx = norm(dx, d_mean_x, d_std_x)
        dy = norm(dy, d_mean_y, d_std_y)

        state = dx[:, 3:]

        estimation_set = ArrayDataset(state, dy)

        nn = load_network(f"data/simulator/blackbox_nn_1")

        init_param = blackbox_find_init_param(
            jax.random.PRNGKey(config.seed), ground_truth, 0.05, 0.1
        )
        # extra small: 0.01, 0.03
        # small: 0.05, 0.1
        # big: 0.2, 0.3

        estimate(nn, ground_truth, estimation_set, init_param=init_param)
        sleep(1)


# 2: Define the search space
seeds_network_configuration = {
    "method": "grid",
    "metric": {"goal": "minimize", "name": "final_test_loss"},
    "parameters": {
        "seed": {"values": [42, 202, 16]},
    },
}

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
