import os
from utils import load_pickle, save_pickle, norm
import numpy as np
from einops import rearrange


def generate(name: str, normalize_inputs: bool, normalize_outputs: bool):
    """
    Generates a dataset by using the output of data_generator.py. It builds pairs with the following form:
    param + state => next state delta.

    Args:
        name (str): Name of the model in the raw-data folder.
        normalize_inputs (bool): Whether to normalize the inputs.
        normalize_outputs (bool): Whether to normalize the outputs.

    Returns:
        None
    """
    print(f"[Data set] Loading model: {name}")

    path = os.getcwd() + f"/models/raw-data/{name}.pkl"

    if not os.path.exists(path):
        print(f"[Data set] {name} not found. Start generation.")

    training_data = load_pickle(path)

    pvc = training_data["pvc"]
    parameters = training_data["parameters"]

    print(
        f"[Data set] Loaded {name}: "
        f"Models: {pvc.shape[0]}, "
        f"Parameter Dimension: {parameters.shape[1]}, "
        f"Trajectories: {pvc.shape[1]}, "
        f"Frames per Trajectory: {pvc.shape[2]}, "
        f"State Dimension: {pvc.shape[3]}"
    )
    
    # State delta code
    dx = pvc[
        :, :, :-1, :
    ]  # keep models, trajectories, remove last one from frame, keep data
    dy = pvc[:, :, 1:, :] - pvc[:, :, :-1, :]  # state delta
    
    # Absolute next state     
    # dx = pvc[:, :, :-1, :]
    # dy = pvc[:, :, 1:, :]

    print("[Data set] dx:", dx.shape, "dy", dy.shape)
    # assert np.array_equal(dy[10][40][10], pvc[10][40][11] - pvc[10][40][10])

    # Injects parameters to dx structure
    parameters_expandeded = parameters[
        :, np.newaxis, np.newaxis, :
    ]  # (models, 1, 1, Parameter Dimension)
    parameters_broadcasted = np.broadcast_to(parameters_expandeded, (*dx.shape[:3], parameters.shape[1]))
    dx = np.concatenate(
        (parameters_broadcasted, dx), axis=-1
    )  # (models, trajectories, frames - 1, Param. Dim + State Dim.)

    # assert np.array_equal(dx[0][0][0][:3], parameters[0])
    # assert np.array_equal(dx[15][0][298][:3], parameters[15])
    # assert np.array_equal(dx[11][99][55][:3], parameters[11])
    # assert np.array_equal(dx[29][99][298][:3], parameters[29])

    print("[Data set] after parameter injection:", dx.shape)

    # TODO: add normalization
    if normalize_inputs:
        x_mean = dx.mean(axis=(0, 1, 2))
        x_std = dx.std(axis=(0, 1, 2))
        x_std = np.where(
            x_std == 0, 1, x_std
        )  # If std=0, then set to 1 to avoid devision by zero

        dx = norm(dx, x_mean, x_std)
    else:
        x_mean, x_std = np.zeros(dx.shape[-1]), np.ones(dx.shape[-1])

    if normalize_outputs:
        y_mean = dy.mean(axis=(0, 1, 2))
        y_std = dy.std(axis=(0, 1, 2))
        y_std = np.where(y_std == 0, 1, y_std)

        dy = norm(dy, y_mean, y_std)
    else:
        y_mean, y_std = np.zeros(dy.shape[-1]), np.ones(dy.shape[-1])
    
    # Stack data
    dx = rearrange(dx, "model trajectory frame data -> (model trajectory frame) data")
    dy = rearrange(dy, "model trajectory frame data -> (model trajectory frame) data")

    # Save data
    storage = {
        "mean_x": x_mean,
        "std_x": x_std,
        "mean_y": y_mean,
        "std_y": y_std,
        "dx": dx,
        "dy": dy,
    }

    save_pickle(storage, f"./models/training-data/{name}.pkl")
    
    print("[Data set] reshaped: dx:", dx.shape, "dy", dy.shape)
