import os
import pickle


def norm(x, mean, std):
    """Normalizes an array x with mean and std via broadcasting:
    https://numpy.org/doc/stable/user/basics.broadcasting.html
    """
    return (x - mean) / std


def load_pickle(path: str) -> dict:
    """Load pickle file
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

def unorm(x, mean, std):
    """Reverses the normalization of an array x with mean and std via broadcasting."""
    return x * std + mean
