import numpy as np
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray
from mujoco import MjModel
from mujoco import mjx


class TrajectoryRandomization:

    def __init__(self, mj_model: MjModel, key: PRNGKeyArray, num: int):
        """
        Initializes an instance of the TrajectoryRandomization class.

        Args:
            mj_model (MjModel): The current MuJoCo model whose parameters will be randomized.
            key (PRNGKeyArray): A JAX random key to ensure reproducibility.
            num (int): The number of models to randomize.

        Returns:
            None
        """
        self.mj_model = mj_model
        self.key = key
        self.num = num

        self._change_log = []
        self._captured = False
        self.generate(self.key)  # First simulations to capture change
        self._captured = True  # Disable further capturing

    def generate(self, key: PRNGKeyArray) -> None:
        """
        Abstract method that randomizes mj_model parameters once. This method is used in the iterator.

        Args:
            key (PRNGKeyArray): A JAX random key to ensure reproducibility.

        Returns:
            None
        """
        raise NotImplementedError

    def generate_traj_start(self, key: PRNGKeyArray, mjx_data: mjx.Data) -> mjx.Data:
        """
        Abstract method to set up a random trajectory (position, velocity, etc.).

        Args:
            key (PRNGKeyArray): A JAX random key to ensure reproducibility.
            mjx_data (mjx.Data): The MuJoCo data object to be modified with the random trajectory.

        Returns:
            mjx.Data: The modified MuJoCo data object with the random trajectory.
        """
        raise NotImplementedError

    def set_property(self, geom_name: str, property: str, data: np.ndarray) -> None:
        """
        Overrides a property of a specified geom in the MuJoCo model.

        Args:
            geom_name (str): The name of the geom object to be overridden.
            property (str): The property of the geom object to be set.
            data (np.ndarray): The data to be inserted into the specified property.

        Returns:
            None
        """
        object = getattr(self.mj_model, "geom")(geom_name)
        setattr(object, property, data)

        if not self._captured:
            self._change_log.append((geom_name, property))

    def jax_representation(self) -> jax.Array:
        """
        Returns a JAX array representation of the properties modified by generate.

        This method concatenates the values of the properties that were modified by the generate method
        into a single JAX array. It is useful for obtaining a compact representation of the changes
        made to the MuJoCo model.

        Returns:
            jax.Array: A JAX array containing the concatenated values of the modified properties.
        """
        result = jnp.array([])

        for geom_name, property_name in self._change_log:
            obj = getattr(self.mj_model, "geom")(geom_name)
            value = getattr(obj, property_name)

            result = jnp.concatenate([result, jnp.array(value)])

        return result

    def __iter__(self):
        """
        Initializes the iterator for the TrajectoryRandomization class.

        This method sets up the initial state for iteration, including resetting the iteration count.

        Returns:
            self: The instance of the TrajectoryRandomization class.
        """
        self.iteration_count = 0
        return self

    def __next__(self):
        """
        Advances the iterator to the next state in the TrajectoryRandomization class.

        This method generates the next set of randomized parameters for the MuJoCo model and updates the iteration count.
        If the iteration count exceeds the specified number of parameters, it raises a StopIteration exception.

        Returns:
            MjModel: The MuJoCo model with the next set of randomized parameters.

        Raises:
            StopIteration: If the iteration count exceeds the specified number of parameters.
        """
        if self.iteration_count < self.num:
            self.key, seed = jax.random.split(self.key)

            self.generate(seed)
            self.iteration_count += 1
            return self.mj_model
        else:
            raise StopIteration
