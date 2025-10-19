from generation.data_generator import generate
from generation.trajectory_randomization import TrajectoryRandomization
import jax
from jaxtyping import PRNGKeyArray
import jax.numpy as jnp
import numpy as np
import random

class Boxsphere(TrajectoryRandomization):
    def generate(self, key: PRNGKeyArray):
        self.set_property(
            "green_sphere",
            "size",
            np.array([jax.random.uniform(key, minval=0.05, maxval=0.3), 0.0, 0.0]),
        )

        key1, key2, key3 = jax.random.split(key, 3)

        self.set_property(
            "red_box",
            "size",
            np.array(
                [
                    jax.random.uniform(key1, minval=0.05, maxval=0.28),
                    jax.random.uniform(key2, minval=0.05, maxval=0.28),
                    jax.random.uniform(key3, minval=0.05, maxval=0.28),
                ]
            ),
        )

    def generate_traj_start(self, rng, mjx_data):
        rng = jax.random.split(rng, 4)
        qpos = jax.random.uniform(rng[0], (3,)) + 0.9
        # Initializing cube inside the ground would result in bad data

        qrot = jax.random.uniform(rng[1], (4,))
        qvel = jax.random.uniform(rng[2], (6,), minval=-1, maxval=1)
        qvel = qvel * jax.random.bernoulli(rng[3], 0.9, shape=qvel.shape)

        return mjx_data.replace(qpos=jnp.r_[qpos, qrot], qvel=qvel)


class Cube(TrajectoryRandomization):
    def generate(self, key: PRNGKeyArray):
        key1, key2, key3 = jax.random.split(key, 3)

        self.set_property(
            "cube",
            "size",
            np.array(
                [
                    jax.random.uniform(key1, minval=0.05, maxval=0.28), # size 
                    jax.random.uniform(key2, minval=0.05, maxval=0.28),
                    jax.random.uniform(key3, minval=0.05, maxval=0.28),
                ]
            ),
        )

    def generate_traj_start(self, rng, mjx_data):
        rng = jax.random.split(rng, 4)
        qpos = jax.random.uniform(rng[0], (3,)) + 0.2
        # Initializing cube inside the ground would result in bad data

        qrot = jax.random.uniform(rng[1], (4,))
        
        # If this should fail, use Renés new code:
        # qrot should shoudn't be zero to avoid nans
        # qrot = jax.random.normal(rng[1], (4,)) + 1e-8
        # qrot = qrot / jnp.linalg.norm(qrot)
        
        qvel = jax.random.uniform(rng[2], (6,), minval=-1, maxval=1)
        qvel = qvel * jax.random.bernoulli(rng[3], 0.9, shape=qvel.shape)

        return mjx_data.replace(qpos=jnp.r_[qpos, qrot], qvel=qvel)


class FrictionCube(TrajectoryRandomization):
    def generate(self, key: PRNGKeyArray):
        key1, key2, key3 = jax.random.split(key, 3)
        
        if random.choice([True, False]):
            self.set_property(
                "cube",
                "friction",
                np.array([jax.random.uniform(key1, minval=0.1, maxval=1.0), 0.005, 0.0001]),
            )
        else:
            self.set_property(
                "cube",
                "friction",
                np.array([1.0, 0.005, 0.0001]),
            )

        self.set_property(
            "cube",
            "size",
            np.array(
                [
                    jax.random.uniform(key1, minval=0.05, maxval=0.28),
                    jax.random.uniform(key2, minval=0.05, maxval=0.28),
                    jax.random.uniform(key3, minval=0.05, maxval=0.28),
                ]
            ),
        )

    def generate_traj_start(self, rng, mjx_data):
        rng = jax.random.split(rng, 4)
        qpos = jax.random.uniform(rng[0], (3,)) + 0.2
        # Initializing cube inside the ground would result in bad data

        qrot = jax.random.uniform(rng[1], (4,))
        qvel = jax.random.uniform(rng[2], (6,), minval=-1, maxval=1)
        qvel = qvel * jax.random.bernoulli(rng[3], 0.9, shape=qvel.shape)

        return mjx_data.replace(qpos=jnp.r_[qpos, qrot], qvel=qvel)


class Sphere(TrajectoryRandomization):
    def generate(self, key: PRNGKeyArray):
        self.set_property(
            "green_sphere",
            "size",
            np.array([jax.random.uniform(key, minval=0.03, maxval=0.28), 0.0, 0.0]),
        )

    def generate_traj_start(self, rng, mjx_data):
        rng = jax.random.split(rng, 4)
        qpos = jax.random.uniform(rng[0], (3,)) + 0.3
        # Initializing cube inside the ground would result in bad data

        qrot = jax.random.uniform(rng[1], (4,))
        qvel = jax.random.uniform(rng[2], (6,), minval=-1, maxval=1)
        qvel = qvel * jax.random.bernoulli(rng[3], 0.9, shape=qvel.shape)

        return mjx_data.replace(qpos=jnp.r_[qpos, qrot], qvel=qvel)
