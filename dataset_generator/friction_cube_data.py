from generation.data_generator import generate as gen1
from generation.dataset_generator import generate as gen2
import jax
from models.models import FrictionCube

# gen1(
#     "cube",
#     FrictionCube,
#     jax.random.PRNGKey(52),
#     random_models=30, # random size of the sphere
#     duration=3, # 3 seconds
#     trajectories=100, # 100 flugbahnen in parallel auf der gpu
#     save_as="friction_training_chunk_50",
# )
# gen2("friction_training_chunk_50", True, True)

# gen1(
#     "cube",
#     Cube,
#     jax.random.PRNGKey(22),
#     random_models=1,
#     duration=3,
#     trajectories=1000,
#     save_as="cube_small",
# )
# gen2("cube_small", False, False)

import numpy as np

hihi = np.array(
    [
        [1, 0.005, 0.0001, 0.05, 0.05, 0.05],  # est 0
        [0.9, 0.005, 0.0001, 0.07, 0.07, 0.07],
        [1, 0.005, 0.0001, 0.09, 0.09, 0.09],  # est 2
        [0.7, 0.005, 0.0001, 0.05, 0.06, 0.09],
        [0.3, 0.005, 0.0001, 0.02, 0.03, 0.01],
        [0.5, 0.005, 0.0001, 0.03, 0.05, 0.03],
        [0.8, 0.005, 0.0001, 0.01, 0.01, 0.04],
        [1, 0.005, 0.0001, 0.09, 0.05, 0.02],
        [0.8, 0.005, 0.0001, 0.03, 0.08, 0.03],
        [0.5, 0.005, 0.0001, 0.01, 0.01, 0.04],
        [1, 0.005, 0.0001, 0.15, 0.07, 0.20],
        [0.7, 0.005, 0.0001, 0.25, 0.15, 0.25],
        [0.9, 0.005, 0.0001, 0.25, 0.25, 0.25],
        [1, 0.005, 0.0001, 0.28, 0.28, 0.28],
        [0.3, 0.005, 0.0001, 0.12, 0.16, 0.21],
        [0.5, 0.005, 0.0001, 0.25, 0.12, 0.19],
        [0.3, 0.005, 0.0001, 0.20, 0.21, 0.20],
    ]
)  # est 16

for i, row in enumerate(hihi):
    gen1(
        "cube",
        FrictionCube,
        jax.random.PRNGKey(i),
        random_models=1,
        duration=3,
        trajectories=1000,
        save_as=f"cube_simulator_{0 + i}_friction",
        bypass_injection=row,
    )
    gen2(f"cube_simulator_{0 + i}_friction", False, False)
