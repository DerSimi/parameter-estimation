from generation.data_generator import generate as gen1
from generation.dataset_generator import generate as gen2
import jax
from models.models import Sphere

# gen1(
#     "sphere",
#     Sphere,
#     jax.random.PRNGKey(52),
#     random_models=30,  # random size of the sphere
#     duration=3,  # 3 seconds
#     trajectories=100,  # 100 flugbahnen in parallel auf der gpu
#     save_as="sphere_large",
# )
# gen2("sphere_large", True, True)

gen1(
    "sphere",
    Sphere,
    jax.random.PRNGKey(22),
    random_models=1,
    duration=3,
    trajectories=1000,
    save_as="sphere_small1",
)
gen2("sphere_small1", False, False)

gen1(
    "sphere",
    Sphere,
    jax.random.PRNGKey(22),
    random_models=1,
    duration=3,
    trajectories=1,
    save_as="sphere_small",
)
gen2("sphere_small", False, False)
