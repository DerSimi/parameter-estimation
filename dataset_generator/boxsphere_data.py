from generation.data_generator import generate as gen1
from generation.dataset_generator import generate as gen2
import jax
from models.models import Boxsphere

gen1(
    "boxsphere",
    Boxsphere,
    jax.random.PRNGKey(52),
    random_models=30, # random size of the sphere
    duration=3, # 3 seconds
    trajectories=100, # 100 flugbahnen in parallel auf der gpu
    save_as="boxsphere_large_no_delta_NORM",
)
gen2("boxsphere_large_no_delta_NORM", True, True)

gen1(
    "boxsphere",
    Boxsphere,
    jax.random.PRNGKey(22),
    random_models=1,
    duration=3,
    trajectories=1000,
    save_as="boxsphere_small_no_delta_NORM",
)
gen2("boxsphere_small_no_delta_NORM", False, False)

