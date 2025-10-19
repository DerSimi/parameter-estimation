import jax.numpy as jnp
import mujoco
import mediapy as media
from tqdm import tqdm
import matplotlib.pyplot as plt

"""
This is a collection of useful debugging function and its code is from René Geist.
"""

def update_mjstate(model: mujoco.MjModel, data: mujoco.MjData, pvc):
    # nq: Number of position variables (degrees of freedom).
    # nv: Number of velocity variables (rates of change of the positions).
    # nu: Number of control variables (actuators or inputs).
    nq, nv, nu = model.nq, model.nv, model.nu
    data.qpos = pvc[:nq]
    data.qvel = pvc[nq : nq + nv]
    data.ctrl = pvc[nq + nv : nq + nv + nu]
    return data


def render_trajectory(
    traj: jnp.array,
    m: mujoco.MjModel,
    fps=100,
    height=480,
    width=640,
    vis_contacts=True,
    path="./trajectory.mp4",
):
    print("Rendering trajectory...")
    data = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height, width)
    frames = []

    options = mujoco.MjvOption()

    if vis_contacts:
        # visualize contact frames and forces, make body transparent
        mujoco.mjv_defaultOption(options)
        # options.frame = mujoco.mjtFrame.mjFRAME_GEOM  # Show body frames
        options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True

        # tweak scales of contact visualization elements
        m.vis.scale.contactwidth = 0.05
        m.vis.scale.contactheight = 0.015
        m.vis.scale.forcewidth = 0.03
        m.vis.map.force = 0.2

    for i in tqdm(range(traj.shape[0])):
        data = update_mjstate(m, data, traj[i])
        mujoco.mj_forward(m, data)
        renderer.update_scene(data, camera="track", scene_option=options)
        frame = renderer.render()
        frames.append(frame)

    media.write_video(path, frames, fps=fps)


def plot_timesteps(timesteps):
    """Plot the distribution of time steps as a sanity check"""
    assert timesteps.ndim == 2, "timesteps must have shape (Ntraj, n_steps)"

    delta_t = (timesteps[:, 1:] - timesteps[:, :-1]).flatten()

    plt.figure(figsize=(10, 10))
    plt.hist(delta_t, bins=100)
    plt.savefig("./time_step.png")
    plt.show()


# This does plot the first tree elements of qpos (t, 7), so the position of each trajectory at each step in time
def plot_trajectory(pvc, plotNtraj=4):
    assert pvc.ndim == 3, "pvc must have shape (Ntraj, n_steps, n_pvct)"

    fig, ax = plt.subplots(1, 3, figsize=(10, 10))  # three sub plots
    for i in range(plotNtraj):  # each trajectory writes into each sub plot
        traj = pvc[i]
        ax[0].plot(traj[:, 0])
        ax[1].plot(traj[:, 1])
        ax[2].plot(traj[:, 2])

    plt.savefig("./trajectories.png")
    plt.show()
