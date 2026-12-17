# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.envs import ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .gr_env_cfg import GrEnvCfg as TrainGrEnvCfg


@configclass
class GrEnvCfg(TrainGrEnvCfg):
    """Play-time config that reuses the simplified training environment."""

    play = True

    # Elevated side view aimed slightly above the table to follow the lifted object; kept side-on
    # (moderate pitch) so the hand does not occlude the grasped object from a steep top-down angle.
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.8, 0.5, 0.95),
        lookat=(0.0, -0.2, 0.55),
        resolution=(1920, 1080),  # high-res play recording (default ViewerCfg is 1280x720)
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
