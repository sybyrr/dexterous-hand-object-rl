# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RL-Games."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os.path as osp
rl_games_path = osp.dirname(__file__)
script_path = osp.dirname(rl_games_path)
project_root = osp.dirname(script_path)
data_path = osp.join(project_root, 'data')
if data_path not in sys.path:
    sys.path.append(data_path)
    
from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from RL-Games.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rl_games_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import math
import numpy as np
import os
import random
import time
import torch

from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_mul
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import gr.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Play with RL-Games agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    # set the environment seed (after multi-gpu config for updated rank from agent seed)
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg["params"]["seed"]

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # find checkpoint
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rl_games", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint is None:
        # specify directory for logging runs
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        # specify name of checkpoint
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            # this loads the best checkpoint
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # wrap around environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    base_env = env.unwrapped  # GrEnv handle for eval tracking metrics

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_root_path, log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rl-games
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    # register the environment to rl-games registry
    # note: in agents configuration: environment name must be "rlgpu"
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # load previously trained model
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")

    # set number of actors into agent config
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    agent_cfg["params"]["network"]["max_episode_length"] = int(env.unwrapped.episode_length)
    # create runner from rl-games
    runner = Runner()
    runner.load(agent_cfg)
    # obtain the agent from the runner
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    timestep = 0
    # eval: per-step object/hand tracking errors over the frame-0 rollout
    obj_pos_err, obj_rot_err, kpt_err = [], [], []
    # EXP-024 wrist-orientation probe (log-only): d_rot(hand_rot, hand_rot_ref) = the r_wristrot error. Quantifies the
    # seq2 wrist over-flip (populated only when the wrist reference is loaded, i.e. LAMBDA_WRISTROT>0).
    wrist_err = []
    # EXP-019 STEP-0 probe (log-only): per-finger pad_align = self.normal . (obj - fingertip), >0 = pad faces object,
    # <0 = back/curl toward object. Falsifies the wrong-surface hypothesis before any reward change.
    pad_align_log, contact_log, pad_contact_log = [], [], []
    # 2026-06-11: per-finger contact SIDE classification (user request) — cos(contact-force dir, pad-inward axis)
    # splits every contact frame into pad (>0.3) / edge (|cos|<=0.3) / back (<-0.3); pad_frac alone proved
    # unreliable per-finger vs video (counts any positive inward component, never reports back-side).
    side_cos_log, side_contact_log = [], []
    # EXP-020 (P5) over-curl probe (log-only): per-finger relu(q - q_ref)/range = the P5 penalty integrand (no margin/
    # square). The falsifiable un-curl signal -> should DROP on-table (where P5 acts) and stay UNCHANGED airborne.
    overcurl_log, notair_log = [], []
    _fg = {fn: [i for i, n in enumerate(base_env.hand.joint_names) if p in n] for fn, p in
           [('thumb', 'TH'), ('index', 'FF'), ('middle', 'MF'), ('ring', 'RF'), ('pinky', 'LF')]}
    # EXP-022 (P4) sign-verify probe (log-only): mesh-face surface-normal pad alignment. pad_dot = dot(self.normal,
    # surface_normal_world); its SIGN + discrimination vs pad_frac decides P4's reward sign BEFORE wiring any reward.
    _labels_path = base_env.cfg.seq_ref_path[:-3] + "_labels.npz"
    _surf_n = None
    if osp.exists(_labels_path):
        _npz = np.load(_labels_path)
        if "surface_normal" in _npz:
            _surf_n = torch.tensor(_npz["surface_normal"], dtype=torch.float32, device=base_env.device)  # (T,5,3) body
    pad_dot_log = []
    # required: enables the flag for batched observations
    _ = agent.get_batch_size(obs, 1)
    # initialize RNN states if used
    if agent.is_rnn:
        agent.init_rnn()
    # simulate environment
    # note: We simplified the logic in rl-games player.py (:func:`BasePlayer.run()`) function in an
    #   attempt to have complete control over environment stepping. However, this removes other
    #   operations such as masking that is used for multi-agent learning by RL-Games.
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # convert obs to agent format
            obs = agent.obs_to_torch(obs)
            # agent stepping
            actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)
            # env stepping
            obs, _, dones, _ = env.step(actions)

            # perform operations for terminated episodes
            if len(dones) > 0:
                # reset rnn state for terminated episodes
                if agent.is_rnn and agent.states is not None:
                    for s in agent.states:
                        s[:, dones, :] = 0.0
            # eval: accumulate frame-0 rollout tracking errors (VOC is off in play)
            obj_pos_err.append(torch.norm(base_env.obj_pos - base_env.obj_pos_ref, dim=-1).mean().item())
            _rot_e = axis_angle_from_quat(quat_mul(base_env.obj_rot, quat_conjugate(base_env.obj_rot_ref)))
            obj_rot_err.append(torch.norm(_rot_e, dim=-1).mean().item())
            kpt_err.append(torch.norm(base_env.hand_kpts_pos - base_env.mano_kpts_pos_ref, dim=-1).mean().item())
            if base_env._wrist_ref_loaded:
                _we = axis_angle_from_quat(quat_mul(base_env.hand_rot, quat_conjugate(base_env.hand_rot_ref)))
                wrist_err.append(torch.norm(_we, dim=-1).mean().item())
            _to = base_env.obj_pos.unsqueeze(1) - base_env.fingertip_pos          # (N,5,3) fingertip -> object center
            _to = _to / _to.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            pad_align_log.append((base_env.normal * _to).sum(-1).mean(dim=0).cpu().numpy())                 # (5,)
            _rawf = base_env.fingertip_contact_forces.norm(dim=-1)               # (N,5) raw contact force mag (ANY surface)
            contact_log.append((_rawf > 1e-3).float().mean(dim=0).cpu().numpy())                            # (5,) touching anything
            pad_contact_log.append((base_env.fingertip_contact_forces_buf[:, 0] > 1e-3).float().mean(dim=0).cpu().numpy())  # (5,) pad-side only
            _fdir = base_env.fingertip_contact_forces / _rawf.clamp_min(1e-9).unsqueeze(-1)   # (N,5,3) force direction
            side_cos_log.append((_fdir * (-base_env.normal)).sum(-1)[0].cpu().numpy())        # (5,) cos vs pad-inward
            side_contact_log.append((_rawf > 1e-3)[0].cpu().numpy())                          # (5,) in contact
            if base_env._dof_ref_loaded:
                _oc = torch.clamp(base_env.hand_dof_pos - base_env.hand_dof_ref, min=0.0) / base_env._dof_range   # (N,22)
                overcurl_log.append(np.array([_oc[:, idx].mean().item() if idx else float('nan') for idx in _fg.values()]))
                _lift = base_env.obj_pos_seq[0, 2].item() + base_env.cfg.contact_gate_lift
                notair_log.append(float((base_env.obj_pos_ref[:, 2] <= _lift).float().mean().item()))
            if _surf_n is not None:
                _fr = min(int(base_env.episode_length_buf[0].item()), _surf_n.shape[0] - 1)
                _nw = quat_apply(base_env.obj_rot[0:1].expand(base_env.num_fingertips, -1), _surf_n[_fr])  # (5,3) world
                pad_dot_log.append((base_env.normal[0] * _nw).sum(-1).cpu().numpy())                       # (5,)
        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                pe, re, ke = np.array(obj_pos_err), np.array(obj_rot_err), np.array(kpt_err)
                n3 = max(1, len(pe) // 3)
                print(f"[EVAL] frames={len(pe)} (frame-0 rollout, VOC off)")
                print(f"[EVAL] obj_pos cm: mean={pe.mean()*100:.2f} early={pe[:n3].mean()*100:.2f} "
                      f"mid={pe[n3:2*n3].mean()*100:.2f} late={pe[2*n3:].mean()*100:.2f} max={pe.max()*100:.2f}")
                print(f"[EVAL] obj_rot deg: mean={np.degrees(re.mean()):.1f} early={np.degrees(re[:n3].mean()):.1f} "
                      f"mid={np.degrees(re[n3:2*n3].mean()):.1f} late={np.degrees(re[2*n3:].mean()):.1f}")
                print(f"[EVAL] kpt cm: mean={ke.mean()*100:.2f} early={ke[:n3].mean()*100:.2f} "
                      f"mid={ke[n3:2*n3].mean()*100:.2f} late={ke[2*n3:].mean()*100:.2f} max={ke.max()*100:.2f}")
                if wrist_err:
                    we = np.array(wrist_err)
                    print(f"[EVAL] wrist deg: mean={np.degrees(we.mean()):.1f} early={np.degrees(we[:n3].mean()):.1f} "
                          f"mid={np.degrees(we[n3:2*n3].mean()):.1f} late={np.degrees(we[2*n3:].mean()):.1f} max={np.degrees(we.max()):.1f}")
                PA, CT, PC = np.array(pad_align_log), np.array(contact_log), np.array(pad_contact_log)   # (T,5)
                _fn = ['thumb', 'index', 'middle', 'ring', 'pinky']
                print("[EVAL] pad_align (>0 pad faces obj, <0 back/curl): all / over-raw-contact | raw_frac(any surface) / pad_frac(pad-side)")
                for f in range(5):
                    _cm = CT[:, f] > 0.5
                    _cv = PA[_cm, f].mean() if _cm.any() else float('nan')
                    print(f"[EVAL]   {_fn[f]:7s}: padalign all={PA[:, f].mean():+.3f} contact={_cv:+.3f} | raw_frac={CT[:, f].mean():.2f} pad_frac={PC[:, f].mean():.2f}")
                SC, SM = np.array(side_cos_log), np.array(side_contact_log)                   # (T,5)
                print("[EVAL] contact SIDE per finger (force-dir vs pad-inward cos: pad>0.3 / edge|cos|<=0.3 / back<-0.3)"
                      " — fractions of CONTACT frames, early|mid|late")
                for f in range(5):
                    _parts = []
                    for _sl in (slice(0, n3), slice(n3, 2 * n3), slice(2 * n3, None)):
                        _m = SM[_sl, f]
                        if _m.any():
                            _c = SC[_sl, f][_m]
                            _parts.append(f"p{(_c > 0.3).mean():.2f}/e{(np.abs(_c) <= 0.3).mean():.2f}/b{(_c < -0.3).mean():.2f}")
                        else:
                            _parts.append("no-contact")
                    _am = SM[:, f]
                    _mc = SC[:, f][_am].mean() if _am.any() else float('nan')
                    print(f"[EVAL]   {_fn[f]:7s}: {' | '.join(_parts)} | mean_cos={_mc:+.2f} contact_frac={_am.mean():.2f}")
                if overcurl_log:
                    OC = np.array(overcurl_log)            # (T,5)
                    NA = np.array(notair_log) > 0.5        # on-table steps (P5-active)
                    print("[EVAL] overcurl relu(q-q_ref)/range per finger: on-table(P5-active) / airborne(P5-off)")
                    for f in range(5):
                        _on = OC[NA, f].mean() if NA.any() else float('nan')
                        _air = OC[~NA, f].mean() if (~NA).any() else float('nan')
                        print(f"[EVAL]   {_fn[f]:7s}: on-table={_on:.4f} airborne={_air:.4f}")
                if pad_dot_log:
                    PD = np.array(pad_dot_log)        # (T,5)
                    print("[EVAL] P4 sign-verify pad_dot=dot(self.normal, mesh_surf_normal_world): all / over-contact (vs pad_frac above)")
                    for f in range(5):
                        _cm = CT[:, f] > 0.5
                        _cv = PD[_cm, f].mean() if _cm.any() else float('nan')
                        print(f"[EVAL]   {_fn[f]:7s}: pad_dot all={PD[:, f].mean():+.3f} contact={_cv:+.3f}")
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
