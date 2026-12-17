# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_from_angle_axis, quat_mul, quat_apply, saturate, matrix_from_quat, quat_from_matrix, euler_xyz_from_quat, quat_from_euler_xyz
from .gr_env_cfg import GrEnvCfg
from pxr import Usd, UsdPhysics
import omni.usd


class GrEnv(DirectRLEnv):
    cfg: GrEnvCfg

    def __init__(self, cfg: GrEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.inputs = torch.load(cfg.seq_ref_path, map_location="cpu")

        self.num_hand_dof = self.hand.num_joints

        self.num_kpts = len(self.cfg.MANO_kpts)
        self.termination = not self.cfg.play
        self.play = self.cfg.play
        self.time_out = torch.zeros((self.num_envs, ), device=self.device).bool()
        self.episode_length = self.cfg.episode_length

        # list of joints, hand_bodies, fingertip_bodies, root, rigid bodies
        self.actuated_dof_indices = list()
        self.root_body = list()
        self.hand_bodies = list()
        self.hand_body_names = list()
        self.fingertip_bodies = list()

        for joint_name in self.cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        for i in range(len(self.hand.data.body_names)):
            if self.hand.data.body_names[i] != 'robot0_hand_mount':
                self.hand_body_names.append(self.hand.data.body_names[i])
                self.hand_bodies.append(i)
                if self.hand.data.body_names[i] == 'robot0_palm':
                    self.root_body.append(i)
        for body_name in self.cfg.fingertip_body_names:
            self.fingertip_bodies.append(self.hand_body_names.index(body_name))
        
        # num of joints, hand_bodies, fingertip_bodies, rigid bodies
        self.num_actuated_dof = len(self.actuated_dof_indices)
        self.num_hand_bodies = len(self.hand_bodies)
        self.num_fingertips = len(self.fingertip_bodies)
        
        # ref parameters
        self.hand_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_dof_ref = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.obj_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_ref[:,0] = 1.0
        self.obj_rot_ref[:,0] = 1.0

        # object parameters
        self.obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_rot_reset[:,0] = 1.0

        # hand parameters
        self.hand_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_reset[:,0] = 1.0
        self.hand_dof_pos_reset = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_pos = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_vel = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)

        self.hand_bodies_pos = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_rot = torch.zeros((self.num_envs,self.num_hand_bodies,4), device=self.device)
        self.hand_bodies_linvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_angvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)

        self.hand_kpts_pos = torch.zeros((self.num_envs, self.num_kpts, 3), device=self.device)

        # fingertip parameters
        self.fingertip_pos = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal[:, 1:, 1] = -1
        self.fingertip_normal[:, 0, 0] = -1
        self.fingertip_rot = torch.zeros((self.num_envs,self.num_fingertips,4), device=self.device)
        self.fingertip_linvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_angvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)

        # body to keypoints
        self.fingertip_offset = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_offset[:, 0, :] = torch.tensor([-0.0085, 0.0, 0.02], device=self.device)
        self.fingertip_offset[:, 1, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 2, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 3, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 4, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)

        # fingertip force
        self.fingertip_contact_forces = torch.zeros((self.num_envs, self.num_fingertips,3), device=self.device)
        self.fingertip_contact_forces_buf = torch.zeros((self.num_envs, 3, self.num_fingertips), device=self.device)

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # delta
        self.delta_obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.delta_fingertip_pos = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        
        # delta_value
        self.delta_obj_pos_value = torch.zeros((self.num_envs, ), device=self.device)

        # frame idx
        self.start_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
        self.sampled_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

        # MANO fingertip keypoint indices (for per-group reward logging)
        self.fingertip_kpt_idx = torch.tensor(self.cfg.MANO_fingertips, dtype=torch.long, device=self.device)
        # RSI: base hand reset pose, captured once so per-frame offsets don't accumulate
        self.hand_pos_reset0 = None

        # buffers for dof actions
        self.prev_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        self.cur_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        # buffers for external force and torque
        self.prev_forces = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.prev_torques = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        # track goal resets
        self.hand_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.obj_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.early_terminate = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # EXP-006d D: per-step non-finite dynamic-state flag (set in _collect_state, OR'd into early_terminate).
        self._state_nonfinite = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # markers
        self.goal_markers = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self.debug_markers = VisualizationMarkers(self.cfg.debug_marker_cfg)
        
        # separate reward logging
        self.logs_dict = dict()

        # track successes
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)

        # VOC (EXP-005): current (decaying) gains, raw [0,1] reward EMAs (gate signals + logging), global
        # env-step counter, reward-gated curriculum state, and force/torque diagnostics (for TensorBoard).
        self.voc_kp = self.cfg.voc_kp_pos
        self.voc_kp_rot = self.cfg.voc_kp_rot
        self.voc_s_imi = 0.0       # gate signal: hand imitation
        self.voc_s_grasp = 0.0     # gate signal: object-local grasp
        self.voc_s_obj_pos = 0.0   # gate signal: object position (not the pos*rot product)
        self.voc_s_obj = 0.0       # EXP-006: additive r_obj EMA — logged only (NOT gated)
        self.voc_s_obj_product = 0.0  # EXP-006: legacy pos*rot PRODUCT EMA — logged only, for EXP-005<->006 comparison
        self.voc_s_contact = 0.0   # logged only (NOT gated)
        self.voc_step = 0
        self.voc_progress = 0.0
        self._voc_fuse_kp0 = None       # gains captured when the forced fuse ramp begins
        self._voc_fuse_kp_rot0 = None
        self._voc_force_norm = 0.0
        self._voc_torque_norm = 0.0
        self._voc_raw_torque_norm = 0.0
        self._voc_assist_gate_mean = 1.0  # EXP-029 (I1): mean contact-gate on the VOC wrench (1.0 = ungated)
        # EXP-006a C2: gate-margin history for the plateau guard (decay only when the gate signal has plateaued,
        # not while the VOC is still inflating it). maxlen from cfg.
        self._voc_sig_deque = deque(maxlen=self.cfg.voc_grad_deque_len)
        # EXP-006b-1: fraction of the most-recent reset batch forced to frame 0 (logged as rsi/frame0_frac).
        self._rsi_frame0_frac = 0.0
        # EXP-021 (P3): fraction of the most-recent reset batch redirected to an acquisition frame (rsi/acq_frac).
        self._rsi_acq_frac = 0.0
        # EXP-006c: offline-retargeted finger-DoF reference, loaded lazily on first reset (when use_dof_ref).
        self._dof_ref_loaded = False
        # EXP-006c B2: current-frame retargeted DoF reference + per-joint range for the normalized r_bc error.
        self.hand_dof_ref = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self._dof_range = torch.ones(self.num_hand_dof, device=self.device)
        # EXP-006d B': per-joint BC weight (set in _load_dof_ref) — zeros the tendon-coupled J0 the policy can't actuate.
        self._bc_joint_weight = torch.ones(self.num_hand_dof, device=self.device)
        # EXP-018: label-gated contact-site reference (per-frame per-finger contact_score + invalid mask), loaded
        # lazily on first reset when use_site_ref. *_ref stay zeros until loaded -> r_site=0 (no-op) for plain EXP-016.
        self._site_ref_loaded = False
        self.contact_score_ref = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        self.invalid_ref = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        # EXP-021 (P3): on-table acquisition frame indices for phase-balanced RSI, loaded lazily on first reset when
        # rsi_phase_balanced. Unloaded -> _reset_idx keeps the EXP-016 distribution (no-op).
        self._phase_gates_loaded = False
        self._acq_frames = torch.zeros(1, dtype=torch.long, device=self.device)
        # EXP-023: object-keypoint rotation reward — 6 axis keypoints (radius 0.5*object_scale, from the labels npz)
        # rigidly attached to the object, built lazily on first reset when lambda_obj_kpt>0. Unloaded -> r_obj_kpt=0.
        self._obj_kpts_loaded = False
        self._obj_kpts_local = torch.zeros((6, 3), device=self.device)
        # EXP-026: object scale (bbox diagonal) cached by _load_obj_kpts for the g_free free-space gate; 0 = gate off.
        self._object_scale = 0.0
        # EXP-024: per-frame wrist-orientation reference (Kabsch on the rigid MANO keypoints, precomputed in
        # _compute_wrist.py -> <seq>_wrist.npz), loaded lazily on first reset when lambda_wristrot>0. Unloaded ->
        # hand_rot_ref stays the frame-0 identity-aligned value and r_wristrot=0 (no-op).
        self._wrist_ref_loaded = False
        self.hand_rot_seq = torch.zeros((1, 4), device=self.device)
        self.hand_rot_seq[:, 0] = 1.0

        # global action
        self.is_global = True
        
        self._setup_data()


    def _setup_data(self):
        # Provided code. Do not modify.
        obj_bottom_offset = self.inputs['obj_bottom_offset'].to(self.device)
        obj_reset_pos = torch.zeros((1,3), dtype=torch.float, device=self.device)
        obj_reset_pos[0][2] = self.cfg.table_upper_z + obj_bottom_offset - 0.001
        obj_trans = self.inputs['obj_trans'].to(self.device)
        obj_rot = self.inputs['obj_rot'].to(self.device)
        obj_rot = quat_from_matrix(obj_rot)
        to_center_pos = (- obj_trans[0:1] + obj_reset_pos)

        self.obj_rot_reset[:] = obj_rot[0]
        self.obj_rot_seq = obj_rot
        self.obj_pos_seq = obj_trans + to_center_pos
        self.obj_linvel_seq = self.inputs['obj_vel'].to(self.device)
        self.obj_angvel_seq = self.inputs['obj_angvel'].to(self.device)
        self.obj_linvel_value_seq = torch.norm(self.obj_linvel_seq, p=2, dim=-1)
        self.obj_angvel_value_seq = torch.norm(self.obj_angvel_seq, p=2, dim=-1)
        
        mano_kpts_pos_seq = self.inputs["mano_kpts"][:, self.cfg.MANO_kpts].to(self.device)
        self.mano_kpts_pos_seq = mano_kpts_pos_seq + to_center_pos.unsqueeze(1)
        self.fingertip_pos_seq = self.mano_kpts_pos_seq[:, self.cfg.MANO_fingertips]
        

        self.obj_kpts_pos_seq_offset =  self.mano_kpts_pos_seq - self.obj_pos_seq.unsqueeze(1)
        self.obj_fingertip_pos_seq_offset = self.obj_kpts_pos_seq_offset[:, self.cfg.MANO_fingertips]

        # Use fingertip contact patches as MANO fingertip keypoints.
        seq_len = self.obj_pos_seq.shape[0]

        self.hand_dof_seq = torch.zeros((seq_len, self.num_hand_dof), device=self.device)
        self.hand_dof_pos_reset[:] = self.hand_dof_seq[0]
        self.hand_rot_reset[:] = self.inputs['R_init'].to(self.device)
        self.hand_pos_reset[:] = (self.inputs['t_init']).to(self.device) + to_center_pos[0]
        # Lift the hand slightly to avoid initial floor contact.
        self.hand_pos_reset[:,2] = self.hand_pos_reset[:,2] + 0.01
    

    def _setup_scene(self):
        # Provided code. Do not modify.

        # add hand, object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        self.table = RigidObject(self.cfg.table_cfg)

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # add articulation to scene
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        self.scene.rigid_objects["table"] = self.table
        
        self.contact_sensors = [
            self.scene.sensors[f"contact_sensor_{body}"]
            for body in self.cfg.fingertip_body_names
        ]

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # collision group
        stage = omni.usd.get_context().get_stage()
        collisionGroupPaths = [
            "/World/collisionGroup0",
            "/World/collisionGroup1",
            "/World/collisionGroup2",
        ]
        collisionGroupIncludesRel = [None] * 3
        collisionGroupFilteredRels = [None] * 3

        for i in range(3):
            collisionGroup = UsdPhysics.CollisionGroup.Define(stage, collisionGroupPaths[i])
            collisionGroupPrim = collisionGroup.GetPrim()
            collectionAPI = Usd.CollectionAPI.Apply(
                collisionGroupPrim,
                UsdPhysics.Tokens.colliders
            )
            collisionGroupIncludesRel[i] = collectionAPI.CreateIncludesRel()
            collisionGroupFilteredRels[i] = collisionGroup.CreateFilteredGroupsRel()
        
        for i in range(self.num_envs):
            collisionGroupIncludesRel[0].AddTarget(f"/World/envs/env_{i}/Robot")
            collisionGroupIncludesRel[1].AddTarget(f"/World/envs/env_{i}/Object")
            collisionGroupIncludesRel[2].AddTarget(f"/World/envs/env_{i}/table")

        collisionGroupFilteredRels[1].AddTarget(collisionGroupPaths[1])
        collisionGroupFilteredRels[2].AddTarget(collisionGroupPaths[2])


    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Provided code. Do not modify.
        self.actions = actions.clone()


    def _apply_action(self) -> None:
        # Provided code. Do not modify.
        pos_offset = self.actions[:, 0:3]
        rot_offset = self.actions[:, 3:9]
        finger_actions = self.actions[:, 9:]
        
        R_offset= rotation_6d_to_matrix(rot_offset)

        # Convert actions into forces and torques
        forces = pos_offset * self.cfg.action_dt * self.cfg.K_pos
        torques = matrix_to_axis_angle(R_offset) * self.cfg.action_dt * self.cfg.K_rot
        forces = (1.0 - self.cfg.global_moving_average) * self.prev_forces + self.cfg.global_moving_average * forces
        torques = (1.0 - self.cfg.global_moving_average) * self.prev_torques + self.cfg.global_moving_average * torques
        with torch.no_grad():
            self.prev_forces = forces.detach().clone()
            self.prev_torques = torques.detach().clone()
        full_forces = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)
        full_torques = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)

        # Apply forces and torques only on the root(palm)
        full_forces[:, self.root_body[0], :] = forces
        full_torques[:, self.root_body[0], :] = torques
        self.hand.set_external_force_and_torque(
            full_forces,
            full_torques,
            is_global=True,
        )

        
        # Scale DoF and Smooth finger actions
        self.cur_dof_actions[:, self.actuated_dof_indices] = scale(
            finger_actions,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        
        self.cur_dof_actions[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.cur_dof_actions[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.prev_dof_actions[:, self.actuated_dof_indices]
        )
        
        self.cur_dof_actions[:, self.actuated_dof_indices] = saturate(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        
        self.prev_dof_actions[:, self.actuated_dof_indices] = self.cur_dof_actions[:, self.actuated_dof_indices]
        # Position control for fingers
        self.hand.set_joint_position_target(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            joint_ids=self.actuated_dof_indices
        )


    def _get_observations(self) -> dict:
        # Provided code. Do not modify.
        obs = self.compute_full_observations()
        observations = {"policy": obs}
        return observations


    def _get_rewards(self) -> torch.Tensor:
        # Eager geometry (quat utils are not TorchScript-friendly): object rotation error, the object-local
        # grasp distance, and the gated soft-contact term — all passed into the scripted compute_rewards.
        rot_err = axis_angle_from_quat(quat_mul(self.obj_rot, quat_conjugate(self.obj_rot_ref)))
        d_rot = torch.norm(rot_err, p=2, dim=-1)
        # Object-local grasp (EXP-005): fingertip-vs-object offset in the object's OWN body frame, matched
        # to the reference body-frame offset -> rewards grasping the correct point on the ACTUAL object
        # (works even when the object is mis-rotated; equals world-frame r_rel when the pose is correct).
        obj_q_inv = quat_conjugate(self.obj_rot).unsqueeze(1).expand(-1, self.num_fingertips, -1)
        obj_q_ref_inv = quat_conjugate(self.obj_rot_ref).unsqueeze(1).expand(-1, self.num_fingertips, -1)
        ft_local = quat_apply(obj_q_inv, self.fingertip_pos - self.obj_pos.unsqueeze(1))
        ft_ref_local = quat_apply(obj_q_ref_inv, self.fingertip_pos_ref - self.obj_pos_ref.unsqueeze(1))
        d_grasp = torch.norm(ft_local - ft_ref_local, p=2, dim=-1)  # (N, num_fingertips)
        # Soft contact PRESENCE (force as presence, not magnitude), exogenously gated by object motion/lift.
        cf = self.fingertip_contact_forces_buf[:, 0]
        soft = 1.0 - torch.exp(
            -torch.clamp(cf - self.cfg.contact_force_dead, 0.0, self.cfg.contact_force_cap) / self.cfg.contact_force_scale
        )
        presence = torch.topk(soft, 2, dim=-1).values.mean(dim=-1)  # top-2 fingers (pinch/grasp mode)
        lift_ref = self.obj_pos_seq[0, 2] + self.cfg.contact_gate_lift
        contact_gate = (
            (torch.norm(self.obj_linvel_ref, dim=-1) > self.cfg.contact_gate_linvel)
            | (torch.norm(self.obj_angvel_ref, dim=-1) > self.cfg.contact_gate_angvel)
            | (self.obj_pos_ref[:, 2] > lift_ref)
        ).float()
        contact_term = contact_gate * presence

        # EXP-006c B2 / 006d B': r_bc active only when the DoF reference is loaded; gated per-env by contact_gate
        # (object should-be-moving/lifted) so r_bc anchors the grasp during manipulation/lift (keeps seq3) and
        # relaxes during free-space reach / return-to-table (fixes seq1-late regression). Universal (per-seq from ref).
        w_bc = (self.cfg.lambda_bc if self._dof_ref_loaded else 0.0) * contact_gate

        # EXP-015: release-aware gate — mean reference fingertip<->object separation INCREASING (this frame vs next)
        # => the reference hand is retreating from the object (place/release). >0 only then; ~0 during approach/hold
        # and on no-release sequences (seq3 airborne). Drives a fingertip-imitation boost that pays the hand to OPEN.
        d_ref_now = torch.norm(self.fingertip_pos_ref - self.obj_pos_ref.unsqueeze(1), dim=-1).mean(dim=-1)
        d_ref_next = torch.norm(self.fingertip_pos_next - self.obj_pos_next.unsqueeze(1), dim=-1).mean(dim=-1)
        release_gate = torch.clamp((d_ref_next - d_ref_now) / self.cfg.release_eps, 0.0, 1.0)

        # EXP-016: acquisition-gated force-closure reward (reward-only). acq_gate fires only while the reference
        # fingertip<->object distance is DECREASING (closing/pickup; sign-flip of release_gate) AND the object is
        # on-table (not_air), so r_fc is ~0 during seq3's airborne plate-hold (the EXP-011 r_fc seq3 breaker). r_fc
        # rewards opposing-axis (thumb vs each finger) contact = force-closure; geometry copied verbatim from EXP-011.
        acq_rate = torch.clamp((d_ref_now - d_ref_next) / self.cfg.release_eps, 0.0, 1.0)
        not_air = (self.obj_pos_ref[:, 2] <= lift_ref).float()
        acq_gate = acq_rate * not_air
        # EXP-026 (g_free): free-space STATE gate — reference fingertips far from the reference object, normalized by
        # object scale (approach before closing / parked retreat after release). Distinct from release_gate, a RATE
        # gate that reads ~0 across the static post-release tail (the A2 defect). Consumed by the OBJ_KPT_FREE_FADE /
        # LAMBDA_IMI_FREE anti-guard pair below; object_scale=0 (labels absent / toggles off) = exact no-op.
        if self._object_scale > 0.0:
            g_free = torch.clamp((d_ref_now / self._object_scale - self.cfg.g_free_lo) / self.cfg.g_free_width, 0.0, 1.0)
        else:
            g_free = torch.zeros_like(d_ref_now)
        # EXP-025: re-gate r_bc to ALSO cover the on-table acquisition (closing) window (scaled). contact_gate (object
        # moving/lifted) is ~0 while the grasp forms, so without this the only finger-config signal during closing is
        # r_fc top-1 (a 2-finger pinch objective) -> the policy learns a pinch instead of the retargeted WRAP. acq_gate
        # is ~0 airborne (same seq3-safe property as r_fc/p_flex). SCALE dials the closing-window pull (1.0=full union,
        # 0.5=half if full over-supervises into a wrap-shaped mime). lambda_bc + hold BC unchanged; SCALE=0 = no-op.
        if self.cfg.bc_gate_acq_scale > 0.0 and self._dof_ref_loaded:
            w_bc = self.cfg.lambda_bc * torch.maximum(contact_gate, self.cfg.bc_gate_acq_scale * acq_gate)
        # BC_GATE_FREE (06-12): also union SCALE*g_free into the r_bc gate -- finger SHAPE is otherwise unsupervised in
        # free space (r_bc contact-gated OFF, r_imi position-only), exactly where the chronic non-grasp curl lives
        # (approach before closing / parked retreat after release). g_free==0 on airborne frames of all 3 seqs (offline
        # probe) and through held windows = seq3-safe + hold-safe by construction. SCALE=0 = exact no-op.
        if self.cfg.bc_gate_free_scale > 0.0 and self._dof_ref_loaded:
            w_bc = torch.maximum(w_bc, self.cfg.lambda_bc * self.cfg.bc_gate_free_scale * g_free)
        fc_gate = acq_gate if self.cfg.r_fc_gate == "acq" else contact_gate
        ref_pair = ft_ref_local[:, 0:1] - ft_ref_local[:, 1:]                # (N, 4, 3) thumb -> each finger (ref)
        ref_sep = torch.norm(ref_pair, dim=-1).clamp_min(1e-6)              # (N, 4)
        ref_axis = ref_pair / ref_sep.unsqueeze(-1)
        act_sep = ((ft_local[:, 0:1] - ft_local[:, 1:]) * ref_axis).sum(dim=-1).abs()  # (N, 4) actual span on ref axis
        fc_opp = torch.clamp(act_sep / (0.75 * ref_sep), 0.0, 1.0)
        fc_pair_contact = torch.sqrt(torch.clamp(soft[:, 0:1] * soft[:, 1:], 0.0, 1.0))  # (N, 4) both fingers touching
        fc_pairs = fc_opp * fc_pair_contact
        # EXP-017 A2: average the top-r_fc_topk opposition pairs. topk(1).mean == amax (= EXP-016); topk(2) recruits a
        # 3rd finger past the seq2 thumb+index shortcut (the best pair alone lets two fingers satisfy r_fc).
        fc_best = torch.topk(fc_pairs, self.cfg.r_fc_topk, dim=-1).values.mean(dim=-1)
        r_fc = torch.nan_to_num(fc_gate * fc_best)                         # (N,)

        # EXP-018: label-gated contact-site reward. Pay actual contact (soft) at the reference fingertip SITE (small
        # d_grasp), weighted by the soft contact_score label; zeroed on invalid (table-pen) fingers and during release
        # (1-release_gate, live) so it never reinforces the release curl. soft[f]=0 with no force -> no airborne forcing.
        site_w = self.contact_score_ref * (1.0 - self.invalid_ref) * (1.0 - release_gate).unsqueeze(-1)  # (N, 5)
        r_site = torch.nan_to_num((site_w * soft * torch.exp(-self.cfg.beta_site * d_grasp)).mean(dim=-1))  # (N,)

        # EXP-020 (P5): one-sided over-curl flexion penalty. relu(q - q_ref - margin) is >0 ONLY where the policy flexes
        # a joint BEYOND the retargeted reference (+margin), so it pays the hand to UN-CURL without re-introducing r_bc's
        # symmetric under-curl ("fingers won't extend") pressure. Gated by not_air (==0 airborne on all 3 seqs) so it adds
        # ZERO demand during seq3's airborne plate-hold (same airborne-zero property as acq_gate), and it is a PENALTY
        # (no VOC-crutch basin). No-op when the DoF reference is absent or lambda_flex_pen=0. (normalized to [0,1]/joint)
        if self._dof_ref_loaded and self.cfg.lambda_flex_pen > 0.0:
            over = torch.clamp(self.hand_dof_pos - self.hand_dof_ref - self.cfg.flex_margin, min=0.0)
            # FLEX_GATE_FREE (06-12): optionally gate by g_free (free-space state) instead of not_air -- penalize
            # over-curl only where the reference hand is parked away from the object (non-grasp curl), never during
            # grasp formation (the P5 kill window) nor airborne (g_free==0 there). 0 (default) = exact not_air gate.
            flex_gate = g_free if self.cfg.flex_gate_free > 0.0 else not_air
            p_flex = flex_gate * (
                (over * over / (self._dof_range * self._dof_range) * self._bc_joint_weight).sum(dim=-1)
                / self._bc_joint_weight.sum()
            )
        else:
            p_flex = torch.zeros_like(not_air)

        # EXP-023: object-keypoint rotation reward. K=6 axis keypoints (radius 0.5*object_scale) rigidly attached to the
        # object; reward the world-space match of the keypoints between the actual and reference object pose. The
        # keypoints move under BOTH translation and rotation, so the reward COUPLES position+rotation: unlike a standalone
        # low-beta rot reward it cannot be gamed by dropping position to harvest free rotation reward (the EXP-007h
        # multi-scale-rot failure, seq3 20.86), and it keeps a live gradient at 90-170 deg where r_rot=exp(-5 d_rot) is
        # ~0 (gradient ~1e-5 past 60 deg). Kept UNGATED: the seq1 side-effect (the always-on term reinforces a grip that
        # tips s7 into the documented "no-release" basin -> late-kpt 3.68->12.11) is NOT fixable by a gate, because both
        # contact_gate (stays ON through object-lowering, EXP-009b line) and (1-release_gate) (fires only AFTER the hand
        # retreats, 10.39) leave the grip reinforced through placement. Instead it is counteracted by the EXP-015
        # release-open boost (LAMBDA_RELEASE), the purpose-built incentive that pays the hand to OPEN during release.
        # lambda_obj_kpt=0 / unloaded keypoints = exact EXP-016 no-op.
        if self._obj_kpts_loaded and self.cfg.lambda_obj_kpt > 0.0:
            kpts = self._obj_kpts_local.unsqueeze(0).expand(self.num_envs, -1, -1)          # (N, 6, 3) object frame
            q_cur = self.obj_rot.unsqueeze(1).expand(-1, kpts.shape[1], -1)                 # (N, 6, 4)
            q_ref = self.obj_rot_ref.unsqueeze(1).expand(-1, kpts.shape[1], -1)
            p_cur = self.obj_pos.unsqueeze(1) + quat_apply(q_cur, kpts)                     # (N, 6, 3) world
            p_ref = self.obj_pos_ref.unsqueeze(1) + quat_apply(q_ref, kpts)
            d_kpt = torch.norm(p_cur - p_ref, p=2, dim=-1).mean(dim=-1)                     # (N,)
            r_obj_kpt = torch.exp(-self.cfg.beta_obj_kpt * d_kpt)
        else:
            r_obj_kpt = torch.zeros(self.num_envs, device=self.device)
        # EXP-026: fade the always-on object-keypoint stake out in free-space (the seq1 "object-guarding" tail pays
        # ~0.90/step for parking the hand at the placed object; fading it restores the EXP-016 retreat economics while
        # keeping lambda_obj_kpt=1.0 live through manipulation/flip). Identity when obj_kpt_free_fade=0.
        r_obj_kpt_prefade = r_obj_kpt
        r_obj_kpt = r_obj_kpt * (1.0 - self.cfg.obj_kpt_free_fade * g_free)

        # EXP-024: wrist-orientation imitation reward. The hand ROOT orientation is the only hand DoF no term ever
        # supervised -- r_imi/r_grasp/r_bc act on keypoint POSITIONS / finger joints, and a rigid hand reaches the same
        # fingertip+knuckle positions at a rolled-over wrist (the seq2 frame-0 over-flip). hand_rot_ref is the per-frame
        # Kabsch wrist quat (==R_init at frame 0); d_rot machinery is the object-rot one (L378) reused on the hand. beta~3
        # keeps the gradient live across 90-180 deg. Always-on outcome match (like r_obj_kpt), NOT a contact/force/kill
        # demand -> not the airborne-VOC-crutch family; the seq3 reference itself flips, so it REWARDS the flip. No-op when
        # unloaded / lambda_wristrot=0.
        held_gate = torch.ones(self.num_envs, device=self.device)
        if self._wrist_ref_loaded and self.cfg.lambda_wristrot > 0.0:
            rot_err_hand = axis_angle_from_quat(quat_mul(self.hand_rot, quat_conjugate(self.hand_rot_ref)))
            d_rot_hand = torch.norm(rot_err_hand, p=2, dim=-1)
            r_wristrot = torch.exp(-self.cfg.beta_wristrot * d_rot_hand)
            # EXP-026 (2B): outcome gate — the wrist bonus pays only while the object tracks its reference, so a mime
            # 15cm away collects ~0 (EXP-024's always-on bonus paid the mime in full). 0 = ungated = EXP-024.
            if self.cfg.wristrot_gate_held > 0.0:
                held_gate = torch.exp(-self.cfg.wristrot_gate_held * torch.norm(self.obj_pos - self.obj_pos_ref, dim=-1))
                r_wristrot = held_gate * r_wristrot
        else:
            r_wristrot = torch.zeros(self.num_envs, device=self.device)

        (
            total_reward,
            logs_dict,
            r_imi,
            r_grasp,
            r_pos,
        ) = compute_rewards(
            self.obj_pos,
            self.obj_pos_ref,
            d_rot,
            self.hand_kpts_pos,
            self.mano_kpts_pos_ref,
            d_grasp,
            contact_term,
            self.actions,
            self.hand_dof_vel,
            self.fingertip_kpt_idx,
            self.cfg.beta_pos,
            self.cfg.beta_rot,
            self.cfg.beta_imi,
            self.cfg.beta_imi_high,
            self.cfg.beta_grasp,
            self.cfg.w_obj_pos,
            self.cfg.lambda_obj,
            self.cfg.lambda_imi,
            self.cfg.lambda_grasp,
            self.cfg.lambda_contact,
            self.cfg.action_penalty_scale,
            self.cfg.dof_penalty_scale,
            self.hand_dof_pos,
            self.hand_dof_ref,
            self._dof_range,
            self.cfg.beta_bc,
            w_bc,
            self._bc_joint_weight,
            release_gate,
            self.cfg.beta_release,
            self.cfg.lambda_release,
        )

        # C1 (contact-gated imi income): gate signal for the EXP-026 imi discount. False (default) = r_pos (which VOC
        # falsifies by pushing the object on-ref). True = presence (top-2 fingertip soft, in [0,1]): a non-gripping mime
        # forfeits (1-floor) of its imi pot EVERYWHERE it should be holding (incl. the reference-airborne lift phase where
        # the seq2 mime fails), and VOC cannot fake fingertip force. NOT airborne-exempt -> this is a seq2 probe; universal
        # adoption would need seq3's airborne plate-hold handled (it has low presence -> would be discounted).
        imi_gate_sig = presence if self.cfg.imi_gate_contact else r_pos

        # EXP-016/018/020: eager adds (geometry uses quat-derived ft_local, not TorchScript-friendly). lambda_fc=0 /
        # lambda_site=0 / lambda_flex_pen=0 = exact no-op. clamp_min keeps reward >= 0 (matches compute_rewards L1041)
        # when the P5 penalty is subtracted; a no-op when lambda_flex_pen=0 (base + r_fc + r_site are already >= 0).
        total_reward = torch.clamp_min(
            total_reward + self.cfg.lambda_fc * r_fc + self.cfg.lambda_site * r_site
            + self.cfg.lambda_obj_kpt * r_obj_kpt
            + self.cfg.lambda_wristrot * r_wristrot
            # EXP-026 (g_free boost): extra imitation pull in free-space (anti-guard pair partner; 0 = no-op).
            + self.cfg.lambda_imi_free * g_free * r_imi
            # EXP-026 (2E): subtract the object-gated share of the imi pot so effective w_imi =
            # lambda_imi*(floor + (1-floor)*r_pos) — a mime forfeits (1-floor) of its imitation revenue. The VOC EMAs
            # below consume the RAW r_imi/r_pos, so curriculum gate signals are unchanged. floor=1.0 = exact no-op.
            - self.cfg.lambda_imi * (1.0 - self.cfg.imi_gate_floor) * (1.0 - imi_gate_sig) * r_imi
            - self.cfg.lambda_flex_pen * p_flex,
            0.0,
        )

        for key, value in logs_dict.items():
            if key not in self.logs_dict:
                self.logs_dict[key] = value.detach()
            else:
                self.logs_dict[key] += value.detach()

        # VOC (EXP-005): update raw [0,1] EMAs (gate signals s_imi/s_grasp/s_obj_pos; logged s_obj/s_contact),
        # advance the reward-gated curriculum, and log gains/EMAs/wrench norms.
        alpha = self.cfg.voc_ema_alpha
        self.voc_s_imi = (1.0 - alpha) * self.voc_s_imi + alpha * float(r_imi.mean())
        self.voc_s_grasp = (1.0 - alpha) * self.voc_s_grasp + alpha * float(r_grasp.mean())
        self.voc_s_obj_pos = (1.0 - alpha) * self.voc_s_obj_pos + alpha * float(r_pos.mean())
        # EXP-006a C1: log the new additive object reward EMA and the legacy product EMA (for EXP-005<->006 comparison).
        r_rot_log = torch.exp(-self.cfg.beta_rot * d_rot)
        r_obj_add = (self.cfg.w_obj_pos * r_pos + (1.0 - self.cfg.w_obj_pos) * r_rot_log).mean()
        self.voc_s_obj = (1.0 - alpha) * self.voc_s_obj + alpha * float(r_obj_add)
        self.voc_s_obj_product = (1.0 - alpha) * self.voc_s_obj_product + alpha * float((r_pos * r_rot_log).mean())
        self.voc_s_contact = (1.0 - alpha) * self.voc_s_contact + alpha * float(contact_term.mean())
        self.voc_step += 1
        self._update_voc_gains()
        for _key, _val in (
            ("voc/kp", self.voc_kp),
            ("voc/kp_rot", self.voc_kp_rot),
            ("voc/progress", self.voc_progress),
            ("voc/s_imi", self.voc_s_imi),
            ("voc/s_grasp", self.voc_s_grasp),
            ("voc/s_obj_pos", self.voc_s_obj_pos),
            ("voc/s_obj", self.voc_s_obj),
            ("voc/s_obj_product", self.voc_s_obj_product),
            ("voc/s_contact", self.voc_s_contact),
            ("voc/force_norm", self._voc_force_norm),
            ("voc/torque_norm", self._voc_torque_norm),
            ("voc/raw_torque_norm", self._voc_raw_torque_norm),
            ("voc/assist_gate", self._voc_assist_gate_mean),
            ("rsi/frame0_frac", self._rsi_frame0_frac),
            ("rsi/acq_frac", self._rsi_acq_frac),
            ("et/fire_frac", float(self.early_terminate.float().mean())),
            ("bc/weight_mean", float(w_bc.mean())),
        ):
            self.logs_dict[_key] = torch.full((self.num_envs,), float(_val), device=self.device)

        # Contact diagnostics (log-only).
        self.logs_dict["contact/force_sum"] = cf.sum(dim=-1)
        self.logs_dict["contact/active_frac"] = (cf > 1e-3).float().mean(dim=-1)
        self.logs_dict["contact/max_force"] = cf.max(dim=-1).values
        self.logs_dict["contact/gate_frac"] = contact_gate
        self.logs_dict["release/gate_frac"] = release_gate
        self.logs_dict["reward/fc"] = self.cfg.lambda_fc * r_fc
        self.logs_dict["fc/raw"] = r_fc
        self.logs_dict["fc/gate_frac"] = fc_gate
        self.logs_dict["fc/opp"] = fc_opp.mean(dim=-1)
        self.logs_dict["fc/pair_contact"] = fc_pair_contact.mean(dim=-1)
        self.logs_dict["reward/site"] = self.cfg.lambda_site * r_site
        self.logs_dict["site/raw"] = r_site
        self.logs_dict["site/weight"] = site_w.mean(dim=-1)
        self.logs_dict["reward/flex_pen"] = self.cfg.lambda_flex_pen * p_flex
        self.logs_dict["flex/not_air_frac"] = not_air
        self.logs_dict["reward/obj_kpt"] = self.cfg.lambda_obj_kpt * r_obj_kpt
        self.logs_dict["obj_kpt/raw"] = r_obj_kpt
        self.logs_dict["obj_kpt/raw_prefade"] = r_obj_kpt_prefade
        self.logs_dict["reward/wristrot"] = self.cfg.lambda_wristrot * r_wristrot
        self.logs_dict["wristrot/raw"] = r_wristrot
        self.logs_dict["wristrot/held_gate"] = held_gate
        self.logs_dict["gate/g_free"] = g_free
        self.logs_dict["gate/imi_w_eff"] = self.cfg.imi_gate_floor + (1.0 - self.cfg.imi_gate_floor) * imi_gate_sig

        if "log" not in self.extras:
            self.extras["log"] = dict()

        return total_reward


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        self.time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        early_terminate = self.early_terminate if self.termination else torch.zeros_like(self.early_terminate, device=self.device)
        return early_terminate, self.time_out


    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)
        # EXP-006c: load the retargeted finger-DoF reference once (sim/articulation data is ready by first reset).
        if self.cfg.use_dof_ref and not self._dof_ref_loaded:
            self._load_dof_ref()
        if self.cfg.use_site_ref and not self._site_ref_loaded:
            self._load_site_ref()
        if self.cfg.rsi_phase_balanced and not self._phase_gates_loaded:
            self._load_phase_gates()
        if (
            self.cfg.lambda_obj_kpt > 0.0 or self.cfg.lambda_imi_free > 0.0 or self.cfg.obj_kpt_free_fade > 0.0
        ) and not self._obj_kpts_loaded:
            self._load_obj_kpts()
        if self.cfg.lambda_wristrot > 0.0 and not self._wrist_ref_loaded:
            self._load_wrist_ref()
        # RSI: start each training episode at a random frame so later frames enter the training data
        # (phase RSI; super() set episode_length_buf to 0, override it here so _collect_target indexes frame t).
        # In play, start from frame 0 so the submission rollout covers the full trajectory from the start.
        if not self.play:
            self.sampled_frame_idx[env_ids] = torch.randint(
                0, self.max_episode_length - 1, (len(env_ids),), device=self.device, dtype=torch.int
            )
            # EXP-006b-1: frame-0 anchor mix. play always starts at frame 0; pure random RSI under-trains the
            # frame-0 approach-and-grasp that play evaluates. Force a Bernoulli fraction of resets to frame 0.
            f0 = torch.rand(len(env_ids), device=self.device) < self.cfg.rsi_frame0_prob
            self.sampled_frame_idx[env_ids] = torch.where(
                f0, torch.zeros_like(self.sampled_frame_idx[env_ids]), self.sampled_frame_idx[env_ids]
            )
            # EXP-021 (P3): mild phase-balanced RSI -- of the non-frame0 resets, redirect a slice to on-table acquisition
            # frames so the pickup/closing start-states (which pure-uniform under-samples) are covered. 0.30/(1-frame0_prob)
            # of the non-frame0 resets => ~30% overall acq, leaving ~35% uniform (hold-rich -> seq3 airborne hold stays
            # covered). Reward-free; skipped (RNG untouched) when off => EXP-016 bit-identical.
            if self.cfg.rsi_phase_balanced and self._phase_gates_loaded:
                pick = (~f0) & (
                    torch.rand(len(env_ids), device=self.device) < 0.30 / (1.0 - self.cfg.rsi_frame0_prob)
                )
                acq = self._acq_frames[torch.randint(0, self._acq_frames.shape[0], (len(env_ids),), device=self.device)]
                self.sampled_frame_idx[env_ids] = torch.where(
                    pick, acq.to(self.sampled_frame_idx.dtype), self.sampled_frame_idx[env_ids]
                )
                self._rsi_acq_frac = float(pick.float().mean())
            self._rsi_frame0_frac = float(f0.float().mean())
            self.episode_length_buf[env_ids] = self.sampled_frame_idx[env_ids].long()
        else:
            # play: frame 0 normally; render_gate_frame (>=0) starts the rollout in the retargeted grasp pose.
            rg = self.cfg.render_gate_frame
            self.sampled_frame_idx[env_ids] = 0 if rg < 0 else min(rg, self.max_episode_length - 1)
            self.episode_length_buf[env_ids] = self.sampled_frame_idx[env_ids].long()
        # Reset object
        self._reset_object(env_ids)
        # Reset hand
        self._reset_hand(env_ids)

        for key, value in self.logs_dict.items():
            self.extras["log"][key] = value.mean()
        self.logs_dict = dict()
        
        self.successes[env_ids] = 0
        self._compute_intermediate_values()


    def _set_object_state(self, pos, rot, env_ids, vel=None):
        default_states = self.object.data.default_root_state[env_ids].clone()
        default_states[:, :3] = pos + self.scene.env_origins[env_ids]
        default_states[:, 3:7] = rot

        if vel is not None:
            default_states[:, 7:13] = vel
        
        self.object.write_root_state_to_sim(default_states, env_ids=env_ids)

        self.obj_pos[env_ids] = self.obj_pos_reset[env_ids]
        self.obj_rot[env_ids] = self.obj_rot_reset[env_ids]


    def _reset_object(self, env_ids):
        # Object RSI: start at the same random frame t as the hand (sampled in _reset_idx). Safe now
        # that the VOC supports the object in mid-air; reset velocity too so the VOC needs no initial
        # correction (write_root_state_to_sim refreshes data.root_state_w -> VOC force ~ 0 at reset).
        t = self.sampled_frame_idx[env_ids].long()
        self.obj_pos_reset[env_ids] = self.obj_pos_seq[t]
        self.obj_rot_reset[env_ids] = self.obj_rot_seq[t]
        obj_vel = torch.cat((self.obj_linvel_seq[t], self.obj_angvel_seq[t]), dim=-1)
        self._set_object_state(self.obj_pos_reset[env_ids], self.obj_rot_reset[env_ids], env_ids, vel=obj_vel)


    def _set_hand_state(self, pos, rot, dof_pos, dof_vel, root_vel, dof_target, ext_force, ext_torque, env_ids):
        hand_default_state = self.hand.data.default_root_state.clone()
        hand_default_state[env_ids, 0:3] = pos + self.scene.env_origins[env_ids]
        hand_default_state[env_ids, 3:7] = rot
        hand_default_state[env_ids, 7:13] = root_vel

        self.hand.write_root_pose_to_sim(hand_default_state[env_ids, :7], env_ids=env_ids)
        self.hand.write_root_velocity_to_sim(hand_default_state[env_ids, 7:13], env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self.hand.set_joint_position_target(dof_target[:, self.actuated_dof_indices], self.actuated_dof_indices, env_ids=env_ids)
        self.hand.set_external_force_and_torque(ext_force, ext_torque, env_ids=env_ids, is_global=self.is_global)

        self.prev_dof_actions[env_ids] = dof_target.clone()
        self.cur_dof_actions[env_ids] = dof_target.clone()
        self.prev_forces[env_ids] = ext_force[:, self.root_body[0], :].clone()
        self.prev_torques[env_ids] = ext_torque[:, self.root_body[0], :].clone()
        
        self.hand_pos[env_ids] = self.hand_pos_reset[env_ids]
        self.hand_rot[env_ids] = self.hand_rot_reset[env_ids]


    def _reset_hand(self, env_ids):
        # Capture the base reset pose once (from _setup_data) so RSI offsets never accumulate.
        if self.hand_pos_reset0 is None:
            self.hand_pos_reset0 = self.hand_pos_reset.clone()
        # RSI: shift wrist root to frame t. wrist_offset uses mano_kpts_pos_seq (same to_center frame
        # as hand_pos_reset), so the initial wrist-vs-MANO offset cancels. Fingers/rotation stay at frame0
        # (no DoF reference available; precise hand RSI deferred to retargeting phase).
        t = self.sampled_frame_idx[env_ids].long()
        wrist_offset = self.mano_kpts_pos_seq[t, 0] - self.mano_kpts_pos_seq[0, 0]
        self.hand_pos_reset[env_ids] = self.hand_pos_reset0[env_ids] + wrist_offset
        self.hand_rot_reset[env_ids] = self.hand_rot_reset[env_ids]

        # EXP-006c: DoF-RSI — start fingers in the retargeted pose for frame t (else they stay at zeros).
        if self._dof_ref_loaded:
            self.hand_dof_pos_reset[env_ids] = self.hand_dof_seq[t]

        dof_pos = self.hand_dof_pos_reset[env_ids]
        dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[env_ids])
        root_vel = torch.zeros_like(self.hand.data.default_root_state[env_ids, 7:13])

        hand_global_force = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)
        hand_global_torque = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)

        self._set_hand_state(self.hand_pos_reset[env_ids], self.hand_rot_reset[env_ids], dof_pos, dof_vel, root_vel, dof_pos, hand_global_force, hand_global_torque, env_ids)


    def _load_dof_ref(self):
        # EXP-006c: load the offline-retargeted finger-DoF reference and overwrite hand_dof_seq (allocated as
        # zeros in the frozen _setup_data). Reorder columns to self.hand.joint_names (robust to joint order) and
        # clip to the hand's joint limits. Absent file -> stay zeros, so use_dof_ref becomes a no-op.
        # EXP-027 (card C): "legacy" -> "_dof.npz" (bit-identical); "v2" -> "_dof_v2.npz" (object-aware retarget).
        variant = "" if self.cfg.dof_ref_variant == "legacy" else f"_{self.cfg.dof_ref_variant}"
        dof_path = self.cfg.seq_ref_path[:-3] + f"_dof{variant}.npz"  # ".pt" -> "_dof[_v2].npz"
        try:
            data = np.load(dof_path, allow_pickle=True)
        except FileNotFoundError:
            print(f"[DoF-RSI] no reference at {dof_path}; hand_dof_seq stays zeros")
            return
        names = [str(n) for n in data["joint_names"]]
        dof = torch.tensor(np.asarray(data["dof"], dtype=np.float32), device=self.device)  # (T, len(names))
        name2col = {n: i for i, n in enumerate(names)}
        hand_names = self.hand.joint_names
        missing = [n for n in hand_names if n not in name2col]
        if missing:
            raise KeyError(f"[DoF-RSI] hand joints absent from {dof_path}: {missing}\nfile has: {names}")
        seq = dof[:, [name2col[n] for n in hand_names]]  # (T, num_hand_dof) in hand joint order
        if seq.shape[0] != self.obj_pos_seq.shape[0]:
            raise ValueError(f"[DoF-RSI] dof frames {seq.shape[0]} != sequence frames {self.obj_pos_seq.shape[0]}")
        limits = self.hand.data.joint_pos_limits[0]  # (num_joints, 2)
        self.hand_dof_seq = torch.clamp(seq, limits[:, 0], limits[:, 1])
        self._dof_range = (limits[:, 1] - limits[:, 0]).clamp_min(1e-6)  # for normalized r_bc error
        # EXP-006d B': optionally zero BC weight on the 4 tendon-coupled J0 (FF/MF/RF/LF) the policy cannot directly
        # actuate. OFF by default -- EXP-006d-1 showed it regressed seq1 keypoint tracking by over-enforcing the
        # retarget joints under a different wrist. With it off, _bc_joint_weight stays all-ones = BC over all 22 DoF.
        if self.cfg.bc_actuated_only:
            self._bc_joint_weight = torch.tensor(
                [0.0 if (n.endswith("J0") and not n.endswith("THJ0")) else 1.0 for n in hand_names],
                device=self.device,
            )
        self.hand_dof_pos_reset[:] = self.hand_dof_seq[0]
        self._dof_ref_loaded = True
        print(f"[DoF-RSI] loaded {dof_path} -> hand_dof_seq {tuple(self.hand_dof_seq.shape)} (clipped to limits)")


    def _load_site_ref(self):
        # EXP-018: load the offline contact-site labels (per-frame per-finger contact_score + invalid mask) next to
        # the .pt so r_site can reward contact at the reference fingertip site. Absent file -> stay zeros (r_site no-op).
        site_path = self.cfg.seq_ref_path[:-3] + "_labels.npz"  # ".pt" -> "_labels.npz"
        try:
            data = np.load(site_path)
        except FileNotFoundError:
            print(f"[site-ref] no labels at {site_path}; r_site stays 0")
            return
        score = torch.tensor(np.asarray(data["contact_score"], dtype=np.float32), device=self.device)   # (T, 5)
        invalid = torch.tensor(np.asarray(data["invalid_mask"], dtype=np.float32), device=self.device)   # (T, 5)
        if score.shape[0] != self.obj_pos_seq.shape[0]:
            raise ValueError(f"[site-ref] label frames {score.shape[0]} != sequence frames {self.obj_pos_seq.shape[0]}")
        self.contact_score_seq = score
        self.invalid_seq = invalid
        self._site_ref_loaded = True
        print(f"[site-ref] loaded {site_path} -> contact_score {tuple(score.shape)}")


    def _load_phase_gates(self):
        # EXP-021 (P3): load the on-table acquisition frame indices (npz acq_gate_exp016) for phase-balanced RSI.
        # Absent file / no acq frames -> stay unloaded so _reset_idx keeps the EXP-016 sampling (no-op).
        path = self.cfg.seq_ref_path[:-3] + "_labels.npz"  # ".pt" -> "_labels.npz"
        try:
            data = np.load(path)
        except FileNotFoundError:
            print(f"[phase-RSI] no labels at {path}; phase-balanced RSI off")
            return
        acq = np.asarray(data["acq_gate_exp016"], dtype=np.float32).reshape(-1)  # (T,) on-table closing/pickup gate
        frames = np.nonzero(acq > 0.5)[0]
        if frames.shape[0] == 0:
            print(f"[phase-RSI] no acq frames in {path}; phase-balanced RSI off")
            return
        self._acq_frames = torch.tensor(frames, device=self.device, dtype=torch.long)
        self._phase_gates_loaded = True
        print(f"[phase-RSI] loaded {frames.shape[0]} acq frames from {path}")


    def _load_obj_kpts(self):
        # EXP-023: build the 6 canonical object-local keypoints (axis octahedron at radius 0.5*object_scale) for the
        # object-keypoint rotation reward. object_scale (bbox diagonal) is read from the labels npz; absent -> stay 0
        # (r_obj_kpt no-op). Isotropic axis points so every rotation axis displaces >=4 of the 6 keypoints (no blind axis).
        path = self.cfg.seq_ref_path[:-3] + "_labels.npz"  # ".pt" -> "_labels.npz"
        try:
            data = np.load(path)
        except FileNotFoundError:
            print(f"[obj-kpt] no labels at {path}; r_obj_kpt stays 0")
            return
        scale = float(np.asarray(data["object_scale"]))
        self._object_scale = scale  # EXP-026: g_free normalization
        r = 0.5 * scale
        axes = torch.tensor(
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            device=self.device,
        )
        self._obj_kpts_local = r * axes      # (6, 3) object body frame
        self._obj_kpts_loaded = True
        print(f"[obj-kpt] object_scale={scale:.4f} m -> 6 axis keypoints at r={r:.4f} m")


    def _load_wrist_ref(self):
        # EXP-024: load the offline wrist-orientation reference (per-frame Kabsch wrist quat from _compute_wrist.py)
        # next to the .pt so r_wristrot can reward matching the reference wrist. hand_rot_seq[0] == R_init by
        # construction (= the reset orientation). Absent file -> stay unloaded so r_wristrot is a no-op.
        wrist_path = self.cfg.seq_ref_path[:-3] + "_wrist.npz"  # ".pt" -> "_wrist.npz"
        try:
            data = np.load(wrist_path)
        except FileNotFoundError:
            print(f"[wrist-ref] no reference at {wrist_path}; r_wristrot stays 0")
            return
        seq = torch.tensor(np.asarray(data["hand_rot_seq"], dtype=np.float32), device=self.device)  # (T, 4) wxyz
        if seq.shape[0] != self.obj_pos_seq.shape[0]:
            raise ValueError(f"[wrist-ref] wrist frames {seq.shape[0]} != sequence frames {self.obj_pos_seq.shape[0]}")
        self.hand_rot_seq = seq
        self._wrist_ref_loaded = True
        print(f"[wrist-ref] loaded {wrist_path} -> hand_rot_seq {tuple(seq.shape)}")


    def _collect_target(self):
        t = self.episode_length_buf
        self.t = t
        t_next = torch.clamp(t + 1, max=(self.max_episode_length-1))
        
        # current ref
        self.obj_pos_ref = self.obj_pos_seq[t]
        self.obj_rot_ref = self.obj_rot_seq[t]
        self.obj_linvel_ref = self.obj_linvel_seq[t]
        self.obj_angvel_ref = self.obj_angvel_seq[t]
        self.obj_linvel_value_ref = self.obj_linvel_value_seq[t]
        self.obj_angvel_value_ref = self.obj_angvel_value_seq[t]

        self.fingertip_pos_ref = self.fingertip_pos_seq[t]
        self.mano_kpts_pos_ref = self.mano_kpts_pos_seq[t]
        self.hand_dof_ref = self.hand_dof_seq[t]   # EXP-006c B2: retargeted finger-DoF reference (zeros if not loaded)
        if self._wrist_ref_loaded:                 # EXP-024: per-frame wrist-orientation reference (hand_rot_seq[0]==R_init)
            self.hand_rot_ref = self.hand_rot_seq[t]
        if self._site_ref_loaded:                  # EXP-018: per-frame contact-site labels (current frame, aligned with ft_ref_local)
            self.contact_score_ref = self.contact_score_seq[t]
            self.invalid_ref = self.invalid_seq[t]

        # next ref
        self.obj_pos_next = self.obj_pos_seq[t_next]
        self.obj_rot_next = self.obj_rot_seq[t_next]
        self.obj_linvel_next = self.obj_linvel_seq[t_next]
        self.obj_angvel_next = self.obj_angvel_seq[t_next]
        self.obj_linvel_value_next = self.obj_linvel_value_seq[t_next]
        self.obj_angvel_value_next = self.obj_angvel_value_seq[t_next]

        self.hand_dof_next = self.hand_dof_seq[t_next]
        self.fingertip_pos_next = self.fingertip_pos_seq[t_next]
        self.mano_kpts_pos_next = self.mano_kpts_pos_seq[t_next]


    def _collect_state(self):
        # data for object
        object_state = self.object.data.root_state_w
        self.obj_pos = object_state[:,:3] - self.scene.env_origins
        self.obj_rot = object_state[:,3:7] 
        self.obj_linvel = object_state[:,7:10]
        self.obj_angvel = object_state[:,10:13]

        # data for hand
        hand_state = self.hand.data.root_state_w
        self.hand_pos = hand_state[:, :3] - self.scene.env_origins
        self.hand_rot = hand_state[:, 3:7]
        self.hand_linvel = hand_state[:,7:10]
        self.hand_angvel = hand_state[:,10:13]
        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # EXP-006d D: a free object spinning under saturated VOC torque can blow obj velocities to extreme/NaN, which
        # the rl_games running-mean normalizer ingests RAW (before clip_obs) -> poisons the shared fixed_sigma ->
        # 'normal expects std>=0' crash. Flag non-finite for early-termination, then bound the dynamic state feeding
        # the frozen observation. Bounds are far above any healthy value (ref |linvel|<0.62, |angvel|<10.4).
        self._state_nonfinite = ~(torch.isfinite(self.obj_pos).all(-1)
                                  & torch.isfinite(self.obj_linvel).all(-1)
                                  & torch.isfinite(self.obj_angvel).all(-1))
        self.obj_pos = torch.nan_to_num(self.obj_pos, nan=0.0, posinf=10.0, neginf=-10.0)
        self.obj_rot = torch.nan_to_num(self.obj_rot, nan=0.0, posinf=1.0, neginf=-1.0)
        self.obj_linvel = torch.nan_to_num(self.obj_linvel, nan=0.0).clamp(-50.0, 50.0)
        self.obj_angvel = torch.nan_to_num(self.obj_angvel, nan=0.0).clamp(-100.0, 100.0)
        self.hand_dof_vel = torch.nan_to_num(self.hand_dof_vel, nan=0.0).clamp(-100.0, 100.0)

        # data for handbodies
        body_state = self.hand.data.body_state_w[:, self.hand_bodies]
        hand_bodies_pos = body_state[:, :, :3]
        self.hand_bodies_pos = hand_bodies_pos - self.scene.env_origins.unsqueeze(1)
        self.hand_bodies_rot = body_state[:, :, 3:7]
        self.hand_bodies_linvel = body_state[:, :, 7:10]
        self.hand_bodies_angvel = body_state[:, :, 10:13]

        # data for fingertips
        fingertip_pos = self.hand_bodies_pos[:, self.fingertip_bodies]
        self.fingertip_rot = self.hand_bodies_rot[:, self.fingertip_bodies]
        self.fingertip_linvel = self.hand_bodies_linvel[:, self.fingertip_bodies]
        self.fingertip_angvel = self.hand_bodies_angvel[:, self.fingertip_bodies]

        # normal, axis
        self.normal = quat_apply(self.fingertip_rot, self.fingertip_normal)
        offset = quat_apply(self.fingertip_rot, self.fingertip_offset)
        # Use fingertip contact patches as MANO fingertip keypoints.
        self.hand_kpts_pos[:, self.cfg.MANO_kpts_except_fingertips] = self.hand_bodies_pos[:, self.cfg.body_to_kpts_except_fingertips]
        self.hand_kpts_pos[:, self.cfg.MANO_fingertips] = fingertip_pos + offset

        self.fingertip_pos = self.hand_kpts_pos[:, self.cfg.MANO_fingertips]
        
        # data for fingertip sensors
        for i in range(self.num_fingertips):
            force = self.contact_sensors[i].data.force_matrix_w
            self.fingertip_contact_forces[:, i] = force[:, 0, 0]
        self.fingertip_contact_forces_buf[:, 0] = torch.clamp_min((self.fingertip_contact_forces * (-self.normal)).sum(dim=-1), 0)



    def _compute_intermediate_values(self):
        self._collect_target()
        self._collect_state()

        # VOC (EXP-003): drive the object toward the reference with decaying external force/torque.
        self._apply_voc()

        # EXP-006d D: early-terminate diverging envs (reference-relative position divergence / runaway spin /
        # non-finite state) so a blown-up env is reset before it can NaN the shared PPO sigma. Failure-level
        # thresholds never fire on a healthy seq1/seq3 rollout; consumed and play-disabled in _get_dones.
        obj_pos_err = torch.norm(self.obj_pos - self.obj_pos_ref, dim=-1)
        obj_spin = torch.norm(self.obj_angvel, dim=-1)
        self.early_terminate = (obj_pos_err > self.cfg.et_obj_pos) | (obj_spin > self.cfg.et_obj_angvel) | self._state_nonfinite

        if not self.play:
            # Point visualization for debugging; you may change which points are shown.
            debug_vis1 = self.mano_kpts_pos_ref[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.goal_markers.visualize(debug_vis1.view(-1,3))
            debug_vis2 = self.hand_kpts_pos[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.debug_markers.visualize(debug_vis2.view(-1,3))

    def _apply_voc(self):
        # Virtual Object Controller: clipped PD force/torque driving the object toward the reference
        # trajectory (tracks reference velocity rather than damping to zero). Off in play and once the
        # gains reach 0; the buffer is zero-cleared (not skipped) so a stale wrench cannot persist.
        # EXP-005: gentle gains (kp_rot=0.5/torque_clip=0.1), reward-gated decay (pos/rot share one scale),
        # norm clamp on torque (preserves rotation axis; per-component would distort it).
        # EXP-029b: contact-conditioned random object perturbation (see gr_env_cfg.OBJ_PERTURB_SCALE). Computed
        # before the VOC branch so it also fires in the VOC-off/FORCE_VOC_OFF regime (the warm-resume robustifier's
        # intended window). Fires only in envs whose hand is in contact -- a free object is never shoved off-reference.
        perturb = None
        if self.cfg.obj_perturb_scale > 0.0 and not self.play:
            cf_p = self.fingertip_contact_forces_buf[:, 0]
            in_contact = (cf_p.max(dim=-1).values > self.cfg.contact_force_dead).float()
            fire = (torch.rand(self.num_envs, device=self.device) < self.cfg.obj_perturb_prob).float() * in_contact
            dirs = torch.randn((self.num_envs, 3), device=self.device)
            dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True).clamp_min(1e-6)
            perturb = (fire * self.cfg.obj_perturb_scale * self.cfg.voc_obj_mass * 9.81).unsqueeze(-1) * dirs
        if (self.play and not self.cfg.force_voc) or self.cfg.force_voc_off or (self.voc_kp <= 0.0 and self.voc_kp_rot <= 0.0):
            zeros = torch.zeros((self.num_envs, 1, 3), device=self.device)
            f0 = perturb.unsqueeze(1) if perturb is not None else zeros
            self.object.set_external_force_and_torque(f0, zeros, is_global=True)
            self._voc_force_norm = 0.0
            self._voc_torque_norm = 0.0
            self._voc_raw_torque_norm = 0.0
            if self.cfg.voc_contact_gate > 0.0:
                self._voc_assist_gate_mean = 0.0  # VOC off: log 0, not a stale pre-cliff gate value
            return
        kd = 2.0 * (self.cfg.voc_obj_mass * self.voc_kp) ** 0.5
        kd_rot = 2.0 * (self.cfg.voc_obj_inertia * self.voc_kp_rot) ** 0.5
        force = self.voc_kp * (self.obj_pos_ref - self.obj_pos) + kd * (self.obj_linvel_ref - self.obj_linvel)
        force = torch.clamp(force, -self.cfg.voc_force_clip, self.cfg.voc_force_clip)
        rot_err = axis_angle_from_quat(quat_mul(self.obj_rot_ref, quat_conjugate(self.obj_rot)))
        torque = self.voc_kp_rot * rot_err + kd_rot * (self.obj_angvel_ref - self.obj_angvel)
        # Norm clamp (not per-component): caps the torque magnitude while preserving its rotation axis.
        raw_torque_norm = torch.norm(torque, dim=-1, keepdim=True)
        torque = torque * torch.clamp(self.cfg.voc_torque_clip / (raw_torque_norm + 1e-8), max=1.0)
        # EXP-029 (I1): contact-gated assist (see gr_env_cfg.VOC_CONTACT_GATE). Contact forces for this step were
        # collected at _collect_state above; presence = the r_contact soft transform, top-2 fingers. The perturbation
        # is added AFTER the gate (it is adversarial and already contact-conditioned -- never attenuate it).
        if self.cfg.voc_contact_gate > 0.0:
            cf_g = self.fingertip_contact_forces_buf[:, 0]
            soft_g = 1.0 - torch.exp(
                -torch.clamp(cf_g - self.cfg.contact_force_dead, 0.0, self.cfg.contact_force_cap) / self.cfg.contact_force_scale
            )
            presence_g = torch.nan_to_num(torch.topk(soft_g, 2, dim=-1).values.mean(dim=-1), nan=0.0)
            assist_gate = torch.clamp(
                self.cfg.voc_contact_floor + (1.0 - self.cfg.voc_contact_floor) * presence_g / self.cfg.voc_contact_tau,
                0.0, 1.0,
            )
            force = force * assist_gate.unsqueeze(-1)
            torque = torque * assist_gate.unsqueeze(-1)
            self._voc_assist_gate_mean = float(assist_gate.mean())
        if perturb is not None:
            force = force + perturb
        self.object.set_external_force_and_torque(force.unsqueeze(1), torque.unsqueeze(1), is_global=True)
        self._voc_force_norm = float(torch.norm(force, dim=-1).mean())
        self._voc_torque_norm = float(torch.norm(torque, dim=-1).mean())
        self._voc_raw_torque_norm = float(raw_torque_norm.mean())

    def _update_voc_gains(self):
        # Reward-gated auto-curriculum (EXP-005, DexMachina Algorithm 1 spirit): hold full during warmup;
        # then every check_interval env-steps decay kp/kp_rot by decay_ratio IF all gate EMAs clear their
        # thresholds (re-evaluated continuously, so a grasp collapse freezes further decay). A forced linear
        # ramp over [fuse_start, fuse_end] guarantees VOC=0 even if the gate never opens. pos/rot share one scale.
        if (self.play and not self.cfg.force_voc) or self.cfg.force_voc_off:
            self.voc_kp = 0.0
            self.voc_kp_rot = 0.0
            return
        progress = self.voc_step / self.cfg.voc_decay_total_steps
        self.voc_progress = progress
        if progress < self.cfg.voc_warmup_frac:
            return
        if progress >= self.cfg.voc_fuse_start:
            # Forced linear ramp to 0 (deadlock fuse / final handoff), from whatever the gate left.
            if self._voc_fuse_kp0 is None:
                self._voc_fuse_kp0 = self.voc_kp
                self._voc_fuse_kp_rot0 = self.voc_kp_rot
            frac = (progress - self.cfg.voc_fuse_start) / (self.cfg.voc_fuse_end - self.cfg.voc_fuse_start)
            frac = min(max(frac, 0.0), 1.0)
            self.voc_kp = self._voc_fuse_kp0 * (1.0 - frac)
            self.voc_kp_rot = self._voc_fuse_kp_rot0 * (1.0 - frac)
            return
        # Gated decay window [warmup, fuse_start). EXP-006a C2: decay only when (a) the gate is open AND (b) the
        # gate margin has PLATEAUED — so the VOC cannot drive decay while it is still inflating its own gate
        # signal (seq3's 14-consecutive runaway). After each decay, depress the gate EMAs to their thresholds and
        # clear the history (DexMachina deque.clear analog) so the next decay must be RE-EARNED at the weakened
        # gain. The forced fuse ramp above remains the backstop.
        gate_margin = min(
            self.voc_s_imi - self.cfg.voc_sigma_imi,
            self.voc_s_grasp - self.cfg.voc_sigma_grasp,
            self.voc_s_obj_pos - self.cfg.voc_sigma_obj_pos,
        )  # > 0 iff all three EMAs clear their thresholds (== old gate_open)
        if self.voc_step % self.cfg.voc_check_interval == 0:
            self._voc_sig_deque.append(gate_margin)
            # mean(|step-change|), not gradient.mean(): an oscillation that rises then falls averages to ~0 under
            # gradient.mean() and would be a false plateau; mean(|diff|) flags any non-flat signal.
            plateaued = (
                len(self._voc_sig_deque) >= self.cfg.voc_grad_deque_len
                and float(np.mean(np.abs(np.diff(np.asarray(self._voc_sig_deque, dtype=np.float64)))))
                <= self.cfg.voc_grad_threshold
            )
            if gate_margin > 0.0 and plateaued:
                self.voc_kp *= self.cfg.voc_decay_ratio
                self.voc_kp_rot *= self.cfg.voc_decay_ratio
                self.voc_s_imi = min(self.voc_s_imi, self.cfg.voc_sigma_imi)
                self.voc_s_grasp = min(self.voc_s_grasp, self.cfg.voc_sigma_grasp)
                self.voc_s_obj_pos = min(self.voc_s_obj_pos, self.cfg.voc_sigma_obj_pos)
                self._voc_sig_deque.clear()
                if self.voc_kp < 0.01 * self.cfg.voc_kp_pos:
                    self.voc_kp = 0.0
                    self.voc_kp_rot = 0.0


    def compute_full_observations(self):
        vel_scale = self.cfg.vel_obs_scale
        obs = torch.cat(
            (
                # proprioception (hand joints)
                unscale(self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits),
                self.hand_dof_vel * vel_scale,
                # hand root (floating wrist)
                self.hand_pos,
                quat_to_6d(self.hand_rot),
                self.hand_linvel * vel_scale,
                self.hand_angvel * vel_scale,
                # object current state
                self.obj_pos,
                quat_to_6d(self.obj_rot),
                self.obj_linvel * vel_scale,
                self.obj_angvel * vel_scale,
                # current hand keypoints
                self.hand_kpts_pos.reshape(self.num_envs, -1),
                # fingertip contact magnitude (only [:, 0] is populated)
                self.fingertip_contact_forces_buf[:, 0],
                # tracking errors (reference encoded as current + error)
                (self.mano_kpts_pos_ref - self.hand_kpts_pos).reshape(self.num_envs, -1),
                self.obj_pos_ref - self.obj_pos,
                axis_angle_from_quat(quat_mul(self.obj_rot_ref, quat_conjugate(self.obj_rot))),
                # phase (normalized time within episode)
                (self.t.float() / self.max_episode_length).unsqueeze(-1),
            ),
            dim=-1,
        )
        # EXP-014 enriched obs (FILLABLE, frozen-safe; reward unchanged from 006d): append object-frame contact
        # geometry per OBS_* toggle so the policy can SEE fingertip-on-object position / push direction and close
        # the grasp loop perceptually (vs reward-forcing, which collapsed seq3). Per-block ablation.
        if self.cfg.obs_ft_local or self.cfg.obs_force_vec:
            obj_q_inv_ft = quat_conjugate(self.obj_rot).unsqueeze(1).expand(-1, self.num_fingertips, -1)
            if self.cfg.obs_ft_local:
                ft_local_obs = quat_apply(obj_q_inv_ft, self.fingertip_pos - self.obj_pos.unsqueeze(1))
                obs = torch.cat((obs, ft_local_obs.reshape(self.num_envs, -1)), dim=-1)
            if self.cfg.obs_force_vec:
                cf_norm = torch.norm(self.fingertip_contact_forces, dim=-1, keepdim=True).clamp_min(1e-6)
                cf_capped = self.fingertip_contact_forces * (cf_norm.clamp(max=self.cfg.contact_force_cap) / cf_norm)
                force_obj = quat_apply(obj_q_inv_ft, cf_capped) / self.cfg.contact_force_scale
                obs = torch.cat((obs, force_obj.reshape(self.num_envs, -1)), dim=-1)
        return obs
    

@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def compute_rewards(
    obj_pos: torch.Tensor,
    obj_pos_ref: torch.Tensor,
    d_rot: torch.Tensor,
    hand_kpts_pos: torch.Tensor,
    mano_kpts_pos_ref: torch.Tensor,
    d_grasp: torch.Tensor,
    contact_term: torch.Tensor,
    actions: torch.Tensor,
    hand_dof_vel: torch.Tensor,
    fingertip_idx: torch.Tensor,
    beta_pos: float,
    beta_rot: float,
    beta_imi: float,
    beta_imi_high: float,
    beta_grasp: float,
    w_obj_pos: float,
    lambda_obj: float,
    lambda_imi: float,
    lambda_grasp: float,
    lambda_contact: float,
    action_penalty_scale: float,
    dof_penalty_scale: float,
    hand_dof_pos: torch.Tensor,
    hand_dof_ref: torch.Tensor,
    dof_range: torch.Tensor,
    beta_bc: float,
    bc_weight: torch.Tensor,
    bc_joint_weight: torch.Tensor,
    release_gate: torch.Tensor,
    beta_release: float,
    lambda_release: float,
):
    # Object tracking. EXP-006a C1: additive (convex) combination of position and rotation terms, REPLACING the
    # product r_pos*exp(-beta_rot*d_rot). The product zeroed the WHOLE object reward (incl. the learnable position
    # part) when rotation was far off — fatal for seq2, whose 127deg rotation is unreachable by the (saturated)
    # VOC torque. Convex sum stays in (0, 1] so lambda_obj is unchanged. r_pos is still returned RAW for the
    # position-only decay gate.
    obj_diff = obj_pos - obj_pos_ref
    d_pos = torch.sqrt(torch.sum(obj_diff * obj_diff, dim=-1) + 1e-8)
    r_pos = torch.exp(-beta_pos * d_pos)
    r_rot = torch.exp(-beta_rot * d_rot)
    r_obj = w_obj_pos * r_pos + (1.0 - w_obj_pos) * r_rot

    # Hand imitation: multi-scale exp (dense at large error + precise at small error).
    kpt_diff = hand_kpts_pos - mano_kpts_pos_ref
    dk = torch.sqrt(torch.sum(kpt_diff * kpt_diff, dim=-1) + 1e-8)
    dk_ft = dk[:, fingertip_idx].mean(dim=-1)  # fingertip-only kpt error (reused by r_release + the log below)
    r_imi = (0.7 * torch.exp(-beta_imi * dk) + 0.3 * torch.exp(-beta_imi_high * dk)).mean(dim=-1)

    # EXP-005 object-local grasp (d_grasp computed eagerly in the object body frame): grasp the correct
    # point on the ACTUAL object regardless of its orientation. Replaces world-frame r_rel.
    r_grasp = torch.exp(-beta_grasp * d_grasp).mean(dim=-1)

    # EXP-005 contact presence (exogenously gated soft term, computed eagerly and passed in).
    r_contact = contact_term

    # Behavior-cloning reward on the retargeted finger-DoF reference (normalized per-joint error |q-q_ref|/range).
    # EXP-006d B': weighted over the 18 ACTUATED joints only (bc_joint_weight zeros the 4 tendon-coupled J0 the policy
    # cannot directly actuate -> stops over-penalizing distal flexion = the "fingers won't extend" pressure).
    # bc_weight is per-env = lambda_bc * contact_gate (0 unless the reference is loaded); a gentle, non-collision-aware prior.
    d_dof = torch.abs((hand_dof_pos - hand_dof_ref) / dof_range)
    r_bc = torch.exp(-beta_bc * (d_dof * bc_joint_weight).sum(dim=-1) / bc_joint_weight.sum())

    # EXP-015: release-aware fingertip-imitation boost. release_gate>0 ONLY on reference-release frames (computed
    # eagerly), so this re-weights the existing fingertip-keypoint error toward the OPENING reference exactly when
    # the hand must let go. Zero during grasp/hold and on no-release sequences -> adds no new local optimum.
    r_release = release_gate * torch.exp(-beta_release * dk_ft)

    # Regularization (scales are negative in cfg).
    p_act = action_penalty_scale * torch.sum(actions * actions, dim=-1)
    p_dof = dof_penalty_scale * torch.sum(hand_dof_vel * hand_dof_vel, dim=-1)

    reward = lambda_obj * r_obj + lambda_imi * r_imi + lambda_grasp * r_grasp + lambda_contact * r_contact + bc_weight * r_bc + lambda_release * r_release + p_act + p_dof
    reward = torch.nan_to_num(reward, nan=0.0, posinf=10.0, neginf=0.0)  # EXP-006d D: never feed NaN/inf reward to PPO
    reward = torch.clamp_min(reward, 0.0)

    logs_dict = {
        "reward/total": reward,
        "reward/obj": lambda_obj * r_obj,
        "reward/obj_pos": lambda_obj * w_obj_pos * r_pos,
        "reward/obj_rot": lambda_obj * (1.0 - w_obj_pos) * r_rot,
        "reward/imi": lambda_imi * r_imi,
        "reward/grasp": lambda_grasp * r_grasp,
        "reward/contact": lambda_contact * r_contact,
        "reward/bc": bc_weight * r_bc,
        "reward/bc_raw": r_bc,
        "reward/release": lambda_release * r_release,
        "reward/pen_action": p_act,
        "reward/pen_dof": p_dof,
        "dist/obj_pos": d_pos,
        "dist/obj_rot": d_rot,
        "dist/kpt": dk.mean(dim=-1),
        "dist/kpt_wrist": dk[:, 0],
        "dist/kpt_fingertip": dk_ft,
        "dist/grasp": d_grasp.mean(dim=-1),
    }

    return reward, logs_dict, r_imi, r_grasp, r_pos



# Utils
def quat_to_6d(quat: torch.Tensor) -> torch.Tensor:
    return matrix_to_rotation_6d(matrix_from_quat(F.normalize(quat, dim=-1)))


def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    a1 = rot_6d[..., 0:3]
    a2 = rot_6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    return axis_angle_from_quat(quat_from_matrix(matrix))
