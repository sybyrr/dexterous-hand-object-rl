# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-
# sim/IsaacLab/blob/main/CONTRIBUTORS.md). All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path
import os
from gr.asset.shadow_hand import SHADOW_HAND_CFG
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[6]

# Sequence selection via env var SEQ (sequence1 | sequence2 | sequence3; default sequence1).
# Universal-policy: same reward/network/hyperparameters for all sequences — only the data file,
# object USD, and frame count differ. Set e.g. `SEQ=sequence2` before launching train/play.
SEQ = os.environ.get("SEQ", "sequence1").strip()  # strip() guards against trailing space (cmd `set` quirk)
_END_FRAME = {"sequence1": 250, "sequence2": 660, "sequence3": 510}
SEQ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / SEQ / f"{SEQ}.pt")
OBJ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "object" / f"{SEQ}.usd")
END_FRAME = _END_FRAME[SEQ]

# Design toggles, read from environment variables so that training and play share one code path.
# Submitted configuration (identical for all sequences):
#   USE_DOF_REF=1 LAMBDA_BC=0.3 OBS_FT_LOCAL=1 OBS_FORCE_VEC=0 LAMBDA_FC=1.0 R_FC_GATE=acq
# Every other toggle is an ablation option and stays at its default.

# Offline-retargeted finger-joint reference (data/HOCAP/<SEQ>/<SEQ>_dof.npz).
USE_DOF_REF = os.environ.get("USE_DOF_REF", "0").strip() == "1"
# Play only: start the rollout at this reference frame (-1 = off, start from frame 0).
RENDER_GATE_FRAME = int(os.environ.get("RENDER_GATE_FRAME", "-1"))
# Weight of the behavior-cloning reward on the retargeted finger joints (0 = off).
LAMBDA_BC = float(os.environ.get("LAMBDA_BC", "0"))
# Optional observation blocks in the object frame, 15 dimensions each.
OBS_FT_LOCAL = os.environ.get("OBS_FT_LOCAL", "1").strip() == "1"    # object-frame fingertip offset (15)
OBS_FORCE_VEC = os.environ.get("OBS_FORCE_VEC", "1").strip() == "1"  # object-frame contact-force vector (15)
# Weight of the release reward: follow the reference fingertips while they move away from the object (0 = off).
LAMBDA_RELEASE = float(os.environ.get("LAMBDA_RELEASE", "0"))
# Weight of the force-closure reward (0 = off). R_FC_GATE selects when it is active:
#   "acq"    = while the reference hand closes on the object and the object is still on the table
#   "motion" = while the reference object is moving or lifted
LAMBDA_FC = float(os.environ.get("LAMBDA_FC", "0"))
R_FC_GATE = os.environ.get("R_FC_GATE", "acq").strip()
# Number of thumb-finger pairs averaged by the force-closure reward (1 = best pair only).
R_FC_TOPK = int(os.environ.get("R_FC_TOPK", "1"))
# Contact-site reward: contact at the reference fingertip position, weighted by the per-finger contact labels in
# data/HOCAP/<SEQ>/<SEQ>_labels.npz. Inactive for invalid labels and during release (LAMBDA_SITE=0 = off).
USE_SITE_REF = os.environ.get("USE_SITE_REF", "0").strip() == "1"
LAMBDA_SITE = float(os.environ.get("LAMBDA_SITE", "0"))
BETA_SITE = float(os.environ.get("BETA_SITE", "20"))
# Diagnostic: keep the assist force (VOC) on during play. Evaluation always uses 0.
FORCE_VOC = os.environ.get("FORCE_VOC", "0").strip() == "1"
# Force the assist force off during training, e.g. when continuing from a checkpoint (the decay schedule restarts
# from zero on resume).
FORCE_VOC_OFF = os.environ.get("FORCE_VOC_OFF", "0").strip() == "1"
# Weight of a one-sided penalty on finger flexion beyond the retargeted reference, active on the table only (0 = off).
LAMBDA_FLEX_PEN = float(os.environ.get("LAMBDA_FLEX_PEN", "0"))
FLEX_MARGIN = float(os.environ.get("FLEX_MARGIN", "0.10"))   # rad of over-flexion past q_ref before the penalty bites
# 1 = apply the flexion penalty only while the reference hand is away from the object.
FLEX_GATE_FREE = float(os.environ.get("FLEX_GATE_FREE", "0"))
# Sample about 30% of the training start frames from the pickup phase (0 = off).
RSI_PHASE_BALANCED = os.environ.get("RSI_PHASE_BALANCED", "0").strip() == "1"
# Object-keypoint reward: match six points fixed to the object between the current and reference pose. The points
# move under both translation and rotation, so the gradient stays usable at large rotation errors (0 = off).
LAMBDA_OBJ_KPT = float(os.environ.get("LAMBDA_OBJ_KPT", "0"))
BETA_OBJ_KPT = float(os.environ.get("BETA_OBJ_KPT", "10"))
# Wrist-orientation reward: exp(-BETA_WRISTROT * angle to the reference wrist rotation). Needs <SEQ>_wrist.npz
# (0 = off).
LAMBDA_WRISTROT = float(os.environ.get("LAMBDA_WRISTROT", "0"))
BETA_WRISTROT = float(os.environ.get("BETA_WRISTROT", "1"))
# Also apply the behavior-cloning reward, scaled by this factor, while the hand closes on the object (0 = off).
BC_GATE_ACQ_SCALE = float(os.environ.get("BC_GATE_ACQ_SCALE", "0"))
# Also apply the behavior-cloning reward, scaled by this factor, while the hand is away from the object (0 = off).
BC_GATE_FREE_SCALE = float(os.environ.get("BC_GATE_FREE_SCALE", "0"))
# Scale the hand-imitation reward by object tracking: weight * (floor + (1 - floor) * r_pos) (1.0 = off).
IMI_GATE_FLOOR = float(os.environ.get("IMI_GATE_FLOOR", "1.0"))
# 1 = use fingertip contact instead of r_pos in the scaling above.
IMI_GATE_CONTACT = os.environ.get("IMI_GATE_CONTACT", "0").strip() == "1"
# Scale the wrist reward by exp(-K * object position error); the value is K in 1/m (0 = off).
WRISTROT_GATE_HELD = float(os.environ.get("WRISTROT_GATE_HELD", "0"))
# Free-space gate g_free = clamp((d_ref / object_scale - G_FREE_LO) / G_FREE_WIDTH, 0, 1), where d_ref is the
# reference fingertip-object distance. LAMBDA_IMI_FREE adds imitation reward in free space and OBJ_KPT_FREE_FADE
# fades the object-keypoint reward there (both 0 = off).
LAMBDA_IMI_FREE = float(os.environ.get("LAMBDA_IMI_FREE", "0"))
OBJ_KPT_FREE_FADE = float(os.environ.get("OBJ_KPT_FREE_FADE", "0"))
G_FREE_LO = float(os.environ.get("G_FREE_LO", "0.65"))
G_FREE_WIDTH = float(os.environ.get("G_FREE_WIDTH", "0.25"))
# Which retargeted finger reference to load: "legacy" = <SEQ>_dof.npz, any other value X = <SEQ>_dof_X.npz.
DOF_REF_VARIANT = os.environ.get("DOF_REF_VARIANT", "legacy")
# Scale the assist force by fingertip contact: clamp(floor + (1 - floor) * contact / tau, 0, 1) (0 = off).
VOC_CONTACT_GATE = float(os.environ.get("VOC_CONTACT_GATE", "0"))    # 0=off; 1=on
VOC_CONTACT_FLOOR = float(os.environ.get("VOC_CONTACT_FLOOR", "0.2"))
VOC_CONTACT_TAU = float(os.environ.get("VOC_CONTACT_TAU", "0.5"))
# Random pushes on the object while the hand is in contact, as a robustness option (0 = off).
OBJ_PERTURB_SCALE = float(os.environ.get("OBJ_PERTURB_SCALE", "0"))  # x (m*g) force magnitude
OBJ_PERTURB_PROB = float(os.environ.get("OBJ_PERTURB_PROB", "0.025"))
# Hand-imitation level required for the reward-gated decay of the assist force.
VOC_SIGMA_IMI = float(os.environ.get("VOC_SIGMA_IMI", "0.75"))


@configclass
class GrEnvCfg(DirectRLEnvCfg):
    play = False
    asymmetric_obs = False
    
    # Must match compute_full_observations(): 212 base dimensions plus 15 per optional block.
    # The submitted configuration has 227.
    observation_space = 212 + (15 if OBS_FT_LOCAL else 0) + (15 if OBS_FORCE_VEC else 0)
    obs_ft_local = OBS_FT_LOCAL
    obs_force_vec = OBS_FORCE_VEC

    # env
    decimation = 4
    obs_type = "full"

    table_upper_z = 0.4
    table_pos_z = -0.1

    hand_mount = 'robot0_hand_mount'
    root_body = 'robot0_palm'


    body_to_kpts_except_fingertips = [0, 5, 20, 22 , 1, 11, 16, 2, 12, 17, 3, 13, 18, 9, 19, 21]
    MANO_kpts = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
    MANO_kpts_except_fingertips = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
    MANO_fingertips = [4, 8, 12, 16, 20]
    MANO_rigids = [0, 5, 9, 13]

    seq_ref_path = SEQ_PATH
    obj_path = OBJ_PATH
    start_frame = 0
    end_frame = END_FRAME
    
    action_fps = 30
    episode_length = max(1, end_frame - start_frame)
    num_frame_chunk = episode_length
    episode_length_s = (((num_frame_chunk)*10)//action_fps)/10.0
    warm_up_epochs = 0


    # PD controller gains
    K_pos = 4000
    K_rot = 160

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / (action_fps * decimation),
        render_interval=decimation,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_patch_count=5 * 2**17,
            gpu_total_aggregate_pairs_capacity=2 ** 22,
        ),
    )

    # robot
    robot_cfg: ArticulationCfg = SHADOW_HAND_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    
    # camera
    viewer: ViewerCfg = ViewerCfg(
        eye=(3.0, 3.0, 2.0),
        lookat=(1.0, 1.0, 0.2),
    )

    num_revolving_joints = 22
    actuated_joint_names = [
        "robot0_FFJ3",
        "robot0_FFJ2",
        "robot0_FFJ1",
        "robot0_MFJ3",
        "robot0_MFJ2",
        "robot0_MFJ1",
        "robot0_RFJ3",
        "robot0_RFJ2",
        "robot0_RFJ1",
        "robot0_LFJ4",
        "robot0_LFJ3",
        "robot0_LFJ2",
        "robot0_LFJ1",
        "robot0_THJ4",
        "robot0_THJ3",
        "robot0_THJ2",
        "robot0_THJ1",
        "robot0_THJ0",
    ]
    fingertip_body_names = [
        "robot0_thdistal",
        "robot0_ffdistal",
        "robot0_mfdistal",
        "robot0_rfdistal",
        "robot0_lfdistal",
    ]

    end_joint_names = [
        "robot0_FFJ3",
        "robot0_MFJ3",
        "robot0_RFJ3",
        "robot0_LFJ3",
        "robot0_THJ3",
    ]
    
    num_dof = len(actuated_joint_names)
    action_space = 9 + num_dof # trans + rotation + joint
    state_space = 0
    
    object_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=obj_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=2048, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    
    goal_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/goal_markers",
        markers={
            "goal": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Shapes/sphere.usd",
                scale=(0.03, 0.03, 0.03),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.0, 0.0),
                ),
            )
        }
    )

    debug_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/debug_markers",
        markers={
            "debug": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Shapes/sphere.usd",
                scale=(0.03, 0.03, 0.03),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.0, 1.0, 0.0),
                ),
            )
        }
    )

    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/table",
        spawn=sim_utils.CuboidCfg(
            size=(1.5, 1.5, 2*(table_upper_z-table_pos_z)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, table_pos_z)),
    )

    action_dt = 1 / action_fps
    
    action_penalty_scale = -0.004
    dof_penalty_scale = -0.001

    # reward tracking weights — shared across all sequences (universal-policy constraint)
    beta_pos = 20.0
    beta_rot = 5.0
    beta_imi = 5.0        # multi-scale low (dense signal at large error)
    beta_imi_high = 20.0  # multi-scale high (precision pressure at small error)
    lambda_obj = 2.0
    lambda_imi = 2.0
    # Object reward = w_obj_pos * r_pos + (1 - w_obj_pos) * r_rot. A sum rather than a product, so the position term
    # keeps its gradient even when the rotation error is large.
    w_obj_pos = 0.6

    # Fraction of training episodes that start at frame 0. The others start at a random reference frame (RSI), while
    # evaluation always starts at frame 0.
    rsi_frame0_prob = 0.35

    # Retargeted finger reference: fingers are reset to the retargeted pose of the sampled frame.
    use_dof_ref = USE_DOF_REF
    render_gate_frame = RENDER_GATE_FRAME
    # r_bc = exp(-beta_bc * mean(|q - q_ref| / joint range)). Kept weak because the retargeting ignores collisions.
    beta_bc = 4.0
    lambda_bc = LAMBDA_BC
    # True = exclude the four coupled joints (J0) from r_bc. Off in the submitted configuration.
    bc_actuated_only = False

    # Early termination when the object is lost or spins out of control, so that a diverging environment cannot
    # destabilize PPO. The thresholds are far above values seen in normal tracking.
    et_obj_pos = 0.4        # m; ||obj_pos - obj_pos_ref|| above this = object lost/diverged
    et_obj_angvel = 40.0    # rad/s; ~4x max reference angular speed = runaway free-object spin

    # Grasp reward: match each fingertip's offset in the object's own frame, so the hand targets the right point on the
    # actual object even when it is rotated away from the reference.
    beta_grasp = 20.0
    lambda_grasp = 1.0
    # Contact reward: rewards the presence of fingertip contact, not its magnitude, while the reference object is moving
    # or lifted.
    lambda_contact = 0.5
    contact_force_dead = 0.05   # N; below this = noise floor, no presence
    contact_force_scale = 0.4   # N; soft = 1 - exp(-(cf-dead)/scale); keeps gradient over observed 0.3-0.6N grasps
    contact_force_cap = 1.0     # N; clamp so the term cannot be inflated by pressing harder
    contact_gate_linvel = 0.02  # m/s ref object linear speed -> manipulation phase
    contact_gate_angvel = 0.2   # rad/s ref object angular speed
    contact_gate_lift = 0.02    # m above frame-0 z -> object airborne, must be held

    # Release reward: release_gate = clamp(increase in reference fingertip-object distance / release_eps, 0, 1).
    release_eps = 0.005        # m/step ref fingertip<->object separation rate that saturates the gate
    beta_release = 20.0        # sharpness (= beta_grasp / beta_imi_high)
    lambda_release = LAMBDA_RELEASE

    # Force-closure reward: r_fc = gate * best thumb-finger pair (opposing span * both in contact).
    # See LAMBDA_FC and R_FC_GATE above.
    lambda_fc = LAMBDA_FC
    r_fc_gate = R_FC_GATE
    r_fc_topk = R_FC_TOPK
    use_site_ref = USE_SITE_REF
    lambda_site = LAMBDA_SITE
    beta_site = BETA_SITE
    force_voc = FORCE_VOC
    force_voc_off = FORCE_VOC_OFF
    lambda_flex_pen = LAMBDA_FLEX_PEN
    flex_margin = FLEX_MARGIN
    flex_gate_free = FLEX_GATE_FREE
    rsi_phase_balanced = RSI_PHASE_BALANCED
    lambda_obj_kpt = LAMBDA_OBJ_KPT
    beta_obj_kpt = BETA_OBJ_KPT
    lambda_wristrot = LAMBDA_WRISTROT
    beta_wristrot = BETA_WRISTROT
    bc_gate_acq_scale = BC_GATE_ACQ_SCALE
    bc_gate_free_scale = BC_GATE_FREE_SCALE
    imi_gate_floor = IMI_GATE_FLOOR
    imi_gate_contact = IMI_GATE_CONTACT
    wristrot_gate_held = WRISTROT_GATE_HELD
    lambda_imi_free = LAMBDA_IMI_FREE
    obj_kpt_free_fade = OBJ_KPT_FREE_FADE
    g_free_lo = G_FREE_LO
    g_free_width = G_FREE_WIDTH
    dof_ref_variant = DOF_REF_VARIANT
    voc_contact_gate = VOC_CONTACT_GATE
    voc_contact_floor = VOC_CONTACT_FLOOR
    voc_contact_tau = VOC_CONTACT_TAU
    obj_perturb_scale = OBJ_PERTURB_SCALE
    obj_perturb_prob = OBJ_PERTURB_PROB

    # Virtual Object Controller (DexMachina §4.3) — external force/torque PD driving the object toward the
    # reference; gains decay (reward-gated) so the policy takes over. Off in play; identical across sequences.
    voc_kp_pos = 200.0          # N/m; steady-state error under gravity ~ m*g/kp = 5mm
    voc_force_clip = 8.0        # N; bounds assistance to a policy-reproducible regime
    voc_kp_rot = 0.5            # N*m/rad
    voc_torque_clip = 0.1       # N*m
    voc_obj_mass = 0.1          # for translation critical damping kd = 2*sqrt(m*kp)
    voc_obj_inertia = 5.0e-4    # rough; for rotation critical damping kd_rot = 2*sqrt(I*kp_rot)
    voc_ema_alpha = 0.005       # raw [0,1] reward EMA smoothing (gate signals + logging)
    # Decay schedule (following DexMachina): hold the full gains during warm-up, then multiply them by voc_decay_ratio
    # whenever hand imitation, grasp, and object position all pass their thresholds. A linear ramp over
    # [voc_fuse_start, voc_fuse_end] guarantees that the assist reaches zero.
    voc_warmup_frac = 0.20
    voc_decay_ratio = 0.80      # kp,kp_rot *= ratio per gated check (DexMachina CLI default 0.8)
    voc_check_interval = 320    # env-steps between gated decays (~40 epochs; matches DexMachina refractory)
    voc_sigma_imi = VOC_SIGMA_IMI  # gate: hand-imitation EMA
    voc_sigma_grasp = 0.30      # gate: object-local grasp EMA
    voc_sigma_obj_pos = 0.30    # gate: object POSITION EMA (not the pos*rot product)
    voc_fuse_start = 0.70       # forced linear ramp start (progress fraction)
    voc_fuse_end = 0.80         # the assist is zero from here on
    voc_decay_total_steps = 40000  # horizon_length (8) * 5000 epochs, so the assist is off from epoch 4000
    # A decay step also requires the gate signal to have leveled off: mean |change| over the last voc_grad_deque_len
    # checks must be at most voc_grad_threshold.
    voc_grad_deque_len = 6      # checks (~6*40=240 epochs) over which to assess plateau
    voc_grad_threshold = 0.005  # max mean |gate-margin step-change| per check to count as plateaued

    act_moving_average = 0.5
    global_moving_average = 0.2

    adaptive_uniform_ratio = 0.1
    adaptive_alpha = 0.001
    vel_obs_scale = 0.2

    def __post_init__(self):
        super().__post_init__()
        for finger in self.fingertip_body_names:
            setattr(
                self.scene,
                f'contact_sensor_{finger}',
                ContactSensorCfg(
                    prim_path=f'{{ENV_REGEX_NS}}/Robot/{finger}',
                    update_period=0.0,
                    history_length=6,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                ),
            )
