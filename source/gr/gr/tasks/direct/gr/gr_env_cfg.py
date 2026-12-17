# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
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

# EXP-006c: optional offline-retargeted finger-DoF reference (data/HOCAP/<SEQ>/<SEQ>_dof.npz).
# Toggled via env var so train and play share one code path. Universal-policy: the SAME toggle for all
# sequences (only the per-sequence DATA file differs, like the .pt/.usd already do).
USE_DOF_REF = os.environ.get("USE_DOF_REF", "0").strip() == "1"
# Play-only render gate: RSI to this reference frame so the rollout starts in the retargeted grasp pose
# (-1 = off = normal play from frame 0). Used to visually validate the retarget before training.
RENDER_GATE_FRAME = int(os.environ.get("RENDER_GATE_FRAME", "-1"))
# EXP-006c B2: weak behavior-cloning reward weight on the retargeted finger-DoF reference (0 = off = DoF-RSI only).
# Toggled via env var so 006c-1 (LAMBDA_BC=0) and 006c-2 (LAMBDA_BC>0) share one code path. Universal across sequences.
LAMBDA_BC = float(os.environ.get("LAMBDA_BC", "0"))
# EXP-014: enriched-observation ablation toggles (object-frame contact geometry, 15 dim each). Per-block env vars
# so each ablation = a flag change (no code edit / obs_space-sync error per run). Universal across sequences.
OBS_FT_LOCAL = os.environ.get("OBS_FT_LOCAL", "1").strip() == "1"    # object-frame fingertip offset (15)
OBS_FORCE_VEC = os.environ.get("OBS_FORCE_VEC", "1").strip() == "1"  # object-frame contact-force vector (15)
# EXP-015: release-aware fingertip-imitation boost weight (0 = off = exactly 006d/ft_local). Pays the hand to OPEN
# toward the reference fingertips during the reference RELEASE (ref fingertips retreating from the object). Universal.
LAMBDA_RELEASE = float(os.environ.get("LAMBDA_RELEASE", "0"))
# EXP-016: acquisition-gated force-closure reward weight (0 = off = exactly ft_local, no r_fc). R_FC_GATE picks
# r_fc's gate: "acq" = closing-rate * not-airborne (default, seq3-safe); "motion" = the object-motion contact_gate
# (= EXP-011 r_fc, the seq3-breaking baseline) for the gate-isolation control run. Universal across sequences.
LAMBDA_FC = float(os.environ.get("LAMBDA_FC", "0"))
R_FC_GATE = os.environ.get("R_FC_GATE", "acq").strip()
# EXP-017 A2: how many thumb-vs-finger opposition pairs r_fc averages. 1 = max best pair = exactly EXP-016
# (topk(1).mean == amax); 2 = top-2 mean recruits a 3rd finger past the seq2 thumb+index shortcut. Universal.
R_FC_TOPK = int(os.environ.get("R_FC_TOPK", "1"))
# EXP-018: label-gated contact-site reward. r_site pays actual contact (soft) at the reference fingertip site,
# weighted by the soft contact_score label, OFF on invalid (table-pen) fingers and OFF during release. Labels load
# from data/HOCAP/<SEQ>/<SEQ>_labels.npz when USE_SITE_REF=1. LAMBDA_SITE=0 (default) = exact EXP-016 no-op. Universal.
USE_SITE_REF = os.environ.get("USE_SITE_REF", "0").strip() == "1"
LAMBDA_SITE = float(os.environ.get("LAMBDA_SITE", "0"))
BETA_SITE = float(os.environ.get("BETA_SITE", "20"))
# EXP-019 STEP-0 probe (diagnostic): apply the VOC even in play (cfg.play=True) to measure the VOC-ON grasp surface
# (the user's curled/back-of-finger observation is a VOC-on, train-time phenomenon). Default 0 = normal play (VOC off).
FORCE_VOC = os.environ.get("FORCE_VOC", "0").strip() == "1"
# EXP-023 under-training test: force the VOC wrench OFF during TRAINING (independent of voc_step / the decay
# schedule), so a checkpoint can be RESUMED for pure VOC-off continuation. voc_step is env-side and resets to 0 on
# resume (gr_env __init__), which would otherwise re-ramp the full VOC; this flag zeros voc_kp/voc_kp_rot every
# update regardless. FORCE_VOC_OFF=0 (default) = unchanged. Opposite of FORCE_VOC (which forces VOC ON in play).
FORCE_VOC_OFF = os.environ.get("FORCE_VOC_OFF", "0").strip() == "1"
# EXP-020 (P5): one-sided over-curl flexion penalty weight. Penalizes finger-DoF flexion BEYOND the retargeted
# reference q_ref (+ FLEX_MARGIN), gated ON-TABLE only (not_air, exactly 0 airborne on all 3 seqs -> seq3-safe like
# r_fc's acq_gate). One-sided relu so it never re-imposes r_bc's symmetric under-curl ("fingers won't extend")
# pressure. LAMBDA_FLEX_PEN=0 (default) = exact EXP-016 no-op. Universal across sequences.
LAMBDA_FLEX_PEN = float(os.environ.get("LAMBDA_FLEX_PEN", "0"))
FLEX_MARGIN = float(os.environ.get("FLEX_MARGIN", "0.10"))   # rad of over-flexion past q_ref before the penalty bites
# FLEX_GATE_FREE (2026-06-12): gate p_flex by g_free (free-space state) instead of not_air -- penalize over-curl ONLY
# where the reference hand is parked away from the object (the chronic non-grasp curl), never during grasp formation
# (where curl amount cannot discriminate grasp quality, the P5 kill) nor airborne (g_free exactly 0 there, probe-
# verified). FLEX_GATE_FREE=0 (default) = exact not_air gate (no-op).
FLEX_GATE_FREE = float(os.environ.get("FLEX_GATE_FREE", "0"))
# EXP-021 (P3): mild phase-balanced RSI. When on, train-time RSI start-frames mix 35% frame0 / 30% acquisition
# (on-table closing/pickup, from the npz acq_gate_exp016) / 35% uniform-over-all (hold-dominated, covers seq3) instead
# of the current 35% frame0 / 65% uniform. Reward-FREE (no reward term touched). RSI_PHASE_BALANCED=0 (default) = exact
# EXP-016 sampling. Universal across sequences (per-seq acq frames from the loaded labels).
RSI_PHASE_BALANCED = os.environ.get("RSI_PHASE_BALANCED", "0").strip() == "1"
# EXP-023: object-keypoint rotation reward weight. K=6 axis keypoints (radius 0.5*object_scale, from the labels npz)
# rigidly attached to the object; r_obj_kpt = exp(-BETA_OBJ_KPT * mean_i ||p_i_world - p_i_ref_world||) rewards the
# world-space match of the keypoints between the actual and reference object pose. Because the keypoints move under
# BOTH translation and rotation, the reward couples position+rotation: it has a live gradient at 90-170 deg (where
# r_rot=exp(-5 d_rot) is ~0) and cannot be gamed by dropping position to harvest free rotation reward (the EXP-007h
# multi-scale-rot failure, seq3 20.86cm). LAMBDA_OBJ_KPT=0 (default) = exact EXP-016 no-op. Universal across sequences.
LAMBDA_OBJ_KPT = float(os.environ.get("LAMBDA_OBJ_KPT", "0"))
BETA_OBJ_KPT = float(os.environ.get("BETA_OBJ_KPT", "10"))
# EXP-024: wrist-orientation imitation reward weight. r_wristrot = exp(-BETA_WRISTROT * d_rot(hand_rot, hand_rot_ref))
# supervises the hand ROOT orientation, the only hand DoF no term ever constrained (r_imi tracks keypoint POSITIONS,
# which a rigid hand can hit at a flipped wrist). hand_rot_ref is the per-frame wrist quat recovered offline by Kabsch
# on the rigid MANO keypoints (_compute_wrist.py -> <seq>_wrist.npz). BETA=1 keeps the gradient live across the whole
# 0-180 deg range (the measured seq2 over-flip is ~129 deg, where exp(-3 d_rot) is already a dead-zone: grad ~0.003 vs
# ~0.1 at beta=1). LAMBDA_WRISTROT=0 (default) / absent npz = exact no-op. Universal across sequences.
LAMBDA_WRISTROT = float(os.environ.get("LAMBDA_WRISTROT", "0"))
BETA_WRISTROT = float(os.environ.get("BETA_WRISTROT", "1"))
# EXP-025: re-gate r_bc to ALSO fire (scaled) during the on-table acquisition (closing) window. The DoF-imitation r_bc
# is the only term pulling all fingers toward the retargeted WRAP, but it is gated by contact_gate (object moving/lifted)
# and so is ~0 while the grasp FORMS -- exactly when pinch-vs-wrap is decided -- leaving r_fc top-1 (a 2-finger pinch
# objective) as the only finger-config signal. BC_GATE_ACQ_SCALE>0 unions in SCALE*acq_gate (acq_rate*not_air, the
# closing window r_fc already uses; ~0 airborne so seq3-safe) so the wrap is supervised as the grasp closes; the SCALE
# dials the closing-window pull DOWN (e.g. 0.5) if full strength (1.0) over-supervises into a wrap-shaped mime that
# drops the object. lambda_bc and the hold-window (contact_gate) BC are unchanged. BC_GATE_ACQ_SCALE=0 (default) =
# exact contact_gate behavior (no-op). Universal across sequences.
BC_GATE_ACQ_SCALE = float(os.environ.get("BC_GATE_ACQ_SCALE", "0"))
# BC_GATE_FREE (2026-06-12): also union SCALE*g_free into the r_bc gate. Finger SHAPE is otherwise unsupervised in
# free space (r_bc contact-gated OFF, r_imi position-only) -- exactly where the chronic non-grasp curl lives (approach
# before closing / parked retreat after release). g_free is exactly 0 on airborne frames of all 3 seqs (offline probe
# run_logs/_gfree_attack_probe.py) and 0 through held windows, so the term is seq3-safe and hold-safe by construction.
# BC_GATE_FREE_SCALE=0 (default) = exact no-op. Universal across sequences.
BC_GATE_FREE_SCALE = float(os.environ.get("BC_GATE_FREE_SCALE", "0"))
# EXP-026 (2E): gate the hand-imitation weight by object-tracking success. The seq2 mime survives because ~96% of the
# optimized reward (imitation + kinematic match) is collectable WITHOUT touching the object; scaling r_imi's weight to
# lambda_imi*(floor + (1-floor)*r_pos) makes a dropped object forfeit (1-floor) of the imi pot (mime imi revenue
# 1.63 -> 0.54/step at floor=0.3) while a tracking policy keeps ~all of it. The VOC curriculum EMAs consume the RAW
# r_imi/r_pos returns, so gate signals are formula-identical. IMI_GATE_FLOOR=1.0 (default) = exact no-op.
IMI_GATE_FLOOR = float(os.environ.get("IMI_GATE_FLOOR", "1.0"))
# C1 (contact-gated imi income): swap the EXP-026 discount's gate signal from r_pos (object-position match, which VOC
# falsifies by pushing the object on-ref -> the discount was a no-op, postmortem imi_w_eff 0.88) to presence (top-2
# fingertip soft contact): a non-gripping mime forfeits (1-floor) of its imi pot everywhere it should be holding, and
# VOC cannot fake fingertip force. seq2 probe (NOT airborne-exempt; universal adoption needs seq3 airborne-hold handled).
# False (default) = use r_pos = exact EXP-026 behavior. Run C1 with IMI_GATE_FLOOR=0.6 IMI_GATE_CONTACT=1.
IMI_GATE_CONTACT = os.environ.get("IMI_GATE_CONTACT", "0").strip() == "1"
# EXP-026 (2B fallback): outcome-gate r_wristrot by object-held. held_gate=exp(-K*||obj_pos-obj_pos_ref||) pays the
# wrist correction only while the object tracks its reference (EXP-024's always-on wristrot paid the mime in full at
# 15cm object error). Value = K in m^-1 (20 -> 5cm error pays 0.37, 15cm pays 0.05). 0 (default) = ungated = EXP-024.
WRISTROT_GATE_HELD = float(os.environ.get("WRISTROT_GATE_HELD", "0"))
# EXP-026 (g_free): free-space anti-guard pair for the seq1 "object-guarding" tail (policy parks the hand at the
# placed object; kpt late ~12cm vs ref retreating). g_free = clamp((d_ref/object_scale - G_FREE_LO)/G_FREE_WIDTH, 0, 1)
# is a STATE gate on the REFERENCE fingertip<->object distance (release_gate is a RATE gate: it reads 0.00-0.15 across
# the parked post-release tail where d_ref is static at ~0.28m, which is why A2 failed). LAMBDA_IMI_FREE adds
# lambda*g_free*r_imi (boosts the live retreat pull); OBJ_KPT_FREE_FADE fades r_obj_kpt by (1 - fade*g_free) (removes
# the tail stake that out-pays retreating). g_free=0 through seq3's whole airborne hold+flip (d_ref/scale 0.24-0.34 <
# 0.65) = flip-safe by data. Defaults 0 = exact no-op. Gate constants are env vars for the pre-named seq3 approach
# contingency (G_FREE_LO=0.80 zeroes the seq3 approach fade, probe max ratio 0.765, seq1/seq2 tails stay saturated).
LAMBDA_IMI_FREE = float(os.environ.get("LAMBDA_IMI_FREE", "0"))
OBJ_KPT_FREE_FADE = float(os.environ.get("OBJ_KPT_FREE_FADE", "0"))
G_FREE_LO = float(os.environ.get("G_FREE_LO", "0.65"))
G_FREE_WIDTH = float(os.environ.get("G_FREE_WIDTH", "0.25"))
# EXP-027 (card C): which offline-retargeted DoF reference _load_dof_ref reads. "legacy" (default) = <seq>_dof.npz
# (bit-identical to all prior runs); "v2" = <seq>_dof_v2.npz, the object-aware re-retarget whose MANO targets were
# projected out of the object mesh (surface + 3mm clearance) before IK -- swaps BOTH the r_bc wrap target and the
# DoF-RSI reset poses (single semantic switch: "retarget is object-aware"). Universal across sequences.
DOF_REF_VARIANT = os.environ.get("DOF_REF_VARIANT", "legacy")
# EXP-029 (I1, contact-gated VOC assist). D1 diagnosis (2026-06-11 investigation): during VOC-on -- exactly the
# epochs when the mime-vs-hold basin is decided -- the VOC wrench drives the object to the reference REGARDLESS of
# the hand, so a no-touch mime collects the full object-reward pot (lambda_obj~2 + obj_kpt~1 + grasp~1) for free,
# and every object-keyed price (2E r_pos gate, wristrot held_gate) is held open by VOC's faked signal. Gating the
# ASSIST itself by policy contact makes object revenue reachable only through touching from epoch 0, and shrinks
# the cliff handoff to "assisted contact-tracking -> unassisted contact-tracking". assist_gate = clamp(floor +
# (1-floor)*presence/tau, 0, 1) per env; presence = top-2 soft contact (same transform as r_contact). floor keeps
# a weak assist for non-contact states (seq3 mid-air re-acquisition; early exploration). 0 (default) = ungated.
VOC_CONTACT_GATE = float(os.environ.get("VOC_CONTACT_GATE", "0"))    # 0=off; 1=on
VOC_CONTACT_FLOOR = float(os.environ.get("VOC_CONTACT_FLOOR", "0.2"))
VOC_CONTACT_TAU = float(os.environ.get("VOC_CONTACT_TAU", "0.5"))
# EXP-029b (contact-conditioned object perturbation, H2S2R): with prob OBJ_PERTURB_PROB per step per env, apply a
# random-direction force of OBJ_PERTURB_SCALE x m x g to the object, ONLY in envs whose hand is in contact --
# destabilizes formed grasps so the policy widens a knife-edge hold into a robust one (seq3 ckpt-bimodality), and
# never shoves a free object off-reference (the policy has no agency there). Deployed as a warm-resume robustifier
# on an already-holding ckpt (fresh-run deployment would tax the hold basin while mime income stays untouched).
# Applied in BOTH VOC branches (the FORCE_VOC_OFF resume is the intended regime). 0 (default) = off = bit-identical.
OBJ_PERTURB_SCALE = float(os.environ.get("OBJ_PERTURB_SCALE", "0"))  # x (m*g) force magnitude
OBJ_PERTURB_PROB = float(os.environ.get("OBJ_PERTURB_PROB", "0.025"))
# Investigation 2026-06-11 (convention audit P2): seq2's binding VOC gate misses the gradual-withdrawal threshold
# by 0.054 (s_imi 0.696 vs 0.75) -> the designed DexMachina-style gated decay NEVER executes on seq2/seq3; they
# only ever experience the forced cliff. Env-var override to test "let the gate actually open" (e.g. 0.65).
VOC_SIGMA_IMI = float(os.environ.get("VOC_SIGMA_IMI", "0.75"))


@configclass
class GrEnvCfg(DirectRLEnvCfg):
    play = False
    asymmetric_obs = False
    
    # Matches compute_full_observations(): 2*num_hand_dof(=22) + 168 = 212 base; EXP-014 ablation appends 15
    # (object-frame fingertip offset) and/or 15 (object-frame contact-force vector) per OBS_* toggle.
    observation_space = 212 + (15 if OBS_FT_LOCAL else 0) + (15 if OBS_FORCE_VEC else 0)
    # EXP-014 ablation toggles (read by compute_full_observations); see OBS_FT_LOCAL/OBS_FORCE_VEC above.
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
    lambda_imi = 2.0      # EXP-005: 3->2 (reduce free-space-imitation dominance; hand tracking already solid)
    # EXP-006a C1: object reward = w_obj_pos*r_pos + (1-w_obj_pos)*exp(-beta_rot*d_rot) (additive convex sum,
    # REPLACES the product r_pos*exp(-beta_rot*d_rot)). Range stays (0,1] so lambda_obj is unchanged. Rationale:
    # DeepMimic-style additive term separation + our seq2 tfevents (the product zeroed the learnable POSITION
    # gradient when the VOC rotation torque is 22x saturated and 127deg is physically unreachable). w=0.6:
    # position-leaning to keep seq2's object-position incentive, yet enough rotation weight to protect seq1's
    # graded rotation (rot-gradient ~47% of product at w=0.6 vs ~29% at w=0.75). Single universal knob: lower if
    # seq1 obj_rot regresses, raise if seq2 obj_pos won't drop.
    w_obj_pos = 0.6

    # EXP-006b-1: frame-0 anchor RSI mix. Training RSI samples a random start frame, but play always starts at
    # frame 0 -> the frame-0 approach-and-grasp (exactly what play evaluates) is under-trained (train/play mismatch).
    # Force this Bernoulli fraction of training resets to start at frame 0. Universal (same for all sequences); the
    # VOC fuse makes late-training frame-0 episodes run VOC-off = the play regime.
    rsi_frame0_prob = 0.35

    # EXP-006c: offline-retargeted finger-DoF reference (see USE_DOF_REF/RENDER_GATE_FRAME above). DoF-RSI
    # resets fingers to the retargeted pose for the sampled frame; render_gate_frame is play-only (no training effect).
    use_dof_ref = USE_DOF_REF
    render_gate_frame = RENDER_GATE_FRAME
    # EXP-006c B2: r_bc = exp(-beta_bc * mean|（q - q_ref)/(upper-lower)|) on the retargeted DoF reference. Gentle
    # (beta_bc small) and weak (lambda_bc small) because the retarget is a non-collision-aware kinematic prior.
    beta_bc = 4.0
    lambda_bc = LAMBDA_BC
    # EXP-006d-1 finding: zeroing BC on the coupled J0 (actuated-only) made r_bc sharper on the 18 controllable joints,
    # over-enforcing retarget JOINT angles under the policy's (different) wrist -> seq1 hand-keypoint tracking regressed
    # 3.2->5.5cm. Default OFF = BC over all 22 DoF (the proven 006c-2 behaviour: seq1 kpt 3.24cm + seq3 solved).
    bc_actuated_only = False

    # EXP-006d D: in-constraint NaN/blowup guard (yaml is frozen, so the guard lives in our code). Reference-relative
    # early-termination of diverging envs so one blown-up env cannot poison the shared PPO sigma (the seq2 std-NaN
    # crash). Failure-level thresholds (ref |obj_angvel| max ~10.4 rad/s; healthy obj tracking error <1cm) so a
    # healthy seq1/seq3 rollout never triggers. Universal (same constants for all sequences).
    et_obj_pos = 0.4        # m; ||obj_pos - obj_pos_ref|| above this = object lost/diverged
    et_obj_angvel = 40.0    # rad/s; ~4x max reference angular speed = runaway free-object spin

    # EXP-005 object-local grasp reward (REPLACES world-frame r_rel): match the fingertip offset in the
    # object's own body frame so the hand grasps the correct point on the ACTUAL (possibly mis-rotated)
    # object, not the reference "ghost" pose. Computed eagerly (quat) then passed to compute_rewards.
    beta_grasp = 20.0
    lambda_grasp = 1.0    # EXP-005: raised vs old r_rel 0.2 (grasp is now a primary signal, ref: DexMachina contact>>imi)
    # EXP-005 motion/lift-gated soft contact-PRESENCE reward (label-free; force as presence, not magnitude).
    # Gate is exogenous (object motion/lift) so it gives gradient before the policy grasps (ManipTrans-style).
    lambda_contact = 0.5
    contact_force_dead = 0.05   # N; below this = noise floor, no presence
    contact_force_scale = 0.4   # N; soft = 1 - exp(-(cf-dead)/scale); keeps gradient over observed 0.3-0.6N grasps
    contact_force_cap = 1.0     # N; clamp so the term cannot be inflated by pressing harder
    contact_gate_linvel = 0.02  # m/s ref object linear speed -> manipulation phase
    contact_gate_angvel = 0.2   # rad/s ref object angular speed
    contact_gate_lift = 0.02    # m above frame-0 z -> object airborne, must be held

    # EXP-015: release-aware fingertip-imitation boost. The contact/BC demand already relaxes once the object is placed
    # (gate->0), but NOTHING positively rewards OPENING the hand, so the policy keeps gripping (obj-via-grip local
    # optimum) -> seq1 hand-keypoint regression. release_gate = clamp(mean_f(d_ref_next - d_ref_now)/release_eps, 0, 1)
    # fires ONLY when the reference fingertips retreat from the object (place/release); r_release = release_gate *
    # exp(-beta_release * fingertip_kpt_err) pays the hand to track the OPENING reference. No-op where there is no
    # release (seq3 airborne -> gate ~0). Reward-only; lambda_release=0 reproduces 006d/ft_local. Universal (per-seq ref).
    release_eps = 0.005        # m/step ref fingertip<->object separation rate that saturates the gate
    beta_release = 20.0        # sharpness (= beta_grasp / beta_imi_high)
    lambda_release = LAMBDA_RELEASE

    # EXP-016: acquisition-gated force-closure reward (reward-only; reuses release_eps + the EXP-011 force-closure
    # geometry). r_fc = lambda_fc * acq_gate * max_pair(opp * pair_contact). acq_gate = closing-rate (sign-flip of
    # release_gate) * not-airborne, so r_fc rewards opposing-axis (thumb vs finger) contact ONLY during the on-table
    # closing/pickup window and is ~0 during seq3's airborne plate-hold (the EXP-011 r_fc seq3 breaker). lambda_fc=0
    # reproduces ft_local; r_fc_gate="motion" reproduces EXP-011 (gate-isolation control). Universal (per-seq ref).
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
    voc_kp_rot = 0.5            # N*m/rad; EXP-005: reverted 1.5->0.5 (EXP-004 boost spun up free object -> NaN crash)
    voc_torque_clip = 0.1       # N*m; EXP-005: reverted 0.25->0.1
    voc_obj_mass = 0.1          # for translation critical damping kd = 2*sqrt(m*kp)
    voc_obj_inertia = 5.0e-4    # rough; for rotation critical damping kd_rot = 2*sqrt(I*kp_rot)
    voc_ema_alpha = 0.005       # raw [0,1] reward EMA smoothing (gate signals + logging)
    # EXP-005 reward-gated auto-curriculum (DexMachina Algorithm 1 spirit). Hold full during warmup; then
    # every voc_check_interval env-steps, if ALL gate EMAs clear their thresholds, decay kp/kp_rot by
    # voc_decay_ratio (snap to 0 below 1%); a forced linear ramp over [fuse_start, fuse_end] guarantees
    # VOC=0 even if the gate never opens. s_obj (pos*rot product) and s_contact are NOT gated (both stay
    # low for seq2 -> deadlock); gate on hand-imitation, object-local grasp, and object POSITION only.
    voc_warmup_frac = 0.20
    voc_decay_ratio = 0.80      # kp,kp_rot *= ratio per gated check (DexMachina CLI default 0.8)
    voc_check_interval = 320    # env-steps between gated decays (~40 epochs; matches DexMachina refractory)
    voc_sigma_imi = VOC_SIGMA_IMI  # gate: hand-imitation EMA (default 0.75; env-var override, see module scope)
    voc_sigma_grasp = 0.30      # gate: object-local grasp EMA
    voc_sigma_obj_pos = 0.30    # gate: object POSITION EMA (not the pos*rot product)
    voc_fuse_start = 0.70       # forced linear ramp start (progress fraction)
    voc_fuse_end = 0.80         # VOC=0 from here (submission ckpt window); ~ DexMachina zero_epoch 0.8
    voc_decay_total_steps = 40000  # = horizon_length(8) * max_epochs(5000); MUST match yaml
    # EXP-006a C2: plateau guard + post-decay re-proof for the reward-gated decay (DexMachina deque-clear +
    # gradient-plateau analog, ported to our EMA curriculum). A decay fires only when the gate margin has
    # PLATEAUED (mean |step-change| over the last voc_grad_deque_len checks <= voc_grad_threshold), so the VOC
    # cannot decay itself while still inflating its own gate signal (seq3's 14-consecutive runaway). Plateau uses
    # mean(|diff|), NOT gradient.mean() (which a rise-then-fall oscillation averages to ~0 -> false plateau).
    # Threshold from EMA smoothness (alpha 0.005), not fit to a sequence; the forced fuse ramp is the backstop so
    # a conservative value cannot deadlock.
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
