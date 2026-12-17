# Dexterous Hand-Object Manipulation with RL

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

A Shadow Hand policy trained with PPO to grasp and move objects in physics simulation, following recorded human hand-object motion.
Final project for DATA403 Reinforcement Learning, Korea University.

## Results

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1.gif" width="270" alt="seq1 result"> | <img src="assets/seq2.gif" width="270" alt="seq2 result"> | <img src="assets/seq3.gif" width="270" alt="seq3 result"> |

| Mean error | seq1 | seq2 | seq3 |
|---|:---:|:---:|:---:|
| Object position | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| Hand keypoints | 2.73 cm | 2.88 cm | 2.14 cm |

Each sequence has its own policy, trained with the same reward, network, and hyperparameters.

<details>
<summary><b>Target videos</b></summary>
<br>

Top: target motion. Bottom: trained policy.

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1_compare.gif" width="270" alt="seq1 target and ours"> | <img src="assets/seq2_compare.gif" width="270" alt="seq2 target and ours"> | <img src="assets/seq3_compare.gif" width="270" alt="seq3 target and ours"> |

</details>

## Method

In parts of the recorded motion the hand passes through the object or floats without touching it, so copying the hand motion alone rarely produces a grasp.

- **Observation:** Fingertip positions are given in the object's frame, so the policy can tell where each fingertip is on the object.
- **Reward:** Hand and object tracking rewards, plus a force-closure reward that is active only while the hand is closing on the object. It encourages the thumb and another finger to press from opposite sides.
- **Curriculum:** Early in training an assist force pulls the object toward its target, then decays to zero. The results above are measured without it.

The base environment, PPO configuration, and data were provided by the course. I designed the observation, reward, reset and termination conditions, and curriculum.

## Usage

Requires an environment with [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) installed. Training takes about 3.5 hours per sequence on an RTX 5060 Ti 16GB.

```bash
python -m pip install -e source/gr

# Use the same settings for training and evaluation.
export SEQ=sequence1   # sequence1 | sequence2 | sequence3
export USE_DOF_REF=1 LAMBDA_BC=0.3 OBS_FT_LOCAL=1 OBS_FORCE_VEC=0 LAMBDA_FC=1.0 R_FC_GATE=acq

# Train
python scripts/rl_games/train.py --task Gr_shadow_train --num_envs 1024 --headless --seed 7 --max_iterations 10000

# Evaluate and record a video (video_length: seq1 250, seq2 660, seq3 510)
python scripts/rl_games/play.py --task Gr_shadow_play --num_envs 1 --headless --video --video_length 250 --checkpoint <checkpoint.pth>
```

The reward and observation are in [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py), and the settings are in [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py).

## Limitations

- **seq3 rotation:** The policy lifts and carries the object but does not reproduce the forward flip (rotation error 98°).
- **seq3 seed dependence:** With the same configuration, one of two training seeds lifted the object.
- **seq2 grasp:** The policy holds the object mainly with the thumb and middle finger, instead of wrapping four fingers around it as in the target.

## References

- Base code: [DATA403 final project template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- Target videos: provided by the course
- Data: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0)
- Assist-force curriculum: [DexMachina](https://project-dexmachina.github.io)
