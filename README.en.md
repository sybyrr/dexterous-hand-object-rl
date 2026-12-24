# Dexterous Hand-Object Manipulation with RL

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

This project trains PPO policies for a robot hand (Shadow Hand) to grasp and move objects in Isaac Lab simulation by following recorded human motion (the reference).
It was the final project for DATA403 Reinforcement Learning at Korea University.

## Results

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1.gif" width="270" alt="seq1 result"> | <img src="assets/seq2.gif" width="270" alt="seq2 result"> | <img src="assets/seq3.gif" width="270" alt="seq3 result"> |

| Mean error vs. reference | seq1 | seq2 | seq3 |
|---|:---:|:---:|:---:|
| Object position | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| Hand keypoints | 2.73 cm | 2.88 cm | 2.14 cm |

Each sequence has its own policy, but the reward, network, and hyperparameters are identical for all three.

<details>
<summary><b>Target videos</b></summary>
<br>

Top: original video of a person handling the object. Bottom: target video showing the same motion on the Shadow Hand.

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1_target.gif" width="270" alt="seq1 human and target"> | <img src="assets/seq2_target.gif" width="270" alt="seq2 human and target"> | <img src="assets/seq3_target.gif" width="270" alt="seq3 human and target"> |

</details>

## Key Challenges

- **Physically invalid reference:** In parts of the reference, the fingers are inside the object or hover without touching it, so copying it rarely moves the object
- **Reward hacking:** Imitating the reference hand motion alone earns much of the reward, so the policy follows it empty-handed without grasping the object
- **One configuration for three motions:** Fixing one sequence often broke another

## Method

### Observation

- States of the robot hand and the object, errors to the reference, fingertip contact forces, and progress through the motion
- **Fingertip positions in the object's frame:** where each fingertip is relative to the object

### Reward

```math
r = 2.0\,r_{obj} + 2.0\,r_{hand} + 1.0\,r_{tip} + 1.0\,r_{fc} + 0.5\,r_{contact} + 0.3\,r_{pose} - p
```

<br>

| Term | Formula | Role |
|---|---|---|
| **Object tracking** | $`r_{obj} = 0.6\,e^{-20 d_{pos}} + 0.4\,e^{-5 d_{rot}}`$ | Matches the object's position and rotation to the reference |
| **Hand tracking** | $`r_{hand} = \frac{1}{21}\sum_k \left(0.7\,e^{-5 d_k} + 0.3\,e^{-20 d_k}\right)`$ | Matches 21 hand keypoints. A **multi-scale** reward that adds a wide and a narrow term |
| **Fingertip placement** | $`r_{tip} = \frac{1}{5}\sum_f e^{-20 d_f}`$ | Matches each fingertip's position relative to the object to the reference. The reward drops if the hand moves on without the object |
| **Force closure** | $`r_{fc} = g_{close}\,\max_j\, o_j \sqrt{c_{thumb}\,c_j}`$ | Makes the thumb and another finger hold the object from opposite sides |
| **Contact** | $`r_{contact} = g_{move}\,\bar{c}_{top2}`$ | Keeps the fingertips in contact with the object while it is being moved |
| **Finger pose** | $`r_{pose} = g_{move}\,e^{-4 \bar{d}_q}`$ | Weakly follows the human hand motion converted to Shadow Hand joint angles |
| **Penalty** | $`p = 0.004\,\lVert a \rVert^2 + 0.001\,\lVert \dot{q} \rVert^2`$ | Discourages large actions and fast joint motion |

- $`d`$: error to the reference (position in m, rotation in rad). $`d_f`$ is the fingertip position error in the object's frame, and $`\bar{d}_q`$ is the mean joint-angle error divided by the joint range
- $`c`$: contact level of a fingertip (0–1). $`\bar{c}_{top2}`$ is the mean of the two highest
- $`o_j`$: how closely the thumb and finger $`j`$ match the opposing span of the reference (0–1)
- $`g_{close}`$: on only while the reference hand closes in on the object on the table
- $`g_{move}`$: on only while the reference object is moving or lifted

### Training strategy

- **RSI (Reference State Initialization):** Episodes start at random frames of the reference, so the policy sees later parts of the motion early on. 35% start at the first frame, as in evaluation
- **VOC (Virtual Object Controller):** An assist force that pulls the object toward the reference early in training. It is gradually reduced and is off from epoch 4,000 of 10,000
- **Early termination:** An episode ends when the object is more than 40 cm from the reference or spins abnormally fast

All results above are measured from the first frame without VOC.

See [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py) for the implementation and [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py) for the weights and settings.

## Contributions & Limitations

**Contributions**

- Designed the observation, reward, training strategy, and termination conditions on top of the base environment, PPO configuration, and data provided by the course.
- Without per-sequence tuning, policies trained with one configuration grasped and moved the object in all three sequences, with a mean position error of 0.53–0.65 cm.

**Limitations**

- **seq3 rotation:** The policy lifts and carries the object but does not reproduce the forward flip (mean rotation error 98°).
- **seq3 seed dependence:** Of two policies trained with the same configuration and different seeds, only one lifted the object.
- **seq2 grasp:** The policy holds the object mainly with the thumb and middle finger, instead of wrapping four fingers around it as in the target video.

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

## References

- Base code: [DATA403 final project template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- Target videos: provided by the course
- Data and human videos: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, videos cropped)
- RSI: [DeepMimic](https://arxiv.org/abs/1804.02717)
- VOC: [DexMachina](https://project-dexmachina.github.io)
