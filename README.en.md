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

- **The policy has to discover how to grasp.** The object moves only when the hand touches it. However, the policy can earn much of the reward just by imitating the reference hand motion, which invites reward hacking: it follows the motion empty-handed without grasping the object.
- **The reference motion is not physically valid.** In parts of the reference, the fingers are inside the object or hover without touching it, so copying the motion as is rarely moves the object.
- **One configuration has to learn all three motions.** The objects and motions differ, but the reward cannot be designed separately for each sequence, so fixing one sequence often broke another.

## Method

- **Observation:** Fingertip positions are given in the object's frame, so the policy knows where each fingertip is relative to the object.
- **Reward:** A force-closure reward is added to the rewards for tracking the reference hand and object. It is active only while the reference hand is grasping the object, and it encourages the thumb and another finger to hold the object from opposite sides.
- **Curriculum:** Early in training, an assist force pulls the object toward its reference position. It decays to zero as training proceeds, and all results above are measured without it.

The base environment, PPO configuration, and data were provided by the course. I designed the observation, reward, reset and termination conditions, and curriculum.
See [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py) for the implementation and [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py) for the weights and settings.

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

## Limitations

- **seq3 rotation:** The policy lifts and carries the object but does not reproduce the forward flip (mean rotation error 98°).
- **seq3 seed dependence:** Of two policies trained with the same configuration and different seeds, only one lifted the object.
- **seq2 grasp:** The policy holds the object mainly with the thumb and middle finger, instead of wrapping four fingers around it as in the target video.

## References

- Base code: [DATA403 final project template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- Target videos: provided by the course
- Data and human videos: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, videos cropped)
- Assist-force curriculum: [DexMachina](https://project-dexmachina.github.io)
