# Dexterous Hand-Object Manipulation with RL

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

로봇 손(Shadow Hand)이 사람의 동작 데이터(레퍼런스)를 따라 물체를 직접 잡고 움직이도록, Isaac Lab 시뮬레이션에서 PPO로 정책을 학습한 프로젝트입니다.
고려대학교 DATA403 강화학습 수업의 파이널 프로젝트로 진행했습니다.

## 결과

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1.gif" width="270" alt="seq1 result"> | <img src="assets/seq2.gif" width="270" alt="seq2 result"> | <img src="assets/seq3.gif" width="270" alt="seq3 result"> |

| 레퍼런스와의 평균 오차 | seq1 | seq2 | seq3 |
|---|:---:|:---:|:---:|
| 물체 위치 | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| 손 keypoint | 2.73 cm | 2.88 cm | 2.14 cm |

정책은 시퀀스마다 따로 학습하되, 보상 · 네트워크 · 하이퍼파라미터는 세 시퀀스에 똑같이 적용했습니다.

<details>
<summary><b>목표 영상</b></summary>
<br>

위는 사람이 물체를 조작하는 원본 영상이고, 아래는 같은 동작을 Shadow Hand로 보여 주는 목표 영상입니다.

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1_target.gif" width="270" alt="seq1 human and target"> | <img src="assets/seq2_target.gif" width="270" alt="seq2 human and target"> | <img src="assets/seq3_target.gif" width="270" alt="seq3 human and target"> |

</details>

## 핵심 Challenge

- **물리적으로 맞지 않는 레퍼런스:** 손가락이 물체 안에 있거나 물체에 닿지 않고 떠 있는 구간이 있어, 그대로 따라 하면 물체를 움직이기 어려움
- **Reward hacking:** 레퍼런스의 손동작만 흉내 내도 보상을 꽤 받아서, 정책이 물체를 잡지 않고 빈손으로 따라만 함
- **하나의 설정으로 세 동작 학습:** 한 시퀀스를 고치려다가 다른 시퀀스가 무너지는 현상이 자주 일어남

## 핵심 설계

### 관측값

- 로봇 손과 물체의 상태, 레퍼런스와의 오차, 손끝 접촉 힘, 동작의 진행 시점
- **물체 기준 손끝 위치:** 손끝과 물체의 상대적인 위치를 정책에 알려 줌

### 보상

```math
r = 2.0\,r_{obj} + 2.0\,r_{hand} + 1.0\,r_{tip} + 1.0\,r_{fc} + 0.5\,r_{contact} + 0.3\,r_{pose} - p
```

<br>

| 항 | 식 | 역할 |
|---|---|---|
| **물체 추종** | $`r_{obj} = 0.6\,e^{-20 d_{pos}} + 0.4\,e^{-5 d_{rot}}`$ | 물체의 위치와 회전을 레퍼런스에 맞춤 |
| **손 추종** | $`r_{hand} = \frac{1}{21}\sum_k \left(0.7\,e^{-5 d_k} + 0.3\,e^{-20 d_k}\right)`$ | 손 keypoint 21개를 맞춤. 완만한 항과 가파른 항을 더한 **multi-scale** 보상 |
| **손끝 위치** | $`r_{tip} = \frac{1}{5}\sum_f e^{-20 d_f}`$ | 물체를 기준으로 본 손끝 위치를 레퍼런스에 맞춤. 물체를 두고 손만 따라 움직이면 보상이 줄어듦 |
| **Force-closure** | $`r_{fc} = g_{close}\,\max_j\, o_j \sqrt{c_{thumb}\,c_j}`$ | 엄지와 다른 손가락이 물체를 양쪽에서 마주 잡게 함 |
| **접촉** | $`r_{contact} = g_{move}\,\bar{c}_{top2}`$ | 물체를 옮기는 동안 손끝이 물체에 닿아 있게 함 |
| **손가락 자세** | $`r_{pose} = g_{move}\,e^{-4 \bar{d}_q}`$ | 사람 손동작을 변환한 Shadow Hand 관절 각도를 약하게 따름 |
| **페널티** | $`p = 0.004\,\lVert a \rVert^2 + 0.001\,\lVert \dot{q} \rVert^2`$ | 지나치게 큰 행동과 빠른 관절 움직임을 줄임 |

- $`d`$: 레퍼런스와의 오차 (위치 m, 회전 rad). $`d_f`$는 물체 기준 손끝 위치의 오차, $`\bar{d}_q`$는 관절 범위로 나눈 평균 각도 오차
- $`c`$: 손끝의 접촉 정도 (0–1). $`\bar{c}_{top2}`$는 가장 잘 닿은 두 손가락의 평균
- $`o_j`$: 엄지와 손가락 $`j`$가 레퍼런스만큼 벌어져 마주 보는 정도 (0–1)
- $`g_{close}`$: 레퍼런스의 손이 책상 위의 물체를 잡으러 다가가는 구간에서만 켜짐
- $`g_{move}`$: 레퍼런스의 물체가 움직이거나 들려 있는 구간에서만 켜짐

### 학습 전략

- **RSI (Reference State Initialization):** 에피소드를 레퍼런스의 무작위 프레임에서 시작해 동작의 뒷부분도 일찍 경험하게 함. 35%는 평가처럼 첫 프레임에서 시작
- **VOC (Virtual Object Controller):** 학습 초반에 물체를 레퍼런스로 당겨 주는 보조력. 점차 줄여 10,000 epoch 중 4,000 epoch부터는 사용하지 않음
- **조기 종료:** 물체가 레퍼런스에서 40 cm 넘게 벗어나거나 비정상적으로 빠르게 회전하면 에피소드를 끝냄

위 결과는 모두 VOC 없이 첫 프레임부터 실행해 측정했습니다.

자세한 구현은 [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py), 가중치와 설정값은 [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py)를 참고해 주세요.

## Contribution & Limitations

**Contribution**

- 수업에서 제공받은 기본 환경 코드, PPO 설정, 데이터를 바탕으로 관측값, 보상, 학습 전략, 종료 조건을 직접 설계했습니다.
- 시퀀스별 튜닝 없이 같은 설정으로 학습한 정책이 세 시퀀스 모두에서 물체를 잡고 옮겼으며, 평균 위치 오차는 0.53–0.65 cm였습니다.

**Limitations**

- **seq3 회전:** 정책이 물체를 들어 옮기지만, 앞으로 뒤집는 동작은 재현하지 못했습니다(평균 회전 오차 98°).
- **seq3 seed 의존성:** 같은 설정을 서로 다른 seed 2개로 학습했을 때, 그중 1개의 정책만 물체를 들었습니다.
- **seq2 잡는 방식:** 로봇 손이 목표 영상처럼 네 손가락으로 물체를 감싸지 않고, 주로 엄지와 중지로 잡습니다.

## 실행법

[Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)이 설치된 환경이 필요합니다. 시퀀스 하나를 학습하는 데 RTX 5060 Ti 16GB 기준으로 약 3.5시간이 걸립니다.

```bash
python -m pip install -e source/gr

# 학습과 평가에 같은 설정을 사용합니다.
export SEQ=sequence1   # sequence1 | sequence2 | sequence3
export USE_DOF_REF=1 LAMBDA_BC=0.3 OBS_FT_LOCAL=1 OBS_FORCE_VEC=0 LAMBDA_FC=1.0 R_FC_GATE=acq

# 학습
python scripts/rl_games/train.py --task Gr_shadow_train --num_envs 1024 --headless --seed 7 --max_iterations 10000

# 평가 및 영상 저장 (video_length: seq1 250, seq2 660, seq3 510)
python scripts/rl_games/play.py --task Gr_shadow_play --num_envs 1 --headless --video --video_length 250 --checkpoint <checkpoint.pth>
```

## 참고자료

- 기본 코드: [DATA403 파이널 프로젝트 template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- 목표 영상: 수업 제공 자료
- 데이터와 사람 영상: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, 영상은 잘라서 사용)
- RSI: [DeepMimic](https://arxiv.org/abs/1804.02717)
- VOC: [DexMachina](https://project-dexmachina.github.io)
