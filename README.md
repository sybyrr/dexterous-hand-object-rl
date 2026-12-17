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

- **물체를 잡는 법을 정책이 스스로 찾아야 합니다.** 물체는 손이 닿아야만 움직입니다. 그런데 정책이 레퍼런스의 손동작만 흉내 내도 꽤 많은 보상을 받을 수 있어서, 물체를 잡지 않고 빈손으로 따라만 하는 reward hacking이 일어나기 쉽습니다.
- **따라 할 동작이 물리적으로 맞지 않습니다.** 레퍼런스 데이터에는 손가락이 물체 안에 있거나 물체에 닿지 않고 떠 있는 구간이 있어서, 그대로 따라 해서는 물체를 움직이기 어렵습니다.
- **하나의 설정으로 세 동작을 모두 학습해야 합니다.** 시퀀스마다 물체와 동작이 다르지만 보상을 따로 설계할 수 없어서, 하나의 시퀀스를 고치려다가 다른 시퀀스가 무너지는 현상이 자주 일어났습니다.

## 핵심 설계

- **관측값**
  - **기본 정보:** 로봇 손과 물체의 상태, 레퍼런스와의 오차, 손끝 접촉 힘, 동작의 진행 시점을 넣었습니다.
  - **물체 기준 손끝 위치:** 정책이 손끝과 물체의 상대적인 위치를 알 수 있게 했습니다.
- **보상** (괄호 안은 가중치)
  - **물체 추종 (2.0):** 물체의 위치와 회전을 레퍼런스에 맞춥니다.
  - **손 추종 (2.0):** 손 keypoint 21개를 레퍼런스에 맞춥니다. 완만한 지수 함수와 가파른 지수 함수를 더한 multi-scale 보상이라, 오차가 클 때도 학습 신호가 남고 오차가 작을 때는 더 정밀하게 맞춥니다.
  - **손끝 위치 (1.0):** 손끝이 물체의 어느 지점에 있어야 하는지를 물체 기준으로 맞춥니다.
  - **Force-closure (1.0):** 레퍼런스의 손이 물체를 잡는 구간에만 켜지고, 엄지와 다른 손가락이 물체를 양쪽에서 마주 잡도록 유도합니다.
  - **접촉 (0.5):** 물체가 움직이거나 들려 있어야 하는 구간에서 손끝이 물체에 닿게 합니다.
  - **손가락 자세 (0.3):** 같은 구간에서, 사람 손동작을 Shadow Hand 관절 각도로 변환한 자세를 약하게 따르게 합니다.
  - **페널티:** 지나치게 큰 행동과 빠른 관절 움직임을 조금 줄입니다.
- **학습 전략**
  - **RSI (Reference State Initialization):** 에피소드를 레퍼런스의 무작위 프레임에서 시작해, 정책이 동작의 뒷부분도 학습 초반부터 경험하게 했습니다. 평가와 같은 조건도 충분히 학습하도록, 에피소드의 35%는 첫 프레임에서 시작합니다.
  - **VOC (Virtual Object Controller):** 학습 초반에는 보조력으로 물체를 레퍼런스 위치로 당겨 주고, 이 힘을 점차 줄이는 커리큘럼입니다. 전체 10,000 epoch 중 4,000 epoch부터는 VOC 없이 학습합니다.

위 결과는 모두 VOC 없이 첫 프레임부터 실행해 측정했습니다.

기본 환경 코드, PPO 설정, 데이터는 수업에서 제공받았고, 관측값 · 보상 · 학습 전략 · 종료 조건은 직접 설계했습니다.
자세한 구현은 [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py), 가중치와 설정값은 [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py)를 참고해 주세요.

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

## 한계점

- **seq3 회전:** 정책이 물체를 들어 옮기지만, 앞으로 뒤집는 동작은 재현하지 못했습니다(평균 회전 오차 98°).
- **seq3 seed 의존성:** 같은 설정을 서로 다른 seed 2개로 학습했을 때, 그중 1개의 정책만 물체를 들었습니다.
- **seq2 잡는 방식:** 로봇 손이 목표 영상처럼 네 손가락으로 물체를 감싸지 않고, 주로 엄지와 중지로 잡습니다.

## 참고자료

- 기본 코드: [DATA403 파이널 프로젝트 template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- 목표 영상: 수업 제공 자료
- 데이터와 사람 영상: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, 영상은 잘라서 사용)
- RSI: [DeepMimic](https://arxiv.org/abs/1804.02717)
- VOC: [DexMachina](https://project-dexmachina.github.io)
