# Dexterous Hand-Object Manipulation with RL

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

사람이 물체를 다루는 동작 데이터를 따라, 로봇 손(Shadow Hand)이 물리 시뮬레이션에서 물체를 직접 쥐고 움직이도록 PPO로 학습했습니다.
고려대학교 DATA403 강화학습 최종 프로젝트입니다.

## 결과

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1.gif" width="270" alt="seq1 result"> | <img src="assets/seq2.gif" width="270" alt="seq2 result"> | <img src="assets/seq3.gif" width="270" alt="seq3 result"> |

| 평균 오차 | seq1 | seq2 | seq3 |
|---|:---:|:---:|:---:|
| 물체 위치 | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| 손 keypoint | 2.73 cm | 2.88 cm | 2.14 cm |

시퀀스마다 정책을 따로 학습하되, 보상 · 네트워크 · 하이퍼파라미터는 모두 같습니다.

<details>
<summary><b>목표 영상</b></summary>
<br>

위는 목표 동작, 아래는 학습한 정책입니다.

| seq1 | seq2 | seq3 |
|:---:|:---:|:---:|
| <img src="assets/seq1_compare.gif" width="270" alt="seq1 target and ours"> | <img src="assets/seq2_compare.gif" width="270" alt="seq2 target and ours"> | <img src="assets/seq3_compare.gif" width="270" alt="seq3 target and ours"> |

</details>

## 핵심 설계

원본 동작 데이터에는 손이 물체를 뚫거나 물체에 닿지 않고 떠 있는 구간이 있어서, 손동작만 그대로 따라 해서는 물체를 쥐기 어렵습니다.

- **관측:** 물체를 기준으로 본 손끝 위치를 넣어, 손끝이 물체의 어디에 있는지 알 수 있게 했습니다.
- **보상:** 손과 물체의 추종 보상에, 물체를 잡는 순간에만 켜지는 force-closure 보상을 더했습니다. 엄지와 다른 손가락이 물체를 마주 누르도록 합니다.
- **커리큘럼:** 학습 초반에는 보조력이 물체를 목표 쪽으로 당겨 주고, 이후 0까지 줄어듭니다. 위 결과는 보조력 없이 측정했습니다.

환경의 기본 코드, PPO 설정, 데이터는 수업에서 제공받았고, 관측 · 보상 · 초기화와 종료 조건 · 커리큘럼을 직접 설계했습니다.

## 실행법

[Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)을 설치한 환경에서 실행합니다. 학습은 RTX 5060 Ti 16GB에서 시퀀스당 약 3.5시간 걸립니다.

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

보상과 관측은 [`gr_env.py`](source/gr/gr/tasks/direct/gr/gr_env.py), 설정은 [`gr_env_cfg.py`](source/gr/gr/tasks/direct/gr/gr_env_cfg.py)에 있습니다.

## 한계점

- **seq3 회전:** 물체를 들어 옮기지만, 앞으로 뒤집는 동작은 재현하지 못했습니다(회전 오차 98°).
- **seq3 seed 의존성:** 같은 설정으로 seed 2개를 학습했을 때 1개만 물체를 들었습니다.
- **seq2 잡는 방식:** 목표처럼 네 손가락으로 감싸 쥐지 않고, 엄지와 중지 위주로 잡습니다.

## 참고자료

- 기본 코드: [DATA403 최종 프로젝트 template](https://github.com/kyunsoup/RL_MKS_2026_1st_FinalProject)
- 목표 영상: 수업 제공 자료
- 데이터: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0)
- 보조력 커리큘럼: [DexMachina](https://project-dexmachina.github.io)
