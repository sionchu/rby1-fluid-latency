# rby1-fluid-latency

RB-Y1(레인보우로보틱스) MuJoCo 모델로 물컵을 옮기면서, 느린 LLM(GPT-6.3 Astra)을 제어 구조의 어디에 두느냐에 따라 시간과 흘린 양이 어떻게 달라지는지 비교한 시뮬레이션입니다.

A MuJoCo simulation of RB-Y1 carrying an open cup of water, comparing where a slow LLM (GPT-6.3 Astra) sits in the control loop. Water is a 2-D shallow-water solver driven by the arm's motion.

![still](docs/rby1_gpt63_results/still_seed14.png)

영상: [rby1_fluid_seed14.mp4](docs/rby1_gpt63_results/rby1_fluid_seed14.mp4) (실시간 46초) · 글 초안(영/한): [linkedin_post.md](docs/rby1_gpt63_results/linkedin_post.md)

## 결과 요약

GPT-6.3 Astra 실제 호출 42회 (Codex CLI, 구조당 에피소드 5개, 호출당 평균 9.8초):

| 구조 | 과제당 시간 | 모델 대기 비중 |
|---|---|---|
| Direct: 모델이 10 cm마다 명령 | 46.0 s | 86% |
| Sync: 스킬 호출 후 매번 대기 | 24.7 s | 80% |
| Event-driven + speculative start | 13.5 s | 0% |
| 모델 없이 빠르게 | 매번 컵의 절반가량 흘림 | |

- 지시 해석 15/15, 슬로싱 주기 오차 1% 이내.
- 가속 한계는 솔버 안전값의 약 3.3배로 잡아, 물이 많은 컵에서 1~4% 흘림.
- 호출당 18.56초를 가정한 스윕(1,040 에피소드): 96 s / 40 s / 23 s.

로컬 레이어는 학습 모델 없이 규칙과 고전 제어만 씁니다: 감쇠 최소제곱 IK(50 Hz), ZV input shaper, 장애물 거리 정지 규칙, 적중률 70%를 가정한 목적지 추측 스텁.

## 구성

- `rby1sim/model.py`: rby1-sdk의 MJCF include를 펼쳐 로드 (MuJoCo 4는 중복 include 거부)
- `rby1sim/env.py`: 장면, 오른팔 IK, 50 Hz 제어
- `rby1sim/slosh.py`: 2-D 천수 방정식 유한체적 솔버 (MUSCL + Rusanov, SSP-RK2)
- `rby1sim/fluid_task.py`: 과제, 구조별 실행(direct, sync, event, event_spec, none_slow, none_fast)
- `rby1sim/gpt_model.py`: `codex exec`로 GPT-6.3 Astra 호출
- `rby1sim/viz.py`: 4분할 영상 렌더 (컵 추적 카메라, 단면, 넘친 물 표시)
- `scripts/`: 지연 스윕, 보고서, 실제 호출 실행 및 영상
- `docs/`: 결과 데이터, 그림, 영상

## 실행

RB-Y1 모델은 포함하지 않았습니다. [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk)(Apache-2.0)를 받아 경로를 지정하세요.

```
git clone https://github.com/RainbowRobotics/rby1-sdk
pip install -e ".[dev]"
RBY1_SDK=./rby1-sdk pytest tests
RBY1_SDK=./rby1-sdk python scripts/rby1_fluid_sweep.py --n 40 --out docs/rby1_fluid_results
python scripts/rby1_fluid_report.py docs/rby1_fluid_results
# 실제 모델 호출 (Codex CLI 0.177 이상, ChatGPT 계정 로그인 필요)
RBY1_SDK=./rby1-sdk python scripts/rby1_gpt_run.py --out out --seeds 0 26 --archs event_spec sync direct
# 영상 (OpenGL 필요, macOS에서 확인)
RBY1_SDK=./rby1-sdk python scripts/rby1_gpt_run.py --out out --video 14
```

## 한계

시뮬레이션만 수행. 구조당 에피소드 5개라 성공률은 결론이 아님. 유체는 팔에서 물로 가는 단방향 연동. 장애물 위치는 시뮬레이터 정답 좌표 사용(카메라 없음). 지연에는 Codex CLI 오버헤드 포함. 영상의 물방울과 웅덩이는 보이기 위한 표시이고, 흘린 비율은 솔버 값.
