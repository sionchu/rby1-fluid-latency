# LinkedIn post draft: slow LLM, fast robot (RB-Y1 water carry)

Video: [rby1_fluid_seed14.mp4](rby1_fluid_seed14.mp4) (46 s, real time, seed 14, one of the 5 episodes)

Drafted with Claude, polished with Gemini 4 Neon (Antigravity CLI). Numbers are from the GPT-6.3 Astra real-call results in this folder.

## English

In my last post I ended with: 48-80 s per decision, fine for exceptions, too slow for every pick. This time I tested how to wire a slow LLM so the robot doesn't sit still waiting for it.

The task is carrying an open cup of water. Move too fast and it spills. Mid-way, the person changes the destination and an obstacle rolls into the path.

Setup: RB-Y1 in MuJoCo, right arm at 50 Hz with damped least-squares IK and a ZV input shaper. Water in the cup is a 2-D shallow-water solver driven by the arm's acceleration. The model is GPT-6.3 Astra, called through Codex CLI. It reads the Korean instruction and the fill level, then returns a target, an acceleration limit, and a slosh period for the shaper. It never sets joint angles.

Same model, three ways to wire it:
1. Direct: the model commands every 10 cm
2. Sync: the model calls a "carry" skill and the robot waits for each answer
3. Event-driven + speculative start: the local layer starts moving slowly on a guessed target right away, the model confirms or corrects in the background, and a distance rule stops for the obstacle without asking. The local layer is rules and classical control only, no learned model.

Results (5 episodes each, 42 real calls, 9.8 s per call on average):
→ Direct: 46.0 s per task, 86% waiting for the model
→ Sync: 24.7 s, 80% waiting
→ Event-driven + speculative: 13.5 s, 0% waiting
→ No model, fast and blind: spills about half the cup every time

What made the difference:
Moving the obstacle stop and the initial slow move out of the model call removed the waiting. That part needed no learning, just a safe default speed and a stop rule.
With an assumed 18.56 s per call (1,040 simulated episodes), the same wiring gives 96 s vs 40 s vs 23 s.

What the model got right and wrong:
It understood the instruction 15 out of 15 times, and its slosh period was within 1% of the solver. Its acceleration limit was about 3.3× what the solver says is safe, so the fuller cups lost 1-4%. Next step is a local physics check on the model's plan.

Limits: simulation only; 5 episodes per setup, so success rates are not conclusions; the target guesser is a stub with an assumed 70% hit rate; the obstacle stop uses the sim's ground-truth position, no camera; fluid coupling is one-way (arm to water); latency includes Codex CLI overhead; spilled droplets in the video are drawn for visibility, the percentage is from the solver.

#PhysicalAI #LLMAgents #RBY1 #MuJoCo #CFD #GPT6 #Robotics

## 한국어

지난 글 마지막에 의사결정당 48-80초가 걸려 예외 처리에는 괜찮지만 매 피킹에는 너무 느리다고 적었다. 이번에는 LLM이 느릴 때 로봇이 멈춰 서서 기다리지 않게 하려면 구조를 어떻게 연결해야 하는지 테스트했다.

과제는 뚜껑 없는 물컵 옮기기다. 너무 빨리 움직이면 물이 넘친다. 옮기는 도중에 사람이 목적지를 바꾸고, 경로 앞으로 장애물이 굴러 들어온다.

구성: MuJoCo에서 RB-Y1 오른팔을 50 Hz로 제어한다. 관절은 감쇠 최소제곱 IK로 풀고, 출렁임은 ZV input shaper로 줄인다. 컵 안의 물은 팔 가속도로 구동되는 2-D shallow-water 솔버로 계산한다. 모델은 Codex CLI로 호출한 GPT-6.3 Astra다. 한국어 지시와 물 높이를 읽고 목표 위치, 가속도 상한, shaper용 slosh 주기를 반환한다. 관절 각도는 직접 설정하지 않는다.

같은 모델로 연결 방식만 세 가지로 비교했다.
1. Direct: 10 cm마다 모델이 명령을 내린다.
2. Sync: 모델이 "carry" 스킬을 호출하고, 로봇은 매 응답을 기다린다.
3. Event-driven + speculative start: 로컬 레이어가 추측한 목적지로 일단 천천히 출발하고, 모델은 백그라운드에서 확인하거나 수정한다. 장애물이 나오면 거리 규칙으로 모델에 묻지 않고 바로 멈춘다. 로컬 레이어는 규칙과 고전 제어뿐이고 학습된 모델은 없다.

결과 (각 5 에피소드, 실제 호출 42회, 호출당 평균 9.8초):
→ Direct: 작업당 46.0초, 이 중 86%가 모델 대기
→ Sync: 24.7초, 80% 대기
→ Event-driven + speculative: 13.5초, 0% 대기
→ 모델 없이 빠르게만 이동: 매번 컵의 절반 가까이 흘림

차이를 만든 부분:
장애물 정지와 첫 저속 출발을 모델 호출 밖으로 빼내자 대기 시간이 사라졌다. 여기에는 학습이 필요 없었다. 안전한 기본 속도와 정지 규칙이면 됐다.
호출당 18.56초를 가정한 시뮬레이션 1,040 에피소드에서도 같은 구성으로 96초, 40초, 23초가 나왔다.

모델이 맞춘 것과 틀린 것:
지시는 15번 중 15번 모두 이해했고, slosh 주기도 솔버 기준 1% 이내로 맞췄다. 다만 가속도 상한은 솔버가 안전하다고 보는 값의 약 3.3× 수준이라, 물이 많이 찬 컵에서는 1-4%가 넘쳤다. 다음 단계는 모델이 낸 계획에 로컬 물리 검증을 붙이는 것이다.

한계: 시뮬레이션 환경에서만 테스트했다. 방식당 5 에피소드라 성공률로 결론을 내릴 수는 없다. 목적지 추측기는 적중률 70%를 가정한 스텁이고, 장애물 정지는 카메라 없이 시뮬레이터의 정답 좌표를 쓴다. 유체 연성은 팔에서 물로 가는 단방향이고, 지연 시간에는 Codex CLI 오버헤드가 포함돼 있다. 영상의 물방울은 잘 보이게 그린 것이고, 흘린 비율은 솔버 계산값이다.

#PhysicalAI #LLMAgents #RBY1 #MuJoCo #CFD #GPT6 #Robotics
