# 수신호 기반 가상 컨베이어 제어 (Raspberry Pi 5)

Pi의 `~/camera_test/rps_conveyor/`에서 실행한다. 모델 파일(`*.tflite`)은 이 저장소에 없으며 `~/camera_test/`에 있어야 한다(다른 위치는 환경 변수 `RPS_MODEL_DIR`로 지정). 진행 상황과 측정 결과는 `PROGRESS.md`, 계획은 `Edge_AI_Project_Plan.md`에 있다.

```bash
cd ~/camera_test/rps_conveyor
../.venv311/bin/python demo.py                  # 데모 (1 원본, 2 pruning, 3 pruning+quant, 4 동적, q 종료)
../.venv311/bin/python collect.py               # 테스트 사진 수집 (r 바위, p 보, s 가위, n 손 없음, q 종료)
../.venv311/bin/python benchmark.py             # 지연시간, 메모리
../.venv311/bin/python benchmark.py --data data # 정확도, 동적 선택 임계값 비교까지
../.venv311/bin/python test_engine.py           # 로직 테스트
```

`demo.py`와 `collect.py`는 창을 Pi 화면에 띄운다. SSH로 실행할 때는 앞에 `DISPLAY=:0 XAUTHORITY=~/.Xauthority`를 붙인다. 키는 창과 실행한 터미널 양쪽에서 받는다. `Esc`나 창의 X 버튼으로도 종료된다.

| 파일 | 내용 |
|---|---|
| `engine.py` | 모델 로드, 신뢰도 기반 모델 선택, 연속 결과 필터, 컨베이어 |
| `demo.py` | 카메라와 컨베이어 화면 |
| `keys.py` | 창과 터미널의 키 입력 |
| `collect.py` | 정답 라벨이 있는 테스트 사진 수집 |
| `benchmark.py` | 측정, 결과는 `results/*.csv` |

## 동작
- 보 START, 바위 STOP, 가위 SLOW. 같은 결과가 5번 연속 나와야 명령이 바뀐다 (`--need`).
- 동적 모드: pruning+quant 모델의 신뢰도가 `--fast-thr`(0.9) 미만이면 원본으로 다시 추론하고, 원본도 `--full-thr`(0.8) 미만이면 명령을 바꾸지 않는다. 두 임계값은 임시값이며 테스트 사진으로 정해야 한다.

## 알려진 문제
- 모델에 "손 없음" 클래스가 없어, 손이 없는 장면도 높은 신뢰도로 분류되어 명령이 바뀐다.
- 기존 예제는 RGB로 변환한 뒤 그 결과를 쓰지 않고 BGR을 입력한다. 이 코드의 기본값은 RGB이며 `--color bgr`로 바꿀 수 있다. 어느 쪽이 맞는지는 `benchmark.py --data`가 비교한다.