# OmniScan-Flow 시뮬레이션 (MuJoCo)

축 1(능동 파헤치기 듀얼암 셀)의 흐름을 실제 장비 없이 MuJoCo에서 만들고 지표를 재는 코드다. 작업 순서와 기준은 [시뮬레이션 작업 지시서](../docs/시뮬레이션_작업_지시서.md)를 따른다.

여기서 나오는 숫자는 모두 **시뮬레이션 값**이다. 실제 장비 성능이 아니다.

## 진행 상황

| 마일스톤 | 내용 | 상태 |
| --- | --- | --- |
| M0 | 환경 확인 | 완료 |
| M1 | 워크셀 장면 | 예정 |
| M2 | 인지 (시뮬레이션 정답 기반) | 예정 |
| M3 | 밀어서 드러내기 (Arm 1) | 예정 |
| M4 | 집어서 바르게 놓기 (Arm 2) | 예정 |
| M5 | 한 더미 끝까지 처리하고 평가 | 예정 |

## 설치

Python 3.10 이상이 필요하다. GPU는 없어도 된다. 모든 명령은 레포 루트에서 실행한다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /  Linux·macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r sim/requirements.txt
python sim/setup_assets.py
```

`sim/setup_assets.py`는 SO-101 MuJoCo 모델(Apache-2.0)을 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)의 고정된 커밋 `141aea7`에서 `sim/third_party/`로 내려받는다. 메시 파일이 약 19MB라 이 레포에는 넣지 않는다.

화면 없는 Linux에서는 렌더링 전에 `MUJOCO_GL=egl`(안 되면 `osmesa`)을 설정한다.

## 실행

```bash
python sim/scripts/check_env.py    # M0: 관절·구동기 이름 출력, sim/out/check_env.png 저장
python -m pytest sim/tests         # 테스트
```

## 폴더

```
sim/
  requirements.txt       확인한 버전으로 고정한 의존성
  setup_assets.py        SO-101 모델 내려받기
  omniscan_sim/          시뮬레이션 패키지
  scripts/               실행 스크립트
  tests/                 테스트
  third_party/           (gitignore) 내려받은 SO-101 모델
  out/                   (gitignore) 이미지, 로그, 결과
```

## 확인한 환경

| 항목 | 값 |
| --- | --- |
| OS | Windows 11 |
| Python | 3.12.10 |
| mujoco | 4.1.0 |

다른 OS에서는 아직 실행해 보지 않았다.
