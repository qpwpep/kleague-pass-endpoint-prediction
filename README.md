# 최종 패스 도착 좌표 예측

Project: `kleague-pass-endpoint-prediction`

축구 이벤트 시퀀스를 입력으로 받아 각 에피소드의 마지막 패스 도착 좌표(`end_x`, `end_y`)를 예측하는 DACON 대회 프로젝트입니다.  
목표는 예측 좌표와 실제 좌표 사이의 평균 유클리드 거리(meter)를 줄이는 것입니다.

## 1. 문제 정의

- 입력: `game_episode` 단위의 축구 이벤트 시퀀스
- 출력: 최종 패스의 도착 좌표 `end_x`, `end_y`
- 경기장 좌표계: `105m x 68m`
- 평가 지표: 평균 유클리드 거리

```text
distance = sqrt((pred_x - true_x)^2 + (pred_y - true_y)^2)
```

이 문제는 단일 이벤트의 좌표만 보는 회귀 문제가 아니라, 같은 에피소드 안에서 이전 행동의 위치, 시간, 팀, 선수, 이벤트 타입을 함께 해석해야 하는 시퀀스 예측 문제입니다.

## 2. 데이터

EDA 노트북 기준 데이터 요약은 다음과 같습니다.

| 항목 | 값 |
| --- | ---: |
| train events | 356,721 |
| test episodes | 2,414 |
| unique `type_name` | 26 |
| unique `team_id` | 12 |
| `start_x` 평균 | 47.26 |
| `start_y` 평균 | 34.15 |
| `end_x` 평균 | 51.04 |
| `end_y` 평균 | 34.13 |
| 좌표 범위 | `[0, 105] x [0, 68]` |

예상 데이터 배치는 아래와 같습니다.

```text
data/
|-- train.csv
|-- test.csv
`-- sample_submission.csv
```

## 3. 접근 방법

### 에피소드 시퀀스 구성

- `game_episode`별로 이벤트를 묶습니다.
- `action_id`가 있으면 `action_id`, 없으면 `time_seconds` 기준으로 안정 정렬합니다.
- 학습 샘플은 패스 이벤트를 target으로 구성합니다.
- `all_pass` 정책은 에피소드 내 모든 패스를 target으로 사용하고, `last_pass` 정책은 test와 유사하게 마지막 패스만 사용합니다.

### 팀 기준 좌표 정규화

상대 팀 이벤트는 기준 팀 방향에 맞춰 180도 회전합니다.

```text
x' = field_x - x
y' = field_y - y
```

이 처리로 공격 방향 차이에 따른 좌표 분포 차이를 줄이고, target pass를 수행한 팀 기준의 시퀀스를 만듭니다.

### Anchor-relative target

모델은 절대 좌표를 직접 예측하지 않고 마지막 패스 시작점(anchor)으로부터의 normalized delta를 예측합니다.

```text
target_delta_x = end_x_norm - anchor_x
target_delta_y = end_y_norm - anchor_y
```

추론 시에는 `anchor + predicted_delta`를 다시 절대 좌표로 복원합니다.

### Feature engineering

각 timestep은 numeric feature와 categorical feature를 함께 사용합니다.

- numeric: 시작/종료 좌표, anchor-relative 좌표, end mask, 이동 거리, 각도, 시간 간격, 절대 시간, 후반 여부, timestep index, anchor 위치
- categorical: `player_id`, `team_id`, `type_name`, `result_name`
- end 좌표가 없거나 도착점이 의미 없는 이벤트 타입은 `end_mask=0`으로 처리합니다.

### 모델

`LSTMWithEmb`는 categorical embedding과 numeric feature를 결합한 뒤, BiLSTM encoder로 시퀀스를 요약해 2차원 delta를 예측합니다.

- categorical embedding: 선수, 팀, 이벤트 타입, 결과 타입
- sequence encoder: packed BiLSTM
- regression head: `tanh` 출력으로 normalized delta를 `[-1, 1]` 범위에 제한

### 학습 전략

- `game_id` 기준 group k-fold split으로 leakage를 방지합니다.
- 기본 설정은 5-fold 학습과 fold ensemble입니다.
- 2-stage training을 사용합니다.
  - stage 1: `all_pass` pretraining
  - stage 2: `last_pass` finetuning
- fold별 delta prediction을 저장한 뒤 delta space에서 ensemble합니다.

## 4. 실험 결과

근거가 보존된 리더보드 결과만 표기합니다. CV 평균/표준편차와 최종 모델의 public/private 분리 점수는 로컬 산출물이 없어 임의로 작성하지 않았습니다.

| 모델 | Public | Private / 최종 | Rank | 비고 |
| --- | ---: | ---: | ---: | --- |
| Simple LSTM baseline | 39.75399 | 39.30216 | - | 사용자 제공 기준 baseline |
| BiLSTM + team-frame + 2-stage + ensemble | - | 12.95553 | 36 | DACON 최종 리더보드 |

- baseline private 대비 개선율: **67.04%**
- 리더보드 출처: [DACON leaderboard](https://dacon.io/competitions/official/236647/leaderboard)

## 5. 오차 분석 방향

현재 저장소에는 오차 분석 산출물이 포함되어 있지 않습니다. 재현 실험 후에는 다음 항목을 추가하는 것이 좋습니다.

- validation prediction과 target을 pitch 위에 시각화
- 큰 오차를 보인 에피소드의 이벤트 흐름 확인
- 짧은 패스와 긴 패스, 중앙과 측면, 전후반 구간별 오차 비교
- anchor-relative target이 큰 장거리 패스에서 불안정한지 확인

## 6. 프로젝트 구조

```text
.
|-- baseline.py             # legacy simple baseline
|-- src/
|   |-- data.py             # CSV loading, episode construction, cache
|   |-- features.py         # coordinate/frame feature utilities
|   |-- model.py            # LSTMWithEmb
|   |-- train.py            # Hydra training entrypoint
|   |-- infer.py            # test prediction
|   |-- ensemble.py         # fold delta ensemble
|   |-- utils.py            # seed, device, checkpoint, metric, W&B helpers
|   |-- conf/
|   |   `-- config.yaml
|   `-- eda.ipynb
|-- pyproject.toml
`-- README.md
```

루트의 `baseline.py`는 대회 초기에 사용한 simple LSTM baseline입니다. 공식 학습 파이프라인은 `src/train.py`입니다.

## 7. 재현 방법

### 환경 설치

```bash
uv sync
```

### 전체 학습

기본 설정은 5-fold 학습, 2-stage training, fold ensemble을 수행합니다.

```bash
uv run python src/train.py wandb.enabled=false
```

### 단일 fold smoke test

```bash
uv run python src/train.py train.fold=0 train.ensemble=false wandb.enabled=false
```

### W&B 사용

```bash
uv run python src/train.py wandb.enabled=true wandb.project=episode-lstm
```

## 8. 주요 산출물

Hydra run directory 아래에 다음 파일이 생성됩니다.

```text
outputs/YYYY-MM-DD/HH-MM-SS/
|-- hydra_config_resolved.yaml
|-- checkpoints/fold_{k}/
|-- fold_predictions/pred_delta_fold{k}.csv
|-- fold{k}_baseline_submit.csv
`-- ensemble_submit.csv
```
