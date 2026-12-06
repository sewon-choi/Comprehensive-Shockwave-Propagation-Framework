# I-24 MOTION 충격파 추출 및 분열(splitting) 라벨

`microscopic_extraction.ipynb`(Li et al., TR-B 2027)의 충격파 추출을 I-24 MOTION 궤적에 적용하고,
그 결과를 PI-MDN-VAE 실험의 60초 가상검지기 격자(검지기 × 분)의 라벨과 루프 집계값으로 바꾸는 도구입니다.

## 파일

| 파일 | 역할 |
|---|---|
| `wave_extraction.py` | 노트북 셀 7–11, 17–22의 추출 로직을 함수로 옮긴 것. 기본 설정의 결과는 노트북과 같고, 대용량 데이터에서 돌도록 색인만 추가했습니다. |
| `stitch.py` | 같은 차량의 추적 조각(fragment)을 하나의 궤적으로 잇는 단계 |
| `export_tools.py` | 가상 루프 집계(교통량, 점유율, Edie k/q/u), 속도장, 노드·구간 표 등 분석용 소형 파일 내보내기 |
| `i24_pipeline.py` | `inspect` → `convert` → `extract` → `label` / `export` 실행 스크립트 |
| `tests/make_synthetic_i24.py` | I-24 형식의 합성 데이터(IDM, 하류 병목에서 정체파 발생). `--fragmented`로 추적 조각 형태도 생성 |
| `tests/parity_with_notebook.py` | 노트북 원본 셀과 포팅 코드의 결과가 같은지 비교 |
| `tests/check_stitch.py` | 조각 연결이 맞는 차량끼리 이었는지 합성 데이터의 정답과 비교 |
| `tests/control_experiment.py` | 온전한 궤적 / 조각 / 연결 후의 추출 결과를 같은 교통류에서 비교하는 대조실험 |

## 실행 순서 (PC, 하루치)

```bat
:: 0) 필요 패키지
pip install numpy pandas scipy shapely matplotlib

:: 1) pkl 구조 확인
python i24\i24_pipeline.py inspect D:\2026-1\I24\11-30-2022-df.pkl

:: 2) 서행(WB, direction=-1) 궤적을 0.1 s 격자, 미터 단위, 차로 번호로 바꿔 10분 창으로 저장
::    --lane-mode peaks : 횡방향 히스토그램의 봉우리를 차로 중심으로 사용 (램프·보조차로·잡음 제외)
::    --stitch          : 추적 조각 연결, --stitch-eval N 은 연결 정확도 자체 점검(잘라보기 시험)
python i24\i24_pipeline.py convert D:\2026-1\I24\11-30-2022-df.pkl --out D:\2026-1\I24\_waves\11-30-stitch ^
    --lane-mode peaks --stitch --stitch-eval 3000 --stitch-max-wrong 0.03

:: 3) 창마다 충격파 추출 → wave_nodes.csv (+ 노트북과 같은 .npy)
::    기본값은 노트북과 동일. 조각 데이터에는 아래 보정 옵션을 권장 (--tag 로 결과를 따로 저장)
python i24\i24_pipeline.py extract D:\2026-1\I24\_waves\11-30-stitch
python i24\i24_pipeline.py extract D:\2026-1\I24\_waves\11-30-stitch --edge-s 2 --skip-filled --tag e2f

:: 4) 검지기 × 분 라벨, 5) 분석용 파일 내보내기 (가상 루프 집계 포함)
python i24\i24_pipeline.py label  D:\2026-1\I24\_waves\11-30-stitch --tag e2f --cache-csv <검지기 CSV> --time-bin-origin <epoch s>
python i24\i24_pipeline.py export D:\2026-1\I24\_waves\11-30-stitch --tag e2f --cache-csv <검지기 CSV> --time-bin-origin <epoch s> ^
    --raw-pkl D:\2026-1\I24\11-30-2022-df.pkl --edie-half-m 75
```

메모리: `convert`는 하루 pkl 전체를 읽습니다(파일 5–10 GB). 메모리가 부족하면
`--t-start-epoch / --t-end-epoch`로 시간대를 나눠 여러 번 돌리세요.

## 데이터에 대해 확인된 것 (2022-11-30 파일)

- 한 행 = 한 궤적, `timestamp / x_position / y_position` 배열, ft 단위, 25 Hz. 서행(direction −1) 576,511행.
- **행 하나가 차량 한 대가 아니라 추적 조각입니다.** 길이 중앙값이 약 10초이고, 조각 사이에 1–5초의 공백이나
  카메라 전환부의 이중 추적이 있습니다. 차량 단위로 감속점을 따라가는 이 추출법에는 큰 영향을 줍니다(아래 대조실험).

## 조각 연결 (`--stitch`)

0.1 s 격자에서 (1) 같은 시각에 3.5 m, 4 ft 이내로 겹친 표본은 이중 추적으로 보고 늦게 시작한 조각 쪽을 버리고,
(2) 조각 끝과 뒤이어 시작하는 조각을 위치(두 끝 속도의 평균으로 예측), 횡위치, 속도, 주변 차량과의 순서 유지 조건으로 잇고,
(3) 공백은 양쪽 위치·속도에 맞는 3차 곡선으로 채웁니다. 두 추적 사이의 위치 어긋남은 양쪽 최대 10초에 걸쳐 나눠 반영합니다.
채운 표본은 창 파일의 `filled=1`로 표시됩니다. `--stitch-eval N`은 긴 조각 N개를 일부러 잘라 0.5–4초 공백을 만든 뒤
제대로 다시 이어지는지를 세어 `meta.json`의 `stitch.cut_test`에 기록하고, `--stitch-max-wrong`을 주면 잘못 이은 비율이
그 값 이하인 공백 길이까지만 연결합니다. 연결되지 않은 끝의 원인 분류는 `stitch.unlinked_ends`에 남습니다.

## 추출 옵션 (기본값은 노트북과 동일)

| 옵션 | 뜻 |
|---|---|
| `--edge-s 2` | 궤적 조각의 처음·끝 2초 안의 감속점은 쓰지 않음 (가속도 평활의 가장자리 인공물) |
| `--skip-filled` | 연결 단계가 보간한 표본(및 그 전후 0.5초)의 감속점은 쓰지 않음 |
| `--min-decel a` | 평활 감속도가 a m/s² 미만인 감속점은 쓰지 않음 (노트북은 크기와 무관하게 모든 음의 극소를 사용) |
| `--tag name` | 결과를 `wave_nodes_name.csv`, `extracted_wave_data_name/`, `export_name/` 등으로 따로 저장 |

`wave_nodes*.csv`에는 노드별 감속점의 속도 `v`, 평활 가속도 `acc`, 분열·병합 노드에서 두 번째로 큰 가지의 크기
`b2_out`, `b2_in`(노드 수, 상한 60)이 함께 저장됩니다. `label --min-branch m`(기본 10)은 두 번째 가지가 m개 이상
이어지는 분열만 센 `n_splitting_sus`, `split_sus_now`, `split_sus_next_H`를 추가합니다.

## 대조실험: 조각화가 추출 결과에 주는 영향

`tests/control_experiment.py`는 같은 합성 교통류(2.5 km, 15분, 2차로, 하류 병목에서 정체파 발생)를 세 가지로 처리해
온전한 궤적의 결과(기준)와 비교합니다. 조각은 길이 중앙값 7초, 공백 평균 1.5초(최대 6초), 16%는 이중 추적입니다.
아래는 seed 3개의 평균입니다(노드 일치는 같은 차로에서 1초, 10 m 이내, 분열 일치는 3초, 30 m 이내).

| 처리 | 노드 | 발생 | 소멸 | 병합 | 분열 | 노드 재현율 | 노드 정밀도 | 분열 재현율 | 분열 정밀도 |
|---|---|---|---|---|---|---|---|---|---|
| 온전한 궤적 (기준) | 4,414 | 39.7 | 40.3 | 5.0 | 5.7 | 1 | 1 | 1 | 1 |
| 조각 그대로, 노트북 설정 | 3,549 | 63.3 | 131.7 | 17.3 | 85.3 | 0.68 | 0.84 | 0.41 | 0.02 |
| 조각 그대로, `--edge-s 2` | 2,789 | 65.3 | 65.3 | 3.0 | 3.0 | 0.62 | 0.97 | 0.21 | 0.33 |
| 연결 후, 노트북 설정 | 4,097 | 43.3 | 45.7 | 15.0 | 17.7 | 0.89 | 0.95 | 0.69 | 0.23 |
| 연결 후, `--edge-s 2 --skip-filled` | 3,600 | 38.0 | 39.0 | 6.3 | 7.3 | 0.80 | 0.97 | 0.57 | 0.38 |

읽는 법: 조각 상태로 노트북 설정을 그대로 쓰면 분열이 15배 과다하게 잡히고 그중 2%만 실제 분열입니다.
조각을 잇고 가장자리·보간 구간을 제외하면 분열 개수는 기준과 비슷해지지만, 개별 분열의 정밀도는 아직 0.4 수준입니다.
기준 분열 자체가 실행당 3–10개로 적어 재현율·정밀도 값은 변동이 큽니다.
이 합성 실험에서 조각 연결 자체는 정답과 비교해 잘못 이은 경우가 없었습니다(`tests/check_stitch.py`).

## 가정

- **차로**: `--lane-mode peaks`는 횡방향 히스토그램에서 최고 봉우리의 20% 이상인 봉우리만 차로로 쓰고, 어느 차로 중심에서도
  차로 간격의 0.6배보다 먼 표본은 버립니다. 기본값 `kmeans`는 첫 실행과의 호환용입니다.
- **속도**: 0.1 s로 재표본한 위치의 미분에 가우시안 평활(σ = 0.3 s). 원 논문의 칼만 필터 속도(`speed-kf`)를 대신합니다.
- **leader_id / follower_id**: 노트북의 추출은 이 컬럼을 쓰지 않으므로(매 시점 위치 정렬로 선후 차량을 찾음) -1로 채웁니다.
- **좌표**: `dist_cntr`는 진행 방향 거리(m), 구간 상류 끝이 0. 노드 표에는 원래 `x_ft`와 epoch 시각도 함께 저장합니다.
- **분열 정의**: 노드-그래프에서 나가는 충격파 구간이 2개 이상인 노드(`is_splitting`). 병합은 들어오는 구간 2개 이상,
  발생은 들어오는 구간 0, 소멸은 나가는 구간 0입니다.
- **가상 루프**(`export`): 교통량 = 지점 통과 대수, 점유율 = 차량이 [지점, 지점 + 루프 길이 1.83 m + 차량 길이) 안에 있던
  시간 비율, k·q·u = 지점 중심 구간(`--edie-half-m`의 2배)에서의 Edie 정의. 검지기 위치는 `--cache-csv`
  (`detector_idx`, `detector_x_ft` 열) 또는 `--detectors-ft`로 주고, `--time-bin-origin`은 캐시의 time_bin 0 시각입니다.

## 검증

```bash
python i24/tests/make_synthetic_i24.py /tmp/syn/day.pkl
python i24/i24_pipeline.py convert /tmp/syn/day.pkl --out /tmp/syn/w --lane-mode peaks --window-s 300
python i24/tests/parity_with_notebook.py /tmp/syn/w/win_000300.pkl /tmp/syn/w/meta.json   # PARITY OK
python i24/tests/make_synthetic_i24.py /tmp/syn/frag.pkl --fragmented
python i24/tests/check_stitch.py /tmp/syn/frag.pkl                                         # link precision
python i24/tests/control_experiment.py /tmp/ctrl --seeds 0 1 2 --edge-s 2 --skip-filled
```

노트북 대비 의도적으로 바꾼 점: 셀 11에서 slowdown 차량 ID를 한 칸 늦게 저장하던 버그 수정, 경계 상자의 시간축에
`margin_t` 사용(두 값이 25로 같아 결과는 동일), 그림 제거. 위 옵션들은 모두 기본값에서 꺼져 있습니다.
