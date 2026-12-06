# I-24 MOTION 충격파 추출 및 분열(splitting) 라벨

`microscopic_extraction.ipynb`(Li et al., TR-B 2027)의 충격파 추출을 I-24 MOTION 궤적에 적용하고,
그 결과를 PI-MDN-VAE 실험의 60초 가상검지기 캐시와 같은 (검지기 × 분) 격자의 라벨로 바꾸는 도구입니다.

## 파일

| 파일 | 역할 |
|---|---|
| `wave_extraction.py` | 노트북 셀 7–11, 17–22의 추출 로직을 함수로 옮긴 것. 결과는 노트북과 같고, 대용량 데이터에서 돌도록 색인만 추가했습니다. |
| `i24_pipeline.py` | `inspect` → `convert` → `extract` → `label` 네 단계 실행 스크립트 |
| `tests/make_synthetic_i24.py` | I-24 형식의 작은 합성 데이터(IDM 정체파) 생성 |
| `tests/parity_with_notebook.py` | 노트북 원본 셀과 포팅 코드의 결과가 같은지 비교 |

## 실행 순서 (PC, 하루치)

```bat
:: 0) 필요 패키지
pip install numpy pandas scipy shapely matplotlib

:: 1) pkl 구조 확인 (컬럼명이 기본값과 다르면 convert에 --id-col 등으로 지정)
python i24\i24_pipeline.py inspect D:\2026-1\I24\11-30-2022-df.pkl

:: 2) 서행(WB, direction=-1) 궤적을 0.1 s 격자, 미터 단위, 차로 번호로 바꿔 10분 창으로 저장
python i24\i24_pipeline.py convert D:\2026-1\I24\11-30-2022-df.pkl --out D:\2026-1\I24_waves\11-30 --direction -1

:: 3) 창마다 충격파 추출 → wave_nodes.csv (+ 노트북과 같은 .npy)
python i24\i24_pipeline.py extract D:\2026-1\I24_waves\11-30

:: 4) 검지기 × 분 라벨 (캐시 CSV에서 detector_x_ft를 읽음)
python i24\i24_pipeline.py label D:\2026-1\I24_waves\11-30 --cache-csv <11-30 캐시 CSV> --time-bin-origin <캐시의 time_bin 0 시각(epoch s)>
```

메모리: `convert`는 하루 pkl 전체를 읽습니다(파일 5–10 GB). 메모리가 부족하면
`--t-start-epoch / --t-end-epoch`로 시간대를 나눠 여러 번 돌리세요.

## 가정과 확인할 점

- **pkl 형식**: 기본값은 I-24 MOTION 문서 형식(한 행 = 한 궤적, `timestamp`, `x_position`, `y_position` 배열, ft 단위,
  `direction`)입니다. 한 행 = 한 점인 긴 형식도 컬럼명만 지정하면 읽습니다. 실제 파일로는 아직 확인하지 않았으니 `inspect` 결과를 먼저 봐 주세요.
- **차로**: `y_position`을 1차원 k-means로 `--n-lanes`(기본 4)개로 나누고, 차로 번호는 1.1 s 중앙값 필터로 떨림을 줄입니다.
- **속도**: 0.1 s로 재표본한 위치의 미분에 가우시안 평활(σ = 0.3 s). 원 논문의 칼만 필터 속도(`speed-kf`)를 대신합니다.
- **leader_id / follower_id**: 노트북의 추출은 이 컬럼을 연결에 쓰지 않으므로(매 시점 위치 정렬로 선후 차량을 찾음) -1로 채웁니다.
- **좌표**: `dist_cntr`는 진행 방향 거리(m), 구간 상류 끝이 0. `wave_nodes.csv`에는 원래 `x_ft`와 epoch 시각도 함께 저장합니다.
- **분열 정의**: 노드-그래프에서 나가는 충격파 구간이 2개 이상인 노드(`is_splitting`). 병합은 들어오는 구간 2개 이상,
  발생은 들어오는 구간 0, 소멸은 나가는 구간 0입니다. 경계에서 잘린 노드는 `censored=1`이며 라벨에서는 기본으로 뺍니다.
- **time_bin**: 캐시의 `time_bin` 정의는 zip에 없는 캐시 생성 노트북에 있습니다. `--time-bin-origin`을 그 정의에 맞춰야
  캐시와 바로 조인됩니다. 출력의 `time_bin_start_epoch`로 맞는지 확인할 수 있습니다.

## 출력 라벨 (`splitting_labels.csv`)

`detector_idx, time_bin` 셀마다 `n_splitting, n_merging, n_generation, n_absorption`, 현재 셀 분열 여부 `split_now`,
같은 검지기에서 다음 H분(t+1…t+H) 안에 분열이 있는지 `split_next_H` (기본 H = 1, 3, 5).
실험 4의 기존 라벨(현재 정체 + 확산/진동 대리지표)을 이 라벨로 바꾸면 Li et al.의 정의와 같은 분열을 예측하게 됩니다.

## 검증

```bash
python i24/tests/make_synthetic_i24.py /tmp/syn/day.pkl
python i24/i24_pipeline.py convert /tmp/syn/day.pkl --out /tmp/syn/w --n-lanes 2 --window-s 300
python i24/tests/parity_with_notebook.py /tmp/syn/w/win_000000.pkl /tmp/syn/w/meta.json   # PARITY OK
```

합성 데이터 두 창, 두 차로 모두에서 노트북 원본과 포팅 코드의 충격파 구간 목록이 완전히 같았습니다.
노트북 대비 의도적으로 바꾼 점: 셀 11에서 slowdown 차량 ID를 한 칸 늦게 저장하던 버그 수정, 경계 상자의 시간축에
`margin_t` 사용(두 값이 25로 같아 결과는 동일), 그림 제거.
