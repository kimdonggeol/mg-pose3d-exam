# 3D 전신 자세 추론 서비스 — 제출 저장소

사진(JPEG) 1장 → RTMDet-x 사람 검출 → RTMW3D-x(384×288) → 관절 133개의 2D 픽셀 · 3D 카메라 좌표(m).
AWS 인터넷 없는 망에 CloudFormation 으로 배포한다.

## 제출물

| 파일 | 내용 |
|---|---|
| `exam/template.yaml` | internal ALB → ECS(EC2 g6.xlarge · NVIDIA L4) 서비스, 요청 수 기준 자동 확장 (최소 2 · 최대 8 GPU), 한가해지면 1분 만에 축소 |
| `exam/images.json` | 직접 만든 추론 이미지 `docker.io/kimdonggeol/dg_public:pose3d-v2` (공개, linux/amd64, 3.2GB) |

사전 검사(`template_check.py`): 배포 불가 0건 · 보안 15/15 · 운영 5/5 · 최대 구성 시간당 $7.93 · GPU 최대 8대.

## 추론 이미지 구성

기준 추론 이미지(PyTorch · fp32 · 배치 1, GPU 1대당 초당 약 2건)와 **같은 결과**를 내면서 처리량을 높이는 것이 목표.

| 단계 | 처리 |
|---|---|
| HTTP | aiohttp 이벤트 루프 1개. `POST /infer` · `GET /health` · 포트 8080 |
| CPU | 스레드 풀: JPEG 디코딩(OpenCV, `cv2.imread` 와 같은 BGR) → 640 맞춤 리사이즈 · 114 패딩 (`inference/prepost.py`) |
| GPU 검출 | 쌓인 요청을 최대 4장씩 묶어 TensorRT 검출 엔진 실행 → 사람 최고 점수 상자 1개 (0.3 미만이면 사진 전체) |
| CPU | 상자 → 1.25배 확장 · 288:384 맞춤 → `warpAffine` (기준 파이프라인과 같은 식) |
| GPU 자세 | 최대 16장씩 묶어 자세 엔진 실행 → SimCC argmax |
| CPU | 2D 원본 좌표 복원 · 3D 카메라 좌표 계산 → JSON |

- 검출과 자세는 서로 다른 CUDA 스트림 · 스레드에서 겹쳐 돈다.
- **과부하 보호**: 처리 대기 요청이 `최근 처리량 × 0.3초`(최소 7건)를 넘으면 즉시 503. 대기열을 GPU 한두 번 분량으로만 두어 받아 준 요청은 과부하 중에도 약 0.3초 안에 끝난다 (1회차는 1.5초 분량이라 p50 1.37초). 과부하 중에도 `/health` 는 수십 ms 안에 응답.
- 엔진을 올리고 워밍업이 끝난 뒤에만 `/health` 200. 종료 신호(SIGTERM)를 받으면 헬스를 내리고 처리 중 요청을 최대 20초 기다림.
- 10초마다 처리량 · 대기열 · p50/p95/p99 · 거절 수를 JSON 한 줄 로그로 남김 (CloudWatch Logs).
- 사용자 10001 · 읽기 전용 루트 파일시스템 · capability 전부 제거 상태에서 동작. 인터넷 불필요 (모델은 엔진 파일로 이미지 안에 포함).
- 결과 캐시 없음 — 모든 요청을 매번 추론한다.

### 정밀도 선택 (정확도 ↔ 속도)

기준 결과와의 허용 오차(2D 3.5px · 3D 25mm)가 좁아서, 검출 상자가 조금만 흔들려도 3D 좌표가 크게 바뀐다.
COCO val2017 사람 사진 1,000장(63% 가 여러 명)으로 정밀도 조합을 시험해 골랐다.

| 구성 | 정확도 (여러 명 사진) |
|---|---|
| 검출 · 자세 모두 fp16 | 84.3% (탈락) |
| 검출 TF32 · 자세 TF32 | 96.8% |
| 검출: 백본 TF32 + 넥·헤드 엄격 fp32 / 자세 TF32 (1회차) | 98.1% · 실측 99.71% |
| **전부 엄격 fp32 (2회차)** | **99.9% · 연습 사진 100%** |

하드웨어 호환 엔진(AMPERE_PLUS)에서는 TF32 를 켜도 처리량이 거의 같아서(검출 배치 8: 32.8 → 33.3장/초), 2회차부터 전부 엄격 fp32 로 바꿨다.

- 검출 모델을 백본 · 넥+헤드 두 엔진으로 나눠 정밀도를 따로 줬다 (`tools/split_det.py`).
- 상자 거리(reg) 가지는 최고 점수 위치 주변 5×5 영역에서만 계산 (`DetWrapperTop`, 원래 계산과 결과 동일 — 차이 0.0004px 이하).
- 엔진 입력은 uint8 NHWC — float 변환 · 전치는 엔진 안에서 (`tools/u8_input.py`). 그래서 런타임에 PyTorch 가 없다 (`inference/cuda_rt.py`, 이미지 19.6GB → 3.2GB).
- 엔진은 TensorRT 10.13 하드웨어 호환 모드(AMPERE_PLUS)로 빌드 — L4(sm_89)에서 그대로 쓴다.

## 다시 만들기

```bash
REF=/path/to/reference_v1 bash scripts/build_image.sh
```

출제 측 기준 코드(`reference_v1`)의 기준 이미지 안에서 ONNX 를 내보내고, GPU 가 있는 PC 에서 엔진을 빌드해 이미지를 만든다.
모델 가중치 · ONNX · 엔진 파일은 크기 때문에 저장소에 넣지 않았다.

## 폴더

| 경로 | 내용 |
|---|---|
| `inference/server.py` | 추론 서버 |
| `inference/cuda_rt.py` | PyTorch 없는 TensorRT 실행기 (cuda-bindings) |
| `inference/prepost.py` | 기준 파이프라인과 같은 전처리 · 후처리 |
| `inference/build_engine.py` | ONNX → TensorRT 엔진 (층별 정밀도 · 하드웨어 호환) |
| `inference/export/` | 기준 이미지 안에서 ONNX 내보내기 |
| `image/Dockerfile` | 제출 이미지 |
| `tools/` | 정확도 채점 · 벤치마크 · HTTP 검증 · 모델 분할 · 입력 변환 도구 |
| `scripts/build_image.sh` | 전체 빌드 절차 |

## 회차 기록

| 회차 | 바꾼 점 | 결과 |
|---|---|---|
| 1 | 직접 만든 TensorRT 이미지 · GPU 최대 8 · 빠른 확장 | 58.62점 · 정확도 99.71% · p50 1.37초 · 복구 400초 · 한가 분당 $0.132 · L4 1대 초당 약 23건 |
| 2 | 전부 엄격 fp32 · 과부하 대기열 1.5초 → 0.3초 · 한가 1분 축소 | — |
