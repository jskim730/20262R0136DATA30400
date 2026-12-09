# DATA304 Final Project — Review-to-Product Matching

GitHub: <https://github.com/jskim730/20262R0136DATA30400>

리뷰 5개로 이루어진 질의마다 50,000개 상품 카탈로그에서 정답 상품을 찾는 과제다. 최종 제출은 사용자 보고 Kaggle Recall@10 **0.85768**이다(column normalization strength 3은 공개 리더보드에서 선택했고, 사전 등록한 strength 2는 0.85386).

## 파이프라인

```text
원본 JSON ─ 전처리 ─┬─ BM25 (k1=8, b=1) ──────────────┐
                    └─ Contriever-msmarco + LoRA MaxSim │
                         Stage 1 (epoch 5·8), Stage 2 ──┴─ 가중 RRF 후보 (Top-200 → Top-500)
                                                                   │
        ModernBERT reranker: B0 → D_new(날짜 있는 형제 리뷰 첨부) → R2 / R2_FULL 이어학습
                                                                   │
        형제 리뷰 시간·텍스트 증거 + RRF 순위 fusion (R2 dev에서 적합) → column normalization → Top-10
```

- 사전학습 모델: `facebook/contriever-msmarco`(revision `abe8c149…`), `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss`(revision `4590c949…`). 모두 고정 revision과 파일 해시로 검증한다.
- 설계 근거와 ablation은 [파이프라인 설계 근거](docs/파이프라인_설계근거_dense_reranker.md)에 있다.

## 저장소 구조

```text
src/review_matching/
  common/       JSON·해시·run 폴더·학습 공통 유틸리티, 제출 CSV 검증
  data/         단계 0: 원본 검증, 전처리, 처리 데이터 로드, train/dev 분할
  retrieval/    단계 1: BM25, Contriever MaxSim Stage 1·2, hybrid 순위, Stage 2 RRF
  reranker/     단계 2: ModernBERT B0, D_new, R2/R2_FULL, 후보 스냅샷, Top-500 확장
  postprocess/  단계 3: 형제 리뷰 증거, fusion calibration, column normalization, 최종 CSV
scripts/        01_preprocess.py … 13_final_submission.py (단계별 진입점), run_all.sh, run_final.sh
configs/        파이프라인이 읽는 설정(산출물 해시 고정 포함)
tests/          합성 데이터 단위 테스트
docs/           재현 안내, 설계 근거, 보고서 근거 설계 문서
reports/        experiments.csv, 보고서가 인용한 Kaggle·ablation 기록, 보고서 원고
environment/    의존성 명세
review/         과제 요구사항과 데이터 검토 기록
data/, reference/, runs/, cache/, dist/   원본·처리 데이터·실행 산출물 (Git 제외)
```

스크립트는 모두 `src/review_matching/`의 같은 구현을 호출하며, 경로는 실행 위치와 무관하게 프로젝트 루트 기준으로 해석한다. `DATA_DIR`, `RAW_DATA_DIR`, `RUNS_DIR` 환경 변수로 위치를 바꿀 수 있다.

## 데이터와 환경

원본 데이터, 처리 데이터, 실행 산출물과 학습된 체크포인트는 GitHub Release [`reproduction-v1`](https://github.com/jskim730/20262R0136DATA30400/releases/tag/reproduction-v1)에 올라가 있다. `scripts/00_release.py`가 필요한 묶음을 받아 `configs/release_assets.json`의 SHA-256으로 검증한 뒤 제자리(`data/`, `runs/`)에 푼다. 모든 단계는 시작 전에 `data/source_manifest.json`으로 `data/raw/` 원본 4개를 다시 검증한다. 같은 매니페스트의 과제 안내 자료(`reference/`)는 파이프라인 입력이 아니어서 재배포하지 않으며, 폴더에 있을 때만 함께 검사한다.

| 묶음 | 내용 | 크기 | 필요한 수준 |
|---|---|---|---|
| `data.tar.gz` | `data/raw/` 원본 4개, `data/processed/` 처리 데이터 | 193MB | 전부 |
| `replay_inputs.tar.gz` | Stage 1 아카이브, test 후보 Top-200/500, R2_FULL 학습 기록, fusion calibration, R2_FULL test 점수 | 223MB | replay, rescore |
| `r2_full_checkpoint.tar.gz` | R2_FULL ModernBERT 체크포인트 | 556MB | rescore |
| `test_sources.tar.gz` | 전체 test Contriever 순위, LambdaMART·BM25 자산 | 297MB | rescore |

사전학습 모델(Contriever, ModernBERT)은 재배포하지 않고 Hugging Face Hub에서 고정 revision으로 받는다.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # GPU는 CUDA 빌드
python -m pip install -r environment/requirements.txt
```

전처리는 HTML/entity/공백 정리 → catalog의 Features/Description 완전 중복과 확실한 장식 제거 → 토크나이저 UNK 위치 기반 표기 정규화 순서다. ID, 정답, 행·리뷰 순서와 metadata를 유지하고 텍스트를 자르지 않는다. `data/processed/`(e5-base-v2 토크나이저로 UNK 위치 탐색)와 `data/processed/contriever/`(Contriever 토크나이저)는 세 JSON이 바이트 단위로 같다. 토크나이저 파일만 사용하며 모델 가중치는 쓰지 않는다. [전처리 기록](reports/preprocessing.md)

## 재현

자세한 입력 배치, 체크포인트 재채점, 전체 학습 순서는 [최종 제출 재현 안내](docs/R2_FULL_재현.md)에 있다.

```bash
python scripts/00_release.py download replay              # 데이터·replay 입력 받기 (약 420MB)
bash scripts/run_final.sh replay --run-id final_replay    # 보관 점수 → CSV, SHA-256 fa1385f4…a513209 검사
```

| 수준 | 받기 | 실행 | 필요 장비 |
|---|---|---|---|
| replay | `download replay` | `run_final.sh replay` | CPU, 수 분 |
| rescore | `download rescore` | `run_final.sh rescore --run-id final_rescore --score-gpus 0 1` | GPU |
| 전체 학습 | `download train` | `bash scripts/run_all.sh` | GPU 여러 장, 수일 |

단위 테스트는 데이터 없이 `python -m unittest discover -s tests`로 실행한다.

## 검증 현황

리팩터링 후 Windows, Python 3.12, PyTorch 2.6.0 CPU에서 보관 산출물과 비교했다.

| 단계 | 확인 내용 | 결과 |
|---|---|---|
| 최종 CSV replay | 보관 점수로 CSV 재생성 | SHA-256 `fa1385f4…` 일치 |
| clean copy replay | Git 파일만 있는 폴더에서 `download replay` → `run_final.sh replay` | SHA-256 `fa1385f4…` 일치 |
| Release 묶음 | `download rescore`(4개 묶음 + ModernBERT 고정 revision), `download train` 후 전처리 단계 | 해시 검증·추출 성공, 처리 데이터 검증 통과 |
| 전처리 | 리팩터링한 코드로 두 설정 모두 원본에서 재생성(Release의 `data/processed/`) | 세 JSON·audit·manifest 바이트 일치 |
| LambdaMART fit | 자산 재생성 | 모델·Stage 2 가중치 바이트 일치, manifest 내용 일치 |
| fusion calibration | R2 dev 점수로 재적합 후 replay | 가중치·온도 차이 ≤ 1e-14, CSV 해시 일치 |
| 겹침 분할 | `fusion.npz` 재생성 | 바이트 일치 |
| dev 후보 스냅샷 | Stage 1 RRF dev Top-200, 5리뷰 dev(Stage 2 RRF) | 바이트 일치 |
| test 후보 | Stage 2 RRF Top-200 / Top-500 | 배열 일치 / 바이트 일치 |
| BM25 | train 전체 Top-100 순위 | 바이트 일치 |
| hybrid dev 순위 | 후보와 BM25 순위 | 바이트 일치 |
| 단위 테스트 | `tests/` 87개 | 통과 |

GPU 단계(Contriever 학습, test 순위 생성, ModernBERT 학습·채점)는 정리 후 다시 실행하지 않았다. 이 단계의 변경은 최종 경로에서 쓰지 않는 분기 삭제와 모듈 이동이며, 난수 소비 순서와 저장 형식은 그대로 두었다.

## 과제 규칙

- 리뷰 원문·요약·재작성본을 외부 LLM이나 API로 보내지 않는다. 모델은 로컬에서 실행한다.
- 테스트 질의의 정답은 사용하지 않는다. column normalization은 테스트 질의 전체의 점수 행렬을 사용하는 transductive 후처리이며, 테스트 질의의 비지도 활용은 담당 교수 확인(2026-11-27)을 받았다.
- 개발 단계에서 금지된 e5-large-v2 모델은 최종 경로에 쓰지 않는다.
- 과제 요구사항 검토는 [검토 문서](review/과제_요구사항과_데이터_검토.md)에 있다.

## Release 묶음 갱신 (관리자용)

```bash
python scripts/00_release.py build          # dist/release/에 묶음 생성, configs/release_assets.json에 SHA-256 기록
```

묶음은 정렬된 파일 목록과 고정 timestamp로 만들어 같은 입력에서 같은 해시가 나온다. GitHub에서 `reproduction-v1` 태그로 Release를 만들고 `dist/release/`의 파일 4개를 첨부한다.

## 기록

- [실험 기록](reports/experiments.csv): 모든 제출·개발 실험의 config, seed, 데이터 해시, 점수.
- [Kaggle 결과 기록](reports/dnew_r2full_kaggle_20261204.json): 최종 제출과 비교 실험.
- 개발 중 사용한 탐색 코드, notebook, 중간 문서는 저장소 이력(commit `5d73d4f` 이전)에 남아 있다.
