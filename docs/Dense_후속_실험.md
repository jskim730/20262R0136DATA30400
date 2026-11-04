# Frozen E5 후속 진단과 통제 실험

현재 기본 입력은 `data/processed/`의 확정 전처리 데이터다. 먼저
`python scripts/preprocess.py`로 생성·검증한다. 원본 E5 벡터와 기존 raw 후보 캐시·학습
결과는 과거 기록으로 보존하며 새 입력과 섞어 쓰지 않는다. 새 전체 인코딩은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_base_v2.json --full --run-id encoder_processed
```

현재 config는 이 run의 `encoder_artifacts.json`을 사용한다. 아래 과거 run 경로나 성능은
당시 입력 조건의 기록이며 새 전처리 데이터의 결과가 아니다. 후보 캐시와 학습 결과도
새 run으로 재생성해야 한다. 원본·이전 결과는 덮어쓰지 않는다.

## 2026-11-04 우선순위 변경

사용자 결정에 따라 Top-2 Kaggle 0.49561을 zero-shot dense 기준선으로 유지하고,
Top-3 추가 제출은 진행하지 않는다. 아래 재인코딩/통합 입력 실험은 후보 계획으로 보존한다.
다음 우선 작업은 **현재 임베딩을 고정한 hybrid 결합과 LTR의 필요성 비교**이며,
전처리/encoder 변경은 그 효과와 분리해 결정한다. 상세 프로토콜과 판단 기준은
[Hybrid/LTR 실험 계획](Hybrid_LTR_실험계획.md)을 따른다.

## 구현·실행한 단계

- `scripts/check_dense_lengths.py`: 동일 revision의 로컬 tokenizer와 기존 정답 순위로
  개별/통합 리뷰 길이, 상품 필드 보존율, 교차 그룹별 성능을 측정한다.
- `scripts/check_dense_topm.py`: 기존 Top-2에 대해 아직 비교하지 않은 Top-3·Top-4 평균을
  동일 4,000개와 전체 20,000개 개발 쿼리에서 추가 비교한다. 전체 상품에 exact search한다.
- 새 벡터나 학습 모델은 만들지 않는다. 원본·기존 run의 후보/summary/config는 보존한다.

```powershell
& .\.venv\Scripts\python.exe scripts/check_dense_lengths.py --config configs/dense_length_diagnostics.json
& .\.venv\Scripts\python.exe scripts/check_dense_topm.py --config configs/dense_topm_refinement.json
```

매 실행은 새 run ID로 저장한다. 이미 존재하는 `--run-id`를 재사용하면 실패한다.
실행 코드/설정 snapshot·입력 해시·환경·seed 42·출력 해시를 기록한다.
보고서와 생성 배열에는 원본 리뷰/상품 본문을 포함하지 않는다.

현재 길이 진단의 tokenizer 경로는 `tmp/e5_tokenizer_pinned/`다. 다음 공개 파일을
`intfloat/e5-base-v2`, revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`에서 확보했다.
`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`, `config.json`.
각 파일의 크기·SHA-256, model_id/revision을 `download_manifest.json`에 기록하고 검증한다.
이 manifest는 진단 run의 `runtime.json`에도 보존된다. 새 환경에서는 이 폴더와 manifest를
복사하거나 동일 revision 파일을 받아 manifest를 생성한 뒤 config의 경로를 지정한다.
실제 분석에서는 `local_files_only=True`로 읽으며 원문을 네트워크로 전송하지 않는다.

길이 집계는 원래 encoder의 catalog/train/test token_stats와 완전히 일치해야 한다.
필드/리뷰별 보존율은 실제 truncation 결과의 offset으로 계산하므로 끝의 SEP도 반영한다.
관측된 길이 그룹 간 성능 차이는 인과 효과로 해석하지 않는다.

## 다음 재인코딩 실험: 계획 단계

아래 TQ/TP/TQP의 chunk 인코딩 runner는 아직 구현·실행하지 않았다.
현재 frozen 벡터와 동일 모델/revision, prefix, mean token pooling, float32를 고정하고 비교한다.

| 조건 | 리뷰 | 상품 |
|---|---|---|
| T0 | 보존된 원래 벡터 | 보존된 원래 벡터 |
| TQ | 긴 리뷰만 chunk 후 리뷰당 벡터 1개로 결합 | 원래 벡터 |
| TP | 원래 벡터 | 긴 상품만 chunk 후 상품당 벡터 1개로 결합 |
| TQP | TQ에서 만든 벡터 재사용 | TP에서 만든 벡터 재사용 |

- 짧은 입력은 기존 벡터를 그대로 재사용하고 원래 run은 덮어쓰지 않는다.
- 처음에는 비중첩 token chunk를 사용한다. prefix/special token을 포함해 각 입력을 512 이하로 만든다.
- Chunk 벡터는 고유 내용 토큰 수로 가중 평균하고 다시 L2 정규화한다.
  리뷰당 1개, 상품당 1개라는 검색 구조를 유지해 다중 벡터 검색의 효과를 섞지 않는다.
- TQ는 학습 리뷰 1,249개(쿼리 983개), TP는 전체 카탈로그의 긴 상품 5,630개가 대상이다.
  정답 상품 2,078개만 바꾸는 처리는 금지한다. 후보 변화는 모든 쿼리에 영향을 줄 수 있다.
- 우선 고정 4,000개로 조건을 비교하고 주요 조건을 전체 20,000개에서 확인한다.
- 같은 후보 공간·점수 결합·평가 metric을 유지하고 새 적중/새 실패·길이 교차 그룹도 비교한다.
- 테스트 1,603개 긴 리뷰의 새 인코딩은 로컬 조건을 선택한 뒤 생성해 별도 제출 run에 저장한다.

현재 작업 호스트는 CPU PyTorch 환경이다. 대량 재인코딩 실행 시간/메모리는 아직 측정하지 않았다.
GPU에서 실행한다면 모델 revision과 기존 출력의 재현 오차를 먼저 확인한다.

## 통합 리뷰 비교: 계획 단계

개별 리뷰 vs 통합 입력을 비교할 때 원래 순서 concat과 balanced concat을 함께 둔다.
단순 concat은 학습 31.515%, 테스트 33.186%에서 잘리며, 마지막 리뷰의 전체 토큰 보존율은
학습 49.424%, 테스트 46.334%다. 짧아서 concat이 잘리지 않는 학습 13,697개의 결과도 따로 기록한다.
총 내용 토큰 예산을 맞춘 비교를 추가해야 구조와 입력 예산의 차이를 구분할 수 있다.

관련 결과: [토큰 진단](../reports/dense_lengths_20261104.md),
[네 방식 기준선](../reports/dense_four_methods_20261104.md),
[사용자 보고 Kaggle 점수](../reports/dense_kaggle_20261104.md).

Top-m 후속 결과는 [Top-3·Top-4 비교](../reports/dense_topm_20261104.md)에 있다.
Top-3의 전체 R@10은 47.890%로 Top-2보다 +0.395%p지만, paired 95% 구간이
[-0.025, +0.820]%p이고 선별 쿼리에서는 순서가 반대다. 결과와 생성 CSV는 보존하며 추가 제출하지 않는다.
