# DATA304 Final Project — Review-to-Product Matching

GitHub: <https://github.com/jskim730/20262R0136DATA30400>

확정 전처리 데이터는 `data/processed/`의 catalog, train_gold, test_queries다.
개발 중 사용한 v3와 세 JSON의 내용·파일 해시가 동일하며, 앞으로는 버전 접미사 없이 사용한다.
BM25, E5/BGE 인코딩, dense 검색, LTR 후보 생성·학습은 모두 이 데이터를 기본으로 읽는다.

원본은 `data/raw/`와 `reference/`에 보존한다. 전처리는 Python rule-based 단일 진입점으로
재현하며, 원문·요약·재작성본을 외부 LLM에 보내지 않는다.

```bash
python -m pip install -r environment/requirements-preprocessing.txt
python scripts/preprocess.py --download-tokenizer
```

최초 생성은 **Python 3.12 / Unicode 15.0.0**과 고정 의존성이 필요하다. tokenizer 5개 파일만
고정 revision에서 준비하며 파일별 SHA-256을 확인한다. 이미 로컬 파일이 있으면
`python scripts/preprocess.py`만 실행한다. 생성한 데이터는 Python 3.10+ 검색/학습 환경에서도 읽는다.

규칙·입출력 해시는 `configs/preprocessing.json`에 있다. HTML/entity/공백 정리 → catalog의
Features/Description 완전 중복 및 확실한 장식 제거 → E5 UNK 위치 기반 표기 정규화를 적용한다.
모호한 이모지나 미등록 단어를 일괄 삭제하지 않는다. ID, 정답, 행/리뷰 순서와 metadata를
유지하고, 길이 제한에 맞춰 저장 텍스트를 자르지 않는다. 긴 광고·기업 소개의 의미 기반 제거는
이번 확정 규칙에 포함하지 않는다. [생성 기록](reports/preprocessing.md)과
[기본 입력 전환 기록](reports/preprocessing_finalization_20261105.md)을 참고한다.

기존 정상 출력은 해시 검증 후 재사용한다. 독립 재현은 다음과 같이 별도 경로에서 한다.

```bash
python scripts/preprocess.py --output-dir data/reproduction --report-stem reports/preprocessing_reproduction
```

현재 기본 BM25 설정은 `configs/bm25.json`이다(k1=8, b=1, log query weighting,
카탈로그 DF 비율 0.5 초과 단어 제외, 네 상품 필드). 전체 개발 평가:

```bash
python scripts/bm25.py --datasets train_gold --full
```

`--full`만 지정하면 test CSV도 만든다. 기본 `--limit 32`는 전체 catalog를 쓰는 smoke 실행이다.
튜닝은 수행하지 않았으며, 재실험은 새로운 run과 명시적인 전처리 데이터 기준선으로 진행한다.

## Contriever 검색과 평가

새 학습 경로는 `data/processed/contriever/`와 Contriever MaxSim을 사용한다.
Contriever 토크나이저로 생성한 catalog, train_gold, test_queries는 기존 출력과 해시가 일치한다.
[전처리 검증](reports/preprocessing_contriever_20261114.md)과 [MaxSim 실행 안내](docs/Contriever_MaxSim_Curriculum.md)를 참고한다.

```bash
python scripts/contriever_maxsim_server.py --check-data
python scripts/zeroshot_biencoder.py --check-data --models contriever
```

E5 v2와 Qwen reranker의 과거 실험 결과와 설정을 보존한다. E5 v2의 주요 임베딩, LTR 캐시, LoRA 가중치는 정리했다.
새 Dense·LTR 실험에는 사용할 인코더와 호환되는 임베딩을 명시한다.
[Qwen 파일럿 결과](reports/qwen_zeroshot_v2_pilot_20261109.md)를 참고한다.

## 최종 제출 재현

R2_FULL epoch 1의 Stage 2 RRF Top-500 후보에 fusion과 column normalization(strength 3)을 적용한 설정은 사용자 보고 Kaggle Recall@10 **0.85768**을 기록했다. 저장 점수로 CSV를 재현하거나 체크포인트로 다시 채점하는 공통 진입점은 `scripts/run_final.sh`다.

```bash
bash scripts/run_final.sh replay --run-id final_replay
```

결과는 `runs/final_replay/submission.csv`에 저장된다. 환경 설치, 별도로 배치할 자산, GPU 채점 명령과 SHA-256은 [R2_FULL 재현 안내](docs/R2_FULL_재현.md)에 있다.

## 과거 실험 기록

과거 성능 기록은 입력 조건과 함께 보존한다. 로컬 개발/OOF 지표는 Kaggle 점수가 아니다.

| 입력 / 방법 | 로컬 R@10 | Kaggle R@10 (사용자 보고) | 기록 |
|---|---:|---:|---|
| raw / tuned BM25 | 0.39410 | 0.41957 | [BM25](reports/bm25_kaggle_20261103.md) |
| 초기 cleaning / 같은 BM25 | 0.39530 | 0.42088 | [cleaning](reports/bm25_cleaned_kaggle_20261104.md) |
| 확정 전처리 / 같은 BM25 | 0.39675 | 0.42149 | [고정 파라미터 비교](reports/bm25_v3_fixed_20261104.md) |
| 확정 전처리 / frozen E5-large Top-2 | 0.49105 | 0.51082 | [집계 비교](reports/dense_e5_large_20261105.md) |
| 확정 전처리 / E5-large LoRA Top-3 | 0.61340 | 0.62856 | [제출 기록](reports/submissions_processed_20261106.md) |
| 확정 전처리 / LoRA Top-3 80% + BM25 20%, 쿼리별 Min-Max | 0.65720 | **0.66602** | [제출 기록](reports/submissions_processed_20261106.md) |
| raw / frozen E5 Top-2 | 0.47495 | 0.49561 | [Dense](reports/dense_kaggle_20261104.md) |
| raw / LambdaMART 15 leaves | 0.54805 (5-fold OOF) | 미측정 | [LTR](reports/lambdamart_cpu_20261104.md) |

2026-11-06 확정 전처리 BM25와 E5-large Top-2의 전체 테스트 제출 CSV를 생성·검증했다.
[제출 기록](reports/submissions_processed_20261106.md)에 각 CSV의 해시, 재현 명령, 사용자 보고 Kaggle 점수를 연결했다.

과거 개발 단계 코드·config·manifest는 `runs/preprocessing_transition_20261104/`에 보관했다.
현재 전처리를 실행할 때 이 보관본이나 이전 버전 데이터는 필요 없다.

## 구조

```text
reference/                 교수님 제공 PDF·dummy notebook (Git 제외)
data/raw/                  제공 JSON 3개·taxonomy 원본 (Git 제외)
data/processed/            확정 전처리 JSON·manifest·규칙 snapshot (Git 제외)
data/source_manifest.json  원본 7개 파일의 크기·SHA-256
review/                    요구사항·데이터 감사 기록과 스크립트
review/archive/            정리 전 검사 결과 보존
src/review_matching/       공통 경로·입력 검증·인코더·BM25·실행 기록
configs/                   공통 seed·경로, 이후 실험 설정
notebooks/                 환경 검사·데이터 검사·실험 실행 노트북
scripts/                   환경 점검과 최종 제출 재현 진입점
environment/               검증한 의존성·환경 기록
runs/<run_id>/             실행별 로그·checkpoint·예측 (Git 제외)
logs/                      머신별 실행·수집 로그 (Git 제외)
dist/                      코드 ZIP·서버에서 가져온 아카이브 (Git 제외)
reports/                   실험 요약표·그림·최종 보고서
```

로컬 폴더 이름은 `Final project`여도 된다. GitHub 저장소 이름은 과제에서 지정한
`20262R0136DATA30400`을 사용한다.

## 데이터와 실행 환경

제공된 `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`를
`data/raw/`에 둔다. Git clone에는 원본 데이터가 포함되지 않는다.
수업의 [제공 데이터 링크](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing)
또는 보유한 원본을 사용하며, 다운로드 권한은 별도로 필요할 수 있다.
파일을 편집하지 않고 `data/source_manifest.json`의 해시로 검증한다.

Python 3.10+로 루트에서 실행한다. 현재 감사·환경 도구는 표준 라이브러리만 필요하다.

```bash
python review/audit_data.py --summary
python scripts/check_environment.py --output environment/runtime.local.json
```

현재 Windows PC의 검증된 Python을 직접 사용하는 PowerShell 명령:

```powershell
& "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" review/audit_data.py --summary
```

`DATA_DIR`는 전처리 데이터, `RAW_DATA_DIR`는 원본, `RUNS_DIR`는 실행 결과 경로를 바꾼다. 상대경로는 프로젝트 루트 기준이다.
감사 도구는 `--data-dir`도 지원한다. `reference/`의 자료가 없는 AWS에서는
해당 자료 검사만 생략했다고 표시한다. 데이터 4개는 반드시 필요하다.

AWS Notebook instance에서는 `/home/ec2-user/SageMaker/20262R0136DATA30400/`에,
Studio JupyterLab에서는 해당 space의 보존 홈에 프로젝트를 둔다. 원본 데이터는 별도로 배치한다.
사용할 kernel에서 notebook 00과 01을 실행한 뒤, 02에서 GPU/PyTorch를 확인하고
`environment/requirements-encoder.txt`를 설치한다. 03에서 인코더를 실행한다.
로컬 CPU 검증과 AWS 실행 검증은 별개이며, AWS kernel은 아직 확인하지 않았다.
`setup_environment.sh`는 점검만 한다. notebook subprocess는 `sys.executable`을
사용해 kernel과 실행 interpreter를 맞춘다.

Notebook instance의 중지·재시작 간 보존 경로는 `/home/ec2-user/SageMaker`다. 중요한 결과는
인스턴스 수명과 별도로 백업한다.
[AWS 저장소 설명](https://docs.aws.amazon.com/sagemaker/latest/dg/encryption-at-rest-nbi.html)

## 직접 GitHub에 푸시하기

`origin`이 설정된 프로젝트 루트에서 변경 내용을 확인한 뒤 사용자가 직접 커밋하고 푸시한다.

```powershell
Set-Location 'C:\Users\carpe\Final project'
git remote -v
git status --short
git add --dry-run --all
git add --all
git diff --cached --stat
git diff --cached --check
git commit -m "Organize experiment code and reproduction instructions"
git push origin main
```

일부 파일만 올리려면 `git add --all` 대신 `git add -- 파일경로 ...`를 사용한다.
다른 곳에서 원격 commit을 만들어 push가 거절되면 강제로 덮어쓰지 말고 원격 변경을
먼저 확인·통합한다. AWS에서 수정한 파일도 먼저 commit/push하고 로컬에서 pull하여
같은 파일을 양쪽에서 따로 덮어쓰는 일을 피한다.

작성자 정보가 없다는 오류가 날 때만 본인 값을 설정한다.

```powershell
git config user.name "YOUR_NAME"
git config user.email "YOUR_GITHUB_EMAIL"
```

GitHub 인증은 Git이 안내하는 로그인 흐름에서 직접 완료한다.
이 프로젝트는 commit/push 자동 실행 스크립트를 포함하지 않는다.
[GitHub 공식 최초 업로드 안내](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

## Git 관리 범위

- 포함: 코드, notebook 코드·설명, config, 환경 명세, 감사 통계, 해시 목록,
  실험 요약, 보고서 원본과 필요한 그림.
- 제외: 원본 데이터·교수님 자료, 가공 데이터, `runs/`, `logs/`, `dist/`,
  모델 가중치, cache, 가상환경, 머신별 환경 기록, 인증정보.
- notebook 저장 전 출력에 리뷰 원문이나 인증정보가 없는지 확인한다.
  `.gitignore`는 notebook 내부의 출력 셀을 지우지는 않는다.
- 별도 머신에서 재현할 때는 원본 데이터와 해당 실행의 입력·산출물을 함께 옮긴다.
  R2_FULL에 필요한 로컬 파일과 해시는 [재현 안내](docs/R2_FULL_재현.md)에 정리했다.

실험은 `runs/<run_id>/`마다 config·seed·Git commit·코드/데이터 해시·환경·결과를 남긴다.
BM25의 첫 전체 실행은 작은 요약을 `reports/experiments.csv`에 수동으로 기록했다.
인코더 실행도 독립적인 runs 폴더에 기록한다. 성능 register는 수동으로 관리하며 학습은 별도 LTR 진입점으로 실행한다.

과제 규칙은 [검토 문서](review/과제_요구사항과_데이터_검토.md)에 있다.
리뷰 원문·요약·재작성본은 외부 LLM에 보내지 않는다.

## DeBERTa query category 분류와 SSL

`notebooks/12_query_category_deberta_ssl_colab.ipynb`에서 리뷰 5개만으로 category path를 예측한다.
DeBERTa-v3-large 계층 분류기를 18,000 train / 2,000 validation으로 학습하고,
미라벨 query 19,858개에 pseudo-labeling과 consistency 학습을 적용한다.
validation은 체크포인트·round 선택용 개발 데이터이며 독립 holdout 결과가 아니다.

로컬 `scripts/prepare_query_category_ssl_colab.py`로 생성한 `runs/query_category_ssl_colab_upload.zip`을
Drive에 올린 뒤 smoke/full 순서로 실행한다. 설정, 재개와 query 예측 export는
[Query SSL 안내](docs/Query_category_SSL_Colab.md)에 정리했다.

## 기존 dense query category 진단

동결 E5 retrieval LoRA에서 category를 입력 앞에 붙이거나 벡터를 혼합한 결과는
[비교 보고서](reports/query_category_dense_v1_analysis_20261110.md)에 남아 있다.
