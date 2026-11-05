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

새 dense baseline은 **확정 전처리 데이터 + frozen E5-large-v2의 개별 리뷰 벡터**다.
AWS에서는 [E5-large 임베딩 노트북](notebooks/03_e5_large_embeddings.ipynb)을 Run All 한다.
환경 검사·필요한 의존성 설치·32행 smoke·GPU batch 측정·전체 인코딩·결과 검증을 포함한다.
catalog는 `[50000,1024]`, 리뷰는 `[N,5,1024]`로 저장한다. max/top2/top3/mean 선택은 후속 실험이다.
호환성용 정규화 평균 `queries.npy`도 저장하지만 집계 방식을 확정한 것은 아니다.
기존 Base/BGE 노트북과 config는 재현·비교용으로 보존한다.

확정 전처리 데이터의 E5-large 전체 임베딩은 AWS에서 생성해 로컬 검증까지 완료했다.
같은 벡터의 mean/max/top2/top3 전체 개발 비교도 완료했으며,
[비교 보고서](reports/dense_e5_large_20261105.md)에 결과와 검증 기록이 있다.
현재 제공한 run을 사용하면 재인코딩이 필요 없고, LTR 후보 캐시는 새 벡터로 생성해야 한다.
기존 raw 임베딩·캐시·학습 결과·제출 CSV는 과거 실험으로 보존하며 새 실험 입력으로 재사용하지 않는다.

새 환경에서 임베딩을 재현할 때의 명령은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed
```

L4에서는 native BF16을 자동 선택하며 pooling/저장은 FP32다. 실제 정밀도와 길이 구간별
처리량·batch/VRAM 측정은 run에 기록한다. FP32 비교는 GPU config의 precision을 바꾼 별도 run으로 한다.
이후 dense/LTR 기본 config는 `encoder_e5_large_processed`의 `encoder_artifacts.json`을 검증한다.
후보 생성·MLP 학습과 검색 집계 방식 비교는 이번 임베딩 노트북에서 실행하지 않는다.
[Dense 실행 안내](docs/Dense_검색_실행방법.md), [LTR 실행 안내](docs/LTR_실험과_AWS_실행.md),
[AWS 시작 안내](docs/AWS_작업_시작하기.md)를 참고한다. 새 E5-large 벡터의 MLP 학습은 아직 실행하지 않았다.
`scripts/run_final.sh`는 아직 최종 제출 재현용으로 구현되지 않았다. GitHub/Kaggle 업로드는 사용자가 한다.

과거 성능 기록은 입력 조건과 함께 보존한다. 로컬 개발/OOF 지표는 Kaggle 점수가 아니다.

| 입력 / 방법 | 로컬 R@10 | Kaggle R@10 (사용자 보고) | 기록 |
|---|---:|---:|---|
| raw / tuned BM25 | 0.39410 | 0.41957 | [BM25](reports/bm25_kaggle_20261103.md) |
| 초기 cleaning / 같은 BM25 | 0.39530 | 0.42088 | [cleaning](reports/bm25_cleaned_kaggle_20261104.md) |
| 확정 전처리 / 같은 BM25 | 0.39675 | 미측정 | [고정 파라미터 비교](reports/bm25_v3_fixed_20261104.md) |
| 확정 전처리 / frozen E5-large Top-2 | 0.49105 | 미측정 | [집계 비교](reports/dense_e5_large_20261105.md) |
| raw / frozen E5 Top-2 | 0.47495 | 0.49561 | [Dense](reports/dense_kaggle_20261104.md) |
| raw / LambdaMART 15 leaves | 0.54805 (5-fold OOF) | 미측정 | [LTR](reports/lambdamart_cpu_20261104.md) |

2026-11-06 확정 전처리 BM25와 E5-large Top-2의 전체 테스트 제출 CSV를 생성·검증했다.
[제출 파일과 재현 명령](reports/submissions_processed_20261106.md)을 참고한다. 두 조건의 Kaggle 점수는 아직 미측정이다.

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
scripts/                   환경 점검과 추후 최종 재현 진입점
environment/               검증한 의존성·환경 기록
runs/<run_id>/             실행별 로그·checkpoint·예측 (Git 제외)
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

로컬 Git 저장소만 초기화했다. 원격 연결·staging·commit·push는 수행하지 않았다.
2026-10-28 확인 당시 GitHub 저장소는 비공개이며 비어 있었다.

PowerShell에서 최초 한 번:

```powershell
Set-Location 'C:\Users\carpe\Final project'
git remote add origin https://github.com/jskim730/20262R0136DATA30400.git
git remote -v
git status --short
git add .
git diff --cached --stat
git diff --cached
git commit -m "Initialize project workspace and data audit"
git push -u origin main
```

`git add`는 올릴 변경을 선택하고, `git commit`은 로컬 이력을 만든다.
**`git push`를 실행해야 GitHub에 업로드된다.** 위 명령은 사용자가 직접 실행할 안내다.

이후 작업:

```powershell
git status --short
git diff
git add .
git diff --cached --stat
git commit -m "Describe the actual change"
git push
```

일부 파일만 올리려면 `git add .` 대신 `git add 파일경로 ...`를 사용한다.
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
- 제외: 원본 데이터·교수님 자료, 가공 데이터, `runs/`, 모델 가중치,
  cache, 가상환경, machine-specific 환경 기록, 인증정보.
- notebook 저장 전 출력에 리뷰 원문이나 인증정보가 없는지 확인한다.
  `.gitignore`는 notebook 내부의 출력 셀을 지우지는 않는다.
- 최종 재현에 필요한 큰 모델·중간 파일은 외부 저장 위치와 다운로드 링크·해시를
  README에 추가해야 한다. 로컬 `runs/`의 과거 실험 파일은 코드 ZIP에 포함되지 않는다.

실험은 `runs/<run_id>/`마다 config·seed·Git commit·코드/데이터 해시·환경·결과를 남긴다.
BM25의 첫 전체 실행은 작은 요약을 `reports/experiments.csv`에 수동으로 기록했다.
인코더 실행도 독립적인 runs 폴더에 기록한다. 성능 register는 수동으로 관리하며 학습은 별도 LTR 진입점으로 실행한다.

과제 규칙은 [검토 문서](review/과제_요구사항과_데이터_검토.md)에 있다.
리뷰 원문·요약·재작성본은 외부 LLM에 보내지 않는다.

## E5-large LoRA 파인튜닝

`notebooks/06_e5_large_lora.ipynb`은 리뷰 Top-2 상품 검색의 listwise loss와 부모 조건부
카테고리 보조 MLP를 함께 학습한다. `configs/lora_e5_large.json`에서 head/LoRA/loss/batch를
설정하고, `category.enabled=false`로 LoRA 단독 비교를 실행할 수 있다.
기본 실행은 32-query smoke이며 전체 학습은 새 run ID와 full 설정을 사용한다.
기존 frozen/LTR run을 덮어쓰지 않는다.

로컬 `python scripts/lora.py prepare`로 만든 `runs/lora_e5_large_prepared/`를 AWS로 옮기면
기존 임베딩 전체를 다시 업로드할 필요가 없다. 데이터 원본/전처리 파일은 별도로 필요하다.
실행 순서, 선택한 head의 근거, 분할, checkpoint 재개와 결과 다운로드는
[LoRA 학습 안내](docs/E5_large_LoRA_학습.md)에 정리했다.
