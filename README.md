# DATA304 Final Project — Review-to-Product Matching

GitHub: <https://github.com/jskim730/20262R0136DATA30400>

현재 상태는 **데이터 검사, 인코더 실행 코드, 독립적인 BM25 검색 기준선**이다. E5/BGE 후보 adapter와
리뷰별/concat 입력 비교를 지원한다. BM25는 CPU 검색·로컬 평가·테스트 CSV 생성을 지원한다.
최종 모델 선택, dense 검색, 학습, 하이브리드·reranker는 아직 없다.
`scripts/run_final.sh`는 미구현 상태를 알리고 종료한다.

처음 AWS에서 시작할 때는 **[AWS 작업 시작하기](docs/AWS_작업_시작하기.md)**를 따른다.
코드 ZIP 또는 Git clone → 원본 데이터 4개 배치 → notebook 00, 01, 02, 03 순서다.
[인코더 구현 범위와 미확정 사항](docs/인코더_구현범위.md)도 함께 확인한다.
[로컬 검증 기록](docs/인코더_검증기록.md)은 실제 모델의 검색 성능 검증과 구분한다.

BM25는 encoder/AWS 실험 없이 실행할 수 있다. [BM25 기준선 설명](docs/BM25_기준선.md)을
참고해 `python scripts/bm25.py --full`로 전체 카탈로그 검색·정답 데이터 평가·테스트 CSV를
생성한다. 의존성은 `environment/requirements-bm25.txt`, 노트북은
`notebooks/04_bm25_baseline.ipynb`다. 테스트의 실제 Recall@10은 Kaggle 제출 후 확인한다.
[2026-11-02 실제 실행 기록](reports/bm25_baseline_20261102.md): 정답 데이터 20,000개에서
BM25 Recall@10 0.17415, 테스트 19,858개 CSV 생성·검증 완료. Kaggle 점수는 미확인이다.

[2026-11-03 BM25 단독 개선](reports/bm25_improvement_20261103.md)에서 쿼리 가중치,
상품 필드, k1/b, 카탈로그 기반 고빈도 단어 필터를 비교했다. 정답 데이터 20,000개에서
선택된 조건의 **로컬 개발 Recall@10은 0.39410**, Recall@100은 0.75845다.
옵션 선택에 사용한 데이터의 점수이며 독립 holdout이나 Kaggle 점수가 아니다.
2026-11-03 사용자가 보고한 해당 조건의 **Kaggle Recall@10은 0.41957**이다.
제출 파일 해시와 보고 출처는 [Kaggle 결과 기록](reports/bm25_kaggle_20261103.md)에 보존했다.
최종 선택 config만 재현하려면 다음 명령을 실행한다(GPU/모델 다운로드 불필요).

```bash
python scripts/bm25.py --config configs/bm25_best_local_20261103.json --full
```

모든 실험을 재개하거나 조건을 비교하는 방법은 [BM25 개선 실행 방법](docs/BM25_개선_실행방법.md)을 따른다.
최종 전처리를 고정한 k1/b 조합 및 k1=8의 b 추가 비교는
[k1/b 통제 비교](reports/bm25_kb_interaction_20261103.md)에 별도로 기록한다.

## 구조

```text
reference/                 교수님 제공 PDF·dummy notebook (Git 제외)
data/raw/                  제공 JSON 3개·taxonomy 원본 (Git 제외)
data/processed/            앞으로 생성할 가공 데이터 (Git 제외)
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

Python 3.11+로 루트에서 실행한다. 현재 감사·환경 도구는 표준 라이브러리만 필요하다.

```bash
python review/audit_data.py --summary
python scripts/check_environment.py --output environment/runtime.local.json
```

현재 Windows PC의 검증된 Python을 직접 사용하는 PowerShell 명령:

```powershell
& "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" review/audit_data.py --summary
```

`DATA_DIR`/`RUNS_DIR`로 경로를 바꿀 수 있다. 상대경로는 프로젝트 루트 기준이다.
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
  README에 추가해야 한다. 아직 그런 결과 파일은 없다.

실험은 `runs/<run_id>/`마다 config·seed·Git commit·코드/데이터 해시·환경·결과를 남긴다.
BM25의 첫 전체 실행은 작은 요약을 `reports/experiments.csv`에 수동으로 기록했다.
인코더 실행도 독립적인 runs 폴더에 기록한다. 성능 register 자동 갱신과 학습 코드는 아직 없다.

과제 규칙은 [검토 문서](review/과제_요구사항과_데이터_검토.md)에 있다.
리뷰 원문·요약·재작성본은 외부 LLM에 보내지 않는다.
