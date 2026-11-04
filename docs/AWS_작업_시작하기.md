# AWS에서 프로젝트 시작하기

이 프로젝트는 **로컬에서 공통 코드를 수정하고, AWS Jupyter에서 GPU 실험을 실행**한다.
데이터는 AWS 프로젝트 폴더에 한 번 배치하고, 노트북은 단계별 실행과 결과 확인에 쓴다.
새 실험마다 모델 코드를 노트북에 복사하지 않는다. GitHub 업로드는 사용자가 직접 한다.

## 1. AWS 화면 열기

수업에서 배정한 계정·리전·리소스를 사용한다. 현재 채팅에서는 AWS 로그인/리소스와
kernel을 확인하지 않았으며, 인스턴스를 생성하거나 시작하지 않았다.

- SageMaker AI → **Notebook instances**에 배정된 인스턴스가 있으면 해당 인스턴스의
  **Open JupyterLab** 또는 **Open Jupyter**를 연다. 프로젝트 보존 위치는
  `/home/ec2-user/SageMaker/20262R0136DATA30400/`이다.
- 수업 안내가 **Studio**라면 배정된 domain/profile로 들어가 **JupyterLab space**를 연다.
  일반적인 프로젝트 위치는 `/home/sagemaker-user/20262R0136DATA30400/`이다.
  실제 홈과 배정된 스토리지는 Terminal에서 `pwd`로 확인한다.
- 배정된 항목이 보이지 않으면 리전과 수업 안내를 확인한다. 새 domain/IAM role/유료 리소스를
  임의로 만들 필요는 없다. 처음에는 배정된 환경을 찾는 것이 우선이다.

사용자가 알려준 사양은 `ml.g6.2xlarge`, NVIDIA L4 24GB, RAM 32GiB, disk 50GB다.
실제 사용 가능한 GPU는 `00_environment_check.ipynb`로 확인한다.

## 2. 프로젝트 코드 올리기: 처음에는 ZIP도 가능

현재 로컬 프로젝트의 `dist/review_matching_code_*.zip`에는 코드와 노트북만 들어 있다.
원본 데이터, reference, 모델 가중치, 실행 결과, 가상환경, 인증정보는 포함하지 않는다.

1. JupyterLab의 왼쪽 파일 창에서 보존할 위치를 연다.
2. **Upload Files**로 코드 ZIP을 올린다.
3. Launcher → Terminal을 열고 해당 위치로 이동한다.
4. ZIP 파일명을 실제 업로드한 이름으로 바꿔 아래 명령을 실행한다.

```bash
python -m zipfile -e review_matching_code_YYYYMMDD.zip .
```

압축을 풀면 `20262R0136DATA30400/` 폴더가 생긴다. **이미 프로젝트가 있는 위치에는
ZIP을 다시 풀어 덮어쓰지 않는다.** 이후 동기화는 아래 Git 방법을 사용하거나, 변경한 코드
파일만 내용 확인 후 교체한다. 새 ZIP을 비교할 때는 별도 폴더에 푼다.

GitHub에 코드를 직접 push한 뒤에는 ZIP 대신 Jupyter Terminal에서 clone할 수 있다.

```bash
git clone https://github.com/jskim730/20262R0136DATA30400.git
```

private 저장소는 본인이 Git 인증을 완료해야 한다. 토큰을 notebook 코드나 채팅에 붙이지 않는다.
ZIP 방식은 Git 인증 없이 시작할 수 있다. ZIP과 clone 두 방법 중 하나로 같은 폴더 구조를 만든다.

## 3. 데이터는 한 번만 배치

AWS의 `20262R0136DATA30400/data/raw/`를 열어 다음 네 원본을 업로드한다.

```text
catalog.json
train_gold.json
test_queries.json
category_taxonomy.txt
```

로컬 위치는 `C:\Users\carpe\Final project\data\raw\`다. 업로드 후 `01_data_check.ipynb`가
크기·SHA-256·스키마를 검사한다. 외부 LLM 서비스로 리뷰를 전송하는 동작은 없다.
수업 PDF와 dummy notebook은 인코더 자체에는 필요하지 않다. 전처리·dense·LTR의
전체 원본 검증을 AWS에서 수행하려면 manifest의 `reference/final_project.pdf`,
`reference/final_project_tutorial class.pdf`, `reference/dummy_baseline.ipynb`도 동일 경로에 둔다.
이 도구들은 현재 원본 7개 전체를 확인하며, 누락 시 실행을 중단한다.

## 3.1. 확정 전처리 데이터 준비

인코딩·검색·학습의 기본 입력은 `data/processed/`다. 원본 4개를 배치한 뒤,
manifest의 reference 원본 3개까지 배치하고, Python 3.12 / Unicode 15.0.0 전처리 환경에서 다음을 실행한다.

```bash
python -m pip install -r environment/requirements-preprocessing.txt
python scripts/preprocess.py --download-tokenizer
```

고정 revision/hash의 tokenizer 파일만 내려받는다. 원문은 외부로 전송하지 않는다.
AWS 학습 kernel이 Python 3.10이면 그 kernel은 유지하고 별도 Python 3.12 환경에서
생성하거나, 로컬의 완성된 `data/processed/` 전체를 AWS 같은 경로로 복사한다.
원본은 provenance 검증을 위해 계속 필요하다. 이미 생성한 데이터는 패키지 재설치 없이
공유 loader가 manifest·데이터 해시·metadata를 확인하여 읽는다.
`DATA_DIR`는 전처리 데이터, `RAW_DATA_DIR`는 원본 경로를 뜻한다.

기존 raw E5 벡터/후보 캐시는 사용하지 않는다. 새 전체 인코딩은
`python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed`다.
현재 LTR/dense config는 이 run의 `encoder_artifacts.json`을 검증한다.
이 전환 작업 자체에서 전체 재인코딩·학습을 실행한 것은 아니다.

## 4. 노트북 실행 순서

프로젝트 내부 `notebooks/`에서 연다. 각 notebook은 프로젝트 루트를 자동으로 찾는다.

**이번 E5-large baseline은 `03_e5_large_embeddings.ipynb` 하나를 Run All 한다.**
환경 준비·실제 GPU smoke·길이별 batch 측정·전체 인코딩·저장 검증을 포함하므로
아래 기존 02/03은 선행 실행하지 않아도 된다. 두 노트북은 Base/BGE 비교 재현용으로 보존한다.
[E5-large 실행 안내](E5_large_AWS_임베딩.md)를 참고한다.

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 00 | `00_environment_check.ipynb` | 선택한 kernel의 Python·PyTorch·CUDA·GPU 확인 |
| 01 | `01_data_check.ipynb` | 업로드 원본 검사, 통계만 출력 |
| 02 | `02_encoder_setup.ipynb` | GPU kernel 확인, 인코더 의존성 설치, 합성 데이터로 코드 검사 |
| 03 | `03_encoder_experiment.ipynb` | 모델/config 선택 후 작은 인코딩 실행, 이후 전체 인코딩 |

00에서 CUDA가 없으면 GPU를 사용할 수 있는 PyTorch kernel을 선택한 뒤 다시 실행한다.
GPU 하드웨어가 있다는 것과 현재 kernel의 CUDA PyTorch가 동작한다는 것은 별개다.
Python 3.10 이상을 지원한다. 사용자가 확인한 conda_pytorch의 Python 3.10.20과
PyTorch 2.10.0+cu128/L4 환경은 버전·CUDA 검사 조건을 충족한다. 이 지원을 추가하기
전 코드를 clone했다면 로컬 변경을 push한 뒤 AWS에서 최신 코드를 pull한다.
02는 기존 PyTorch를 교체하지 않는다. PyTorch가 없거나 2.6보다 오래되면 실행을 중단하며,
00의 결과를 보고 해당 AWS 이미지에 맞춰 환경을 조정해야 한다.

02의 설치 이후 **Kernel → Restart Kernel**을 하고 02의 검사 셀부터 다시 실행한다.
설치는 `sys.executable -m pip`를 사용하므로 notebook과 다른 Python에 설치되는 일을 피한다.
기존 시스템 CUDA/드라이버를 교체하지 않는다.

03의 기본값은 실제 인코딩 실행 꺼짐(`RUN_ENCODER = False`)이다. 후보와 설정을 확인한 후
`True`로 바꾸면 각 데이터의 앞 32개만 처리한다. 성공하면 `LIMIT = None`으로 전체를 처리한다.
이 제한 실행은 형상·시간·메모리 확인용이며 성능 평가나 전체 상품 검색이 아니다.
각 실행은 새 `runs/encoder_<time>_<id>/`에 저장되어 이전 결과를 덮어쓰지 않는다.

## 5. 실제 코드와 결과의 위치

```text
src/review_matching/encoding.py           인코더와 모델별 pooling
src/review_matching/encoder_data.py       검증된 전처리 입력 구성
src/review_matching/encoder_experiment.py 실행·저장·통계
configs/encoder_*.json                    모델과 입력 옵션
notebooks/                               실행·확인 화면
cache/huggingface/                        내려받은 모델, 실행 간 재사용
runs/<run_id>/                           config·환경·ID·벡터·길이/시간/메모리 통계
```

리뷰 원문을 출력하지 않는다. 벡터 파일은 리뷰별 `[N,5,D]`, 평균 query `[N,D]`, 상품 `[M,D]`로
저장한다. concat 설정에서는 query `[N,D]`만 저장한다. 원본 순서와 ID 목록을 함께 보존한다.

인코더 진입점은 **인코딩과 진단까지** 담당한다. BM25/dense 검색, LTR 학습,
제출 CSV 생성은 별도 공유 모듈과 진입점을 사용한다. `run_final.sh`도 계속 미구현 상태를 알리고 종료한다.
후보 config가 있다는 사실은 모델의 과제 적합성이나 성능이 검증됐다는 뜻이 아니다.
모델 사용 이력은 `docs/인코더_구현범위.md`를 참고한다.

## 6. 이후 반복 작업

1. 로컬에서 공통 코드와 config를 수정하고 검증한다.
2. 사용자가 GitHub에 push한다.
3. AWS 프로젝트 Terminal에서 `git status`로 AWS 수정이 없는지 확인한 뒤 `git pull --ff-only`한다.
4. 코드가 바뀌었으면 kernel을 재시작하고 해당 단계 notebook을 실행한다.
5. `runs/` 결과를 비교한다. 중요한 결과는 별도 백업한다. 코드-only ZIP에는 결과가 없다.

실험마다 notebook을 복제할 필요는 없다. 같은 notebook에서 config와 실행 ID를 바꾼다.
AWS에서 코드를 직접 수정한 경우에도 해당 변경을 먼저 보존하고 로컬과 동기화한다.

브라우저 탭을 닫는 것만으로 GPU 사용이 종료되지는 않는다. 작업이 끝나면 결과를 저장하고
AWS 콘솔에서 해당 Notebook instance 또는 Studio space를 **Stop**한다. **Delete**와 다르다.
Stop 후에도 스토리지 비용은 남을 수 있다. 모델 cache와 결과는 disk 50GB 안에서 관리한다.

## 근거

- [Notebook instance의 Git/프로젝트 경로](https://docs.aws.amazon.com/sagemaker/latest/dg/git-nbi-use.html)
- [Notebook instance 스토리지 보존](https://docs.aws.amazon.com/sagemaker/latest/dg/encryption-at-rest-nbi.html)
- [Studio JupyterLab과 EBS 스토리지](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-updated-jl-user-guide.html)
