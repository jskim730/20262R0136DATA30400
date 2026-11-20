# Contriever Kaggle 제출 CSV 생성

학습이 끝난 Contriever를 테스트 쿼리 19,858개와 카탈로그 상품 50,000개에 적용한다. 원본, 전처리 입력, 체크포인트 아카이브와 BM25 테스트 후보의 해시를 확인한 뒤 추론한다.

| 변형 | 점수 계산 |
| --- | --- |
| `zero_shot` | Frozen Contriever, 최대 512토큰, masked mean, dot product, 리뷰별 Top-2 평균 |
| `epoch5` | 1차 학습 `best.pt`, 192/384토큰, token MaxSim, 리뷰별 Top-3 평균 |
| `epoch8` | 1차 학습 `epoch_08.pt`, epoch 5와 같은 검색 설정 |
| `epoch5_bm25_rrf` | Epoch 5 MaxSim Top-300과 기존 테스트 BM25 Top-100, weighted RRF (`c=20`, dense 0.8, BM25 0.2) |

## GPU에서 실행

서버에 `contriever_submission_20261116.zip`을 옮겨 푼다. 기존 Contriever 환경 또는 CUDA PyTorch 2.6 이상이 있는 환경에서 실행한다. 처음 실행할 때 모델 캐시가 비어 있으면 공개 Contriever 가중치를 내려받는다. 기존 캐시를 쓰려면 `--cache-dir /path/to/cache/huggingface`를 추가한다.

```bash
unzip contriever_submission_20261116.zip -d contriever_submission
cd contriever_submission

python scripts/contriever_submission.py --check-data
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

비어 있는 GPU의 UUID를 `CUDA_VISIBLE_DEVICES`에 지정한다. 전체 명령은 zero-shot, epoch 5와 RRF, epoch 8 순서로 진행한다. Epoch 5 검색에서 계산한 Top-300을 두 제출에 재사용한다.

```bash
python -u scripts/contriever_submission.py --smoke --run-id contriever_submit_smoke
python -u scripts/contriever_submission.py --run-id contriever_20261116_test
```

카탈로그 GPU 캐시 할당에 필요한 VRAM을 확보하기 어려우면 전체 명령에 `--catalog-device cpu`를 추가한다. 먼저 한 변형만 실행하려면 `--variants zero_shot` 또는 `--variants epoch5 epoch5_bm25_rrf`를 사용하고 실행별로 다른 `--run-id`를 지정한다. 중단한 실행은 같은 명령에 `--resume`을 추가한다. Zero-shot 카탈로그 벡터와 각 단계의 완료된 쿼리 순위를 재사용한다. MaxSim에서 쿼리 검색을 재개할 때 카탈로그 벡터는 다시 인코딩한다.

## 생성 파일

`runs/contriever_20261116_test/`에서 다음 파일을 확인한다.

- `contriever_zero_shot_submission.csv`
- `contriever_epoch5_submission.csv`
- `contriever_epoch8_submission.csv`
- `contriever_epoch5_bm25_rrf_submission.csv`

각 제출 CSV는 쿼리 순서, 열 11개, 행마다 중복 없는 카탈로그 상품 ID 10개를 확인한 후 저장한다. `summary.json`에 CSV 해시와 검증 결과가 들어간다. `--smoke`는 상품 128개와 테스트 쿼리 4개의 `*_preview.csv`를 생성한다.
