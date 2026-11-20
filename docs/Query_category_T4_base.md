# T4의 DeBERTa query SSL 실행 비용과 Base 전환

2026-11-10 사용자가 제공한 T4 로그에서 Large 지도학습 update 1/25/50의 elapsed는
0.6/13.9/27.0분이었다. 구간 1→50 평균은 약 32.3초/update이고, 전체 2,815 update는
약 25.3시간이다. 이 환산은 validation, checkpoint 저장, SSL 추가 시간을 제외한다.
실측 로그는 Colab에서 사용자가 제공했으며 로컬에서 해당 GPU 실행을 재현한 것은 아니다.

T4에서 계속 진행할 실용적인 선택으로 `microsoft/deberta-v3-base`를 권장한다.
[공식 모델 카드](https://huggingface.co/microsoft/deberta-v3-base)의 12층·hidden 768 모델이다.
모델 revision은 [8ccc9b6f36199bec6961081d44eb72fb3f7353f3](https://huggingface.co/microsoft/deberta-v3-base/commit/8ccc9b6f36199bec6961081d44eb72fb3f7353f3)로 고정했다.
이 데이터에서 Large보다 정확도가 높거나 같은 수준이라는 결과는 아직 없다.

별도 설정은 `configs/query_category_ssl_deberta_base_colab.json`이다.
기존 Large 설정·ZIP은 수정하지 않았다. 바뀐 항목은 model ID, revision, microbatch 1→2뿐이다.
microbatch 2는 query 2개=리뷰 10개이며 effective batch 32 query를 유지한다.
입력 리뷰 5개·리뷰당 512 token·pooling·학습률·계층 loss·seed·18k/2k 분할·SSL 설정은 유지한다.
microbatch 2의 T4 최대 VRAM 및 처리량은 아직 측정하지 않았다. OOM이면 새 run 이름에서 1로 실행한다.

현재 Large 셀을 중지하고 종료를 기다린 뒤, 현재 노트북의 본학습 셀을 아래로 교체해 실행한다.
새 설정은 ZIP 바깥에 저장하므로 입력 bundle의 무결성 검사를 유지한다.
기존 Large checkpoint를 Base로 resume하지 않는다.

```python
import json
BASE_CONFIG = Path("/content/query_category_ssl_deberta_base.json")
base_cfg = json.loads((WORK / "configs/query_category_ssl_colab.json").read_text())
base_cfg["model"].update(
    model_id="microsoft/deberta-v3-base",
    revision="8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
)
base_cfg["training"]["microbatch"] = 2
BASE_CONFIG.write_text(json.dumps(base_cfg, indent=2))
RUN_DIR = DRIVE_ROOT / "query_deberta_base_ssl_v1"
run_cli("train", RUN_DIR, ["--config", str(BASE_CONFIG)])
```

이 Base run이 중단된 경우 위 마지막 호출에만 `--resume`을 추가하고 같은 설정/같은 폴더를 쓴다.
첫 25 update까지 로그를 확인해 실제 속도와 FP16 skip을 평가한다.
`(elapsed_25 - elapsed_1) * 60 / 24`가 초/update이며, `초/update * 2815 / 3600`이
지도학습 시간의 대략적 환산이다. Base의 전체 시간이나 정확도를 미리 확정하지 않는다.

TensorFlow의 CUDA driver 경고와 별개로, 제공된 로그는 PyTorch `cuda torch.float16` 학습이다.
현재 긴 update 시간을 CPU 학습으로 해석하지 않는다.
