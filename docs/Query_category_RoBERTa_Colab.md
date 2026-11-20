# T4에서 RoBERTa-base query 분류/SSL

DeBERTa-v3-base의 사용자 T4 측정 최선은 microbatch 2 / checkpointing off에서 14.76초/update였다.
지도학습만 약 11.54시간이며, 이 속도를 현재 예산에 맞추기 위해 다음 후보로
`FacebookAI/roberta-base`를 사용한다. 이 데이터에서 속도나 정확도가 검증된 모델이라는 뜻은 아니다.

[공식 모델 카드](https://huggingface.co/FacebookAI/roberta-base)는 sequence classification fine-tuning을 용도로 안내하며,
[현재 Transformers 문서](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/roberta)는 SDPA 지원을 명시한다.
로컬 4.57.1 구현의 `RobertaPreTrainedModel._supports_sdpa=True`도 확인했다.
DeBERTa의 disentangled relative attention 구현과 다른 경로를 사용하므로 처리량 개선 후보로 선택했다.
실제 T4에서 사용되는 SDPA kernel과 속도는 실행 환경에 따라 달라지며 측정 전 몇 배 빨라진다고 주장하지 않는다.

모델 revision은 [e2da8e2f811d1448a5b465c236feacd80ffbac7b](https://huggingface.co/FacebookAI/roberta-base/commit/e2da8e2f811d1448a5b465c236feacd80ffbac7b)로 고정했다.
설정은 `configs/query_category_ssl_roberta_colab.json`이다. 리뷰 5개, 리뷰당 최대 512 token,
18k/2k 분할, 계층 head/loss, learning rate, effective batch 32와 SSL은 유지한다.
Backbone/tokenizer가 RoBERTa로 바뀌며 초기 microbatch는 2, checkpointing은 off다.
두 tokenizer는 같은 512 token에서 포함하는 원문의 범위가 다를 수 있다.

## 현재 Colab에서 설정 생성

기존 학습이 실행 중이면 중지 후 종료를 기다린다. 새 데이터 ZIP은 필요 없다.
아래는 현재 노트북에 새 셀로 추가하며 기존 run/config를 덮어쓰지 않는다.

```python
import json
ROBERTA_CONFIG = Path("/content/query_category_ssl_roberta.json")
roberta_cfg = json.loads((WORK / "configs/query_category_ssl_colab.json").read_text())
roberta_cfg["model"].update(
    model_id="FacebookAI/roberta-base",
    revision="e2da8e2f811d1448a5b465c236feacd80ffbac7b",
)
roberta_cfg["training"].update(microbatch=2, gradient_checkpointing=False)
ROBERTA_CONFIG.write_text(json.dumps(roberta_cfg, indent=2))
```

## 먼저 짧은 속도·메모리 측정

이전 성능 측정 패치가 WORK에 추출된 상태에서 실행한다.
하나의 설정만 최대 길이 warmup + 실측 2 update로 확인한다. 모델 checkpoint는 저장하지 않는다.

```python
import sys
sys.path.insert(0, str(WORK / "src"))
from review_matching.query_category_ssl import QueryCategoryInputs
from review_matching.query_category_profile import profile_settings

roberta_profile = profile_settings(
    QueryCategoryInputs(WORK), roberta_cfg,
    DRIVE_ROOT / "roberta_t4_profile_v1.json", CACHE_DIR,
    device_name="cuda", updates=2, trials=((2, False),),
)
print(roberta_profile["selected"])
```

같은 report가 이미 있으면 새 이름을 사용한다.

## 학습

측정 속도/VRAM을 확인한 뒤 아래 셀로 새 학습을 시작한다. 모델을 바꾸었으므로 기존 DeBERTa run을 resume하지 않는다.
첫 epoch의 full-path Top-1, prefix accuracy, confidence별 precision/coverage를 확인한다.
일반 benchmark가 해당 500개 category의 정확도를 보장하지 않는다. 최종 검색 성능도 이후 별도로 평가한다.

```python
assert roberta_profile["status"] == "complete"
RUN_DIR = DRIVE_ROOT / "query_roberta_base_ssl_v1"
run_cli("train", RUN_DIR, ["--config", roberta_profile["selected_config"]])
```

같은 RoBERTa run이 중간에 끊겼다면 위 extra 목록에 `--resume`만 추가한다.
학습은 고정 pretrained RoBERTa에서 시작하며, profile의 임시 가중치는 폐기한다.
자동 모델 로딩이 SDPA를 선택하는 현재 Transformers 경로를 사용한다. FlashAttention 2 설치를 요구하지 않는다.
