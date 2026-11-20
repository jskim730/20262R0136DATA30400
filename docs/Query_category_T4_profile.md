# Query Base: T4 batch/checkpointing 성능 측정

Base microbatch 2 + checkpointing on의 사용자 로그는 update 1→25에서 0.3→6.9분이다.
평균 약 16.5초/update, 지도학습 2,815 update 약 12.9시간이며 validation/저장/SSL은 별도다.
이는 Colab의 사용자 제공 로그이며 로컬 GPU 측정값이 아니다.

모델을 다시 바꾸기 전, Base와 리뷰 5개·512 token·effective batch 32를 유지하고
microbatch와 gradient checkpointing을 측정한다. [Hugging Face 문서](https://huggingface.co/docs/transformers/grad_checkpointing)대로
checkpointing은 activation을 덜 저장하고 backward에서 재계산하는 방식이므로 메모리와 속도를 교환한다.
순간 VRAM 사용량만으로 OOM 여부나 최적 batch를 확정하지 않는다.

## 측정 셀

1. 현재 학습 셀을 중지하고 종료될 때까지 기다린다.
2. `runs/query_category_t4_profile_patch.zip`을 Drive 내 드라이브 바로 아래에 업로드한다.
3. 기존 Colab 노트북에 아래 셀을 추가해 실행한다. `BASE_CONFIG`는 기존 Base 설정 셀에서 만든 경로다.

```python
import json
import zipfile

PROFILE_PATCH = Path("/content/drive/MyDrive/query_category_t4_profile_patch.zip")
with zipfile.ZipFile(PROFILE_PATCH) as z:
    assert z.testzip() is None
    for name in z.namelist():
        assert (WORK / name).resolve().is_relative_to(WORK.resolve())
    z.extractall(WORK)

PROFILE_REPORT = DRIVE_ROOT / "base_t4_profile_v1.json"
training_script = SCRIPT
try:
    SCRIPT = WORK / "scripts/query_category_profile_colab.py"
    run_cli("profile", PROFILE_REPORT, ["--config", str(BASE_CONFIG)])
finally:
    SCRIPT = training_script

profile = json.loads(PROFILE_REPORT.read_text())
print("Selected settings:", profile["selected"])
```

같은 report 파일이 이미 있으면 새 이름을 사용한다.

기존 input ZIP에 새 profiler module/entry point만 추가하며 학습 runtime이나 원래 config는 수정하지 않는다.
측정 대상은 microbatch/checkpointing 순서로 `(2,on), (4,on), (2,off), (4,off), (8,on)`이다.
각 후보에서 동일한 train query 32개로 최대 길이 warmup 후 실제 길이 2 update를 측정한다.
Adam optimizer state가 생성된 상태의 최대 VRAM을 측정하며, CUDA 실행 전후 synchronize를 사용한다.
최대 길이에서는 실제 토큰과 attention mask를 유지하고 padding만 추가한다. 리뷰는 출력하지 않는다.
GPU 메모리 1GiB를 여유로 남기는 후보 중 측정 시간이 가장 짧은 설정을 고른다.
OOM 후보는 기록하고 다음 후보를 검사한다. 모델 가중치/optimizer checkpoint는 디스크에 저장하지 않는다.
측정 중 나온 모델 가중치는 폐기한다. 정확도 비교나 전체 시간의 보장값으로 해석하지 않는다.

## 선택한 설정으로 본학습

```python
assert profile["status"] == "complete"
RUN_DIR = DRIVE_ROOT / "query_deberta_base_ssl_tuned_v1"
run_cli("train", RUN_DIR, ["--config", profile["selected_config"]])
```

기존 run을 다른 batch/checkpointing 설정으로 resume하지 않는다. 같은 새 설정의 중단된 학습은
위 run_cli의 extra에 `--resume`을 추가해 재개한다. Model/seed/split/입력 길이/loss/학습률/effective batch/SSL은 유지된다.
서로 다른 microbatch와 padding에 따라 dropout RNG 배치와 부동소수점 계산 순서는 달라질 수 있다.

그래도 처리량이 부족하면 다음 단계로 backbone 또는 token budget을 변경한다.
입력 길이 축소는 truncation에 따른 분류 정확도 변화를 함께 확인해야 한다.
