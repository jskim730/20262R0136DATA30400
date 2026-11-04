# 보수적 텍스트 전처리 결과

원본에서 별도 파생 데이터셋을 생성했다. 토큰화·인코딩·검색·학습은 실행하지 않았다.

- 데이터셋: `data/processed/cleaning_conservative_v1_20261104`
- 원본 전체 manifest 해시 검증, 출력 재로딩, 전체 행의 schema/ID/순서/메타데이터 보존 검증 완료.
- 변경 대상: catalog의 title/store/features/description 및 query의 reviews[].text만.
- HTML entity 복원, 지정한 서식 태그 제거, 문단·줄바꿈 경계 보존, 공백 정리.
- U+200B는 공백으로, 선두 BOM은 제거, 비출력 ASCII 제어문자는 공백으로 처리.
- 대소문자·숫자·단위·구두점·URL·부정어·중복 문장·메타데이터는 별도 삭제/정규화하지 않음.
- ZWJ/ZWNJ, soft hyphen, 방향 표시 문자, C1 제어문자/추정 mojibake는 보존.
- 알 수 없는 태그·entity 및 완결되지 않은 markup은 추정해 삭제하지 않음.

| 대상 | 전체 행 | 변경된 행 | 변경률 | 변경된 리뷰 |
|---|---:|---:|---:|---:|
| catalog | 50,000 | 344 | 0.688% | 0 |
| train_gold | 20,000 | 11,527 | 57.635% | 19,820 |
| test_queries | 19,858 | 11,790 | 59.372% | 20,675 |

| 대상/필드 | 변경 텍스트 / 전체 | 문자 수 전 → 후 | 순감소 | 제거 태그 | entity 복원 |
|---|---:|---:|---:|---:|---:|
| catalog/title | 18 / 50,000 | 6,012,507 → 6,012,451 | 56 (0.001%) | 0 | 1 |
| catalog/store | 1 / 50,000 | 465,932 → 465,931 | 1 (0.000%) | 0 | 0 |
| catalog/features | 298 / 50,000 | 38,884,063 → 38,875,443 | 8,620 (0.022%) | 2,104 | 29 |
| catalog/description | 35 / 50,000 | 20,491,222 → 20,490,351 | 871 (0.004%) | 75 | 96 |
| train_gold/review_text | 19,820 / 100,000 | 40,728,268 → 40,275,522 | 452,746 (1.112%) | 84,452 | 7,226 |
| test_queries/review_text | 20,675 / 99,290 | 42,390,910 → 41,905,539 | 485,371 (1.145%) | 90,532 | 7,734 |

변경된 행은 해당 행에서 텍스트가 하나 이상 달라진 경우다. 항목별 처리 횟수는 중복될 수 있다.
문자 수는 Python Unicode code point 기준이며 JSON 파일 크기나 모델 토큰 수가 아니다.
전처리로 성능/문맥 보존이 보장되는 것은 아니다. 의미를 바꾸는 변환을 제한하고 합성 사례 및 전체 데이터 구조를 검증했다.
Recall과 토큰 잘림 변화는 측정하지 않았다. 기존 baseline 코드·config·벡터·제출물은 변경하지 않았다.

## 재현

```powershell
& .\.venv\Scripts\python.exe scripts/clean_data.py --config configs/cleaning_conservative_v1.json
```

기존 출력은 덮어쓰지 않는다. 재실행하려면 config를 복사하고 새 output_dir/report_stem을 지정한다.
JSON 파일명과 schema는 원본과 동일하다. config.json/manifest.json/summary.json은 provenance와 검증용이다.
현재 raw 전용 load_source의 원본 검증은 유지했다. 향후 파이프라인에서 파생 manifest를 검증하는 경로를 명시적으로 추가해야 한다.
