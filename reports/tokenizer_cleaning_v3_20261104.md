# E5 tokenizer-aware rule-based 전처리 v3

- 출력: `data/processed/cleaning_tokenizer_v3_20261104`
- v2에서 catalog 네 텍스트 필드와 train/test의 reviews[].text에 동일한 규칙 적용.
- 고정 revision의 로컬 E5 tokenizer 및 original UNK offset만 사용. 외부 API·LLM·재작성·벡터 생성·검색·학습 없음.

## 규칙

1. UNK 구간의 명시적 단위 기호를 일반 표기로 변환: ℃→°C, ℉→°F, ㎜→mm 등. 숫자와 단위를 분리한다.
2. 강조 괄호 【】 등을 ASCII 괄호로 변환. 명시한 분수는 정확한 a/b 표기로 변환.
3. 전각/수학 글꼴의 지정된 compatibility block만 ASCII로 변환. 전역 NFKC는 사용하지 않는다.
4. UNK 장식 체크/반짝이 기호가 글자로 시작하는 제목 앞에 있을 때 공백 대체. 값으로 쓰인 기호는 보존.
5. UNK 구간에 문자·숫자가 함께 묶인 경우에만 기호와 단어를 분리. 기호의 모양/감정/ZWJ/피부색은 유지하고 연속 기호는 한 묶음으로 보존. 기호만 있는 구간/텍스트는 유지.
6. 미지원 일반 문자·브랜드/모델명·100자 초과 ASCII 단어 등은 추정해 삭제/번역/분할하지 않는다.

## 변경량

| 대상 | 전체 행 | 변경 행 | 변경 텍스트 |
|---|---:|---:|---:|
| catalog | 50,000 | 7,564 | 7,966 |
| train_gold | 20,000 | 295 | 298 |
| test_queries | 19,858 | 262 | 264 |

## UNK 및 문자·숫자 보존

필드/개별 리뷰를 prefix·special token 없이 토큰화한 통계다. 실제 상품 조립 입력의 길이·512 잘림 통계는 아니다.

| 대상/필드 | UNK 토큰 전→후 | UNK에 묶인 문자·숫자 수 전→후 | token 수 전→후 |
|---|---:|---:|---:|
| catalog/title | 146 → 27 | 255 → 46 | 1,402,942 → 1,403,003 |
| catalog/store | 43 → 40 | 62 → 52 | 143,291 → 143,294 |
| catalog/features | 74,306 → 18,269 | 53,438 → 2,268 | 8,577,565 → 8,586,352 |
| catalog/description | 5,296 → 3,816 | 12,370 → 1,201 | 4,442,774 → 4,445,131 |
| train_gold/review_text | 2,641 → 2,583 | 2,565 → 597 | 9,294,571 → 9,295,022 |
| test_queries/review_text | 2,071 → 2,048 | 1,518 → 2 | 9,690,296 → 9,690,668 |

UNK 한 개에 묶였던 단어가 복원되면 token 수가 증가할 수 있다. 기호를 보존해 분리하면 UNK 자체가 늘 수도 있어, UNK 개수만을 최적화하지 않았다.
남은 UNK 비ASCII 문자는 Unicode 이름·코드포인트 빈도로 JSON에 기록했다. 리뷰 본문/요약/재작성은 출력·보고서·audit에 기록하지 않았다.

## 재현·검증

```powershell
& .\.venv\Scripts\python.exe scripts/clean_tokenizer_v3.py --config configs/tokenizer_cleaning_v3.json
```

재실행 시 config의 output_dir/report_stem을 새 경로로 지정한다. 입력/토크나이저/출력 해시, 코드 사본, 규칙 config, dependency/Unicode 버전을 기록했다.
모든 변경 텍스트의 멱등성과 JSON 재로딩, 원본/v2 해시, ID·순서·라벨·리뷰 메타데이터 보존을 검증했다.
audit는 변경 ID/리뷰 위치, 해시, 규칙 이름 및 단일 기호의 코드포인트·수정 위치만 기록한다.
v3는 별도 정책이다. 기존 v1 전용 retriever loader와 기존 결과는 변경하지 않았다. 향후 사용하려면 해당 manifest 지원을 명시적으로 추가해야 한다.
