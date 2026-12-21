<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="점 격자 위로 Pointblank 로고가 떠오르고, 빨간 스캔 라인이 격자를 가로지르며 통과한 점은 초록색으로 바꾸고 실패한 점은 빨간색으로 남깁니다. 그 아래에 「Data validation for Python, with reports everyone can read」, 이어서 75개의 검증 메서드, 11개의 데이터 백엔드, 40개의 보고서 언어, 100개국의 테스트 데이터, 그리고 pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python 버전"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="다운로드"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT 라이선스"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="커버리지"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>문서</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">사용자 가이드</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API 레퍼런스</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">데모</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">책</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank**는 Python용 데이터 검증 라이브러리입니다. 데이터가 어떤 모습이어야 하는지를 검증 단계로 이루어진 계획으로 기술하면, Pointblank가 모든 값을 그 계획에 비추어 확인하고, 결과를 **누구나 읽을 수 있는 보고서**로 돌려줍니다. 검사를 작성한 사람, 데이터를 책임지는 사람, 그리고 데이터를 사용해도 되는지만 알고 싶은 사람 모두가 읽을 수 있는 보고서입니다.

같은 계획이 Polars와 Pandas, PySpark, 그리고 DuckDB, PostgreSQL, Snowflake, BigQuery 등 데이터베이스의 테이블에서 동작하며, 데이터베이스에서는 검사가 데이터베이스 안에서 실행됩니다. 그리고 거기서부터 필요한 곳까지 확장됩니다. 임계값과 알림, 파이프라인을 위한 YAML과 명령줄, 테이블 비교, 데이터 계약, 100개국의 테스트 데이터, 학습 데이터 검사, 그리고 LLM이 작성하는 계획까지.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="small_table의 검증을 세 개의 패널로 보여 주는 그림. 왼쪽은 계획으로, pb.Validate(small_table, thresholds=(1, 3, 5))에 일곱 단계와 .interrogate()가 이어집니다. 가운데는 테이블의 13개 행으로, 각 단계가 해당 열을 강조하고 실패한 값을 빨간색으로 표시하며, 점선 테두리가 고유하지 않은 두 행을 표시합니다. 오른쪽에서는 보고서가 단계마다 한 행씩 채워집니다. c 열의 col_vals_le는 13개 중 8개가 실패하여 critical, a 열의 col_vals_ge는 4개가 실패하여 error, col_vals_not_null과 rows_distinct는 각각 2개가 실패하여 warning이며, 나머지 세 단계는 통과합니다.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)**는 Pointblank를 이용한 데이터 검증에 관한 무료 책(영어)으로, 현재 집필 중입니다. 첫걸음부터 고급 검증 패턴과 AI 지원 워크플로까지 모든 것을 다룹니다.

## 설치

```bash
pip install pointblank
```

또는 conda-forge에서:

```bash
conda install conda-forge::pointblank
```

Pointblank에는 Python 3.10 이상과 함께 사용할 DataFrame 라이브러리가 필요합니다. extras로 DataFrame 라이브러리나 데이터베이스 백엔드를 추가할 수 있습니다:

```bash
pip install "pointblank[pl]"         # Polars와 함께
pip install "pointblank[pd]"         # Pandas와 함께
pip install "pointblank[duckdb]"     # DuckDB (postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks, pyspark도 마찬가지)
```

다른 extras는 기능을 켭니다: `generate`(LLM이 작성하는 계획), `mcp`(MCP 서버), `otel`(OpenTelemetry), `geo`(지리 공간 검사), `cdisc`(임상 데이터 표준), `hydra`(조합된 YAML 설정). 전체 목록은 [설치 가이드](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html)에 있습니다.

## 빠른 시작

위 그림의 검증입니다. 각 단계는 테이블의 한 가지 측면을 확인하고, 임계값은 실패한 값이 몇 개일 때 'warning', 'error', 'critical'이 되는지를 정합니다. `lang="ko"`를 지정하면 보고서가 한국어로 표시됩니다:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="ko")
    .col_vals_gt("d", 100)
    .col_vals_le("c", 5)
    .col_vals_regex("b", r"^\d-[a-z]{3}-\d{3}$")
    .col_vals_ge("a", 3)
    .col_vals_not_null("c")
    .col_vals_in_set("f", ["low", "mid", "high"])
    .rows_distinct()
    .interrogate()
)

validation
```

노트북에서는 `validation`이 보고서를 표시합니다(다른 환경에서는 `validation.get_tabular_report().show("browser")`가 브라우저에서 보고서를 엽니다):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.ko.png" width="100%" alt="빠른 시작의 Pointblank 검증 보고서(한국어). 일곱 단계 각각의 행에 단계의 메서드와 열, 비교하는 값, 13개의 테스트 단위, 통과와 실패의 개수와 비율, 넘어선 warning·error·critical 임계값을 나타내는 채워진 원, 실패한 행을 내려받는 CSV 버튼이 표시됩니다. 각 행 왼쪽의 색 띠가 상태를 나타내며, 통과한 세 단계는 초록색, critical인 col_vals_le 단계는 빨간색, col_vals_ge의 error는 노란색, 두 warning은 회색입니다.">
</p>

보고서의 모든 결과는 코드로도 얻을 수 있습니다:

```python
validation.get_step_report(i=2)                  # 2단계에서 실패한 행을 맥락과 함께
validation.get_data_extracts(i=2, frame=True)    # 같은 행을 DataFrame으로
validation.get_sundered_data(type="pass")        # 모든 단계를 통과한 행
validation.all_passed()                          # False
```

[Pointblank 시작하기 →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## 모든 종류의 검사를 위한 메서드

Pointblank에는 75개의 검증 메서드가 있으며, 비교와 패턴에서 집계, 데이터 최신성, 이상값, 지오메트리, 모델 학습에 쓸 텍스트의 품질까지 다룹니다. 각 메서드는 여러 열을 한 번에 검사하거나, 행 그룹마다 따로 실행하거나, 테이블을 변환한 사본을 검사할 수 있습니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="75개의 검증 메서드 전부를 아홉 개의 색깔 그룹으로 나타낸 그림: 비교(8개, col_vals_gt와 col_vals_between 등), 집합과 패턴(6개, col_vals_in_set과 col_vals_regex 등), 결측값(9개), 추세와 이상값(4개), 행과 테이블(9개, rows_distinct, col_schema_match, tbl_match 등), 사용자 정의와 AI(5개, col_vals_expr, col_vals_sql, prompt 등), 집계(15개, col_sum, col_avg, col_sd 계열), 텍스트와 ML(8개, col_vals_text_quality와 col_vals_no_pii 등), 지리 공간(11개).">
  </picture>
</p>

다음은 게임 내 구매 테이블을 위한 계획입니다. 임계값은 실패한 값의 비율(1%, 5%, 10%)이고, 액션이 warning을 일으킨 단계를 보고합니다:

```python
import polars as pl
import pointblank as pb

game_revenue = pb.load_dataset("game_revenue")

validation = (
    pb.Validate(
        game_revenue,
        tbl_name="game_revenue",
        thresholds=(0.01, 0.05, 0.10),
        actions=pb.Actions(warning="Step {step} ({type}): {n_failed} of {n} test units failed."),
    )
    .col_vals_not_null(pb.ends_with("_id"))                    # 일치하는 열마다 한 단계
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # 아이템 유형마다 한 단계
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # 모든 Polars 표현식
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

액션은 어떤 함수든 될 수 있고, `FinalActions`는 전체 검증이 끝났을 때 하나를 실행합니다. `pb.send_slack_notification()`은 결과를 Slack에 게시하고, `pb.emit_otel()`은 OpenTelemetry를 통해 Grafana, Datadog 등 모니터링 도구로 보냅니다.

[검증 메서드 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [임계값 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [액션 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## 어떤 테이블이든, 어떤 형태의 결과든

계획은 데이터가 어디에 있는지에 의존하지 않습니다. `Validate()`에 DataFrame, 파일이나 파일 패턴, 데이터베이스의 테이블을 전달하면, [Narwhals](https://github.com/narwhals-dev/narwhals)와 [Ibis](https://github.com/ibis-project/ibis)를 통해 데이터가 있는 곳에서 검사가 실행됩니다. 그런 다음 다음 단계에 필요한 형태로 결과를 받으면 됩니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="열세 종류의 데이터가 하나의 계획 pb.Validate(data)로 흘러드는 그림: Polars, Pandas, PySpark DataFrame, CSV와 Parquet 파일, 그리고 DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery, Databricks의 테이블. 그로부터 아홉 종류의 결과가 나옵니다: 검증 보고서, 단계별 보고서, 실패한 행, 통과 행과 실패 행으로 나눈 데이터, 품질 차원별 점수, JSON 결과, 데이터 카드, Slack 또는 OpenTelemetry 알림, CI를 위한 통과 또는 실패.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # CSV 또는 Parquet 파일, 또는 파일 패턴
pb.Validate("duckdb:///warehouse.ddb::orders")   # 데이터베이스의 테이블
pb.Validate(spark.table("orders"))               # PySpark DataFrame
```

보고서는 40개 언어로 제공되며(`lang="ko"`, `lang="ja"` 등), 검증은 완전성과 유효성 같은 품질 차원으로 테이블에 점수를 매기거나, 결과를 이전 실행과 비교하거나, 데이터 카드로 데이터셋을 설명할 수 있습니다.

[검증 보고서 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [단계 보고서 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [품질 점수 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## 두 테이블 사이에서 무엇이 바뀌었는지 찾기

`pb.compare()`는 키로 두 테이블의 행을 맞추고, 누락된 행, 추가된 행, 변경된 행을 값 단위까지 찾아냅니다. 파이프라인을 리팩터링하거나, 테이블을 이전하거나, 새 추출 데이터를 받은 뒤에 실행할 검사입니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="두 주문 테이블에 대한 pb.compare(source, target, keys='order_id'). 행은 order_id로 맞춰집니다: 주문 1001, 1004, 1005는 일치하고, 주문 1002의 금액은 40.50에서 45.50으로 바뀌었으며, 주문 1003은 대상에 없고, 주문 1006은 추가된 행입니다. 판정 카드에는 DIFFERENT, 6개 행 중 3개 실패, 일치 3, 변경 1, 누락 1, 추가 1, 그리고 「1 of the 12 compared values differs」가 표시됩니다.">
  </picture>
</p>

```python
source = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1003, 1004, 1005],
        "customer": ["Ana", "Ben", "Cho", "Dev", "Eli"],
        "amount": [25.00, 40.50, 12.75, 99.99, 5.00],
        "status": ["shipped", "shipped", "pending", "shipped", "cancelled"],
    }
)
target = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1004, 1005, 1006],
        "customer": ["Ana", "Ben", "Dev", "Eli", "Fay"],
        "amount": [25.00, 45.50, 99.99, 5.00, 18.25],
        "status": ["shipped", "shipped", "shipped", "cancelled", "pending"],
    }
)

comparison = pb.compare(source, target, keys="order_id")
comparison.status_counts
```

```text
{'match': 3, 'changed': 1, 'missing': 1, 'extra': 1, 'dup_key': 0}
```

비교는 허용 오차, 이름이 바뀐 열, 메모리에 들어가지 않는 테이블도 처리합니다. 같은 비교를 검증 단계로도 쓸 수 있고(`tbl_match()`, 그리고 일치해야 하는 합계에는 `tbl_reconcile()`), `pb compare`로 셸에서 실행할 수 있습니다.

[테이블 비교 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [대용량 파일 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML과 명령줄

계획은 그것이 지키는 코드 옆에 YAML 파일로 둘 수 있습니다. 다시 빠른 시작의 계획입니다:

```yaml
tbl: small_table
thresholds:
  warning: 1
  error: 3
  critical: 5
steps:
  - col_vals_gt:
      columns: d
      value: 100
  - col_vals_le:
      columns: c
      value: 5
  - col_vals_regex:
      columns: b
      pattern: '^\d-[a-z]{3}-\d{3}$'
  - col_vals_ge:
      columns: a
      value: 3
  - col_vals_not_null:
      columns: c
  - col_vals_in_set:
      columns: f
      set: [low, mid, high]
  - rows_distinct
```

`pb.yaml_interrogate("validation.yaml")`는 Python에서 실행하고, `pb` 명령은 셸이나 CI 작업에서 실행합니다. CI에서는 종료 코드가 빌드를 실패시킵니다:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="pb 명령을 사용하는 터미널 세션: 테이블 미리 보기, 스캔, 결측값 보고서, 검증 실행.">
</div>

`pb` 명령은 테이블 미리 보기(`pb preview`), 프로파일링(`pb scan`), 결측값 매핑(`pb missing`), 단발성 검사(`pb validate data.csv --check rows-distinct`), 테이블 비교(`pb compare`), 여러 실행에 대한 보고(`pb report`)도 합니다. 공유 검사는 [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html)로 부품에서 조합할 수 있습니다.

<details>
<summary>터미널 녹화 더 보기</summary>

<br>

**CLI 시작하기**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="pb 명령 시작하기.">

**데이터 탐색하기**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="pb preview, pb scan, pb missing으로 데이터 탐색하기.">

**데이터 검증하기**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="pb validate로 검증 실행하기.">

**Polars 사용하기**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="pb pl로 Polars 표현식 실행하기.">

**CI/CD 워크플로**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="CI 작업에서 pb의 종료 코드 사용하기.">

</details>

[YAML 워크플로 →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [`pb` CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## LLM을 이용한 검증

테이블 검증을 어디서부터 시작해야 할지 모르겠다면, `DraftValidation`이 테이블의 요약(테이블 자체가 아니라)을 LLM에 보내고, 그대로 실행하거나 조정할 수 있는 계획을 받아 옵니다:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation`(그리고 셸의 `pb edit`)은 일상 언어로 쓴 지시에 따라 기존 계획을 수정하고, 검증 메서드 `prompt()`는 코드로 쓰기 어려운 규칙(예: 「리뷰의 평점이 본문과 일치한다」)에 비추어 각 행을 확인합니다. [MCP 서버](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html)를 사용하면 VS Code나 Positron의 AI 어시스턴트가 대신 데이터를 검증할 수 있습니다.

[계획 작성 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [검증 편집기 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## 모델 학습용 데이터

모델은 학습 데이터에 있는 모든 것에서 배웁니다. 상투적인 문구도, 중복도, 섞여 들어간 테스트 세트의 행도 마찬가지입니다. Pointblank의 학습 데이터 검사는 일반적인 검증 단계이며, 다른 단계와 같은 보고서, 임계값, 액션을 갖습니다:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # 행마다 문서 하나

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # Gopher 모델의 품질 필터
    .rows_near_distinct("text")      # 거의 같은 문서
    .col_vals_no_pii("text")         # 이메일 주소, 전화번호, 카드 번호
    .interrogate()
)

# 통과한 문서 (거의 중복된 그룹마다 하나씩 남김)
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()`는 학습 세트에도 들어 있는 테스트 세트의 행과, 분할 사이에서 다른 레이블과 분포를 찾습니다. `Ablation`은 어떤 단계에서 실패한 행을 빼고 모델을 학습시켜, 그 행들이 정말로 모델에 해를 끼치는지 알아내며, 데이터 카드(`to_data_card()`)는 검증을 근거로 데이터셋을 설명합니다.

[텍스트 검사 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG 검사 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [분할 검사 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [데이터 어블레이션 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## 실감 나는 테스트 데이터

`generate_dataset()`은 스키마로부터 합성 데이터를 만듭니다. 프로덕션 데이터가 없는 파이프라인과, 자체 데이터가 필요한 테스트를 위한 것입니다. 54개의 프리셋이 이름, 주소, 이메일, 전화번호 등을 행 안에서 일관되게 생성하며, 100개국 중 어느 나라든, 또는 여러 나라를 섞어서 쓸 수 있습니다:

```python
schema = pb.Schema(
    name=pb.string_field(preset="name"),
    email=pb.string_field(preset="email"),
    city=pb.string_field(preset="city"),
    plan=pb.string_field(allowed=["free", "pro", "team"]),
)

pb.generate_dataset(schema, n=6, seed=1, country=["DE", "JP", "BR", "KE"])
```

```text
shape: (6, 4)
┌─────────────────┬──────────────────────────┬────────────┬──────┐
│ name            ┆ email                    ┆ city       ┆ plan │
│ ---             ┆ ---                      ┆ ---        ┆ ---  │
│ str             ┆ str                      ┆ str        ┆ str  │
╞═════════════════╪══════════════════════════╪════════════╪══════╡
│ Hiroko Iwata    ┆ hiwata@softbank.ne.jp    ┆ Kitakyushu ┆ free │
│ Yuko Miki       ┆ y_miki@docomo.ne.jp      ┆ Tokyo      ┆ free │
│ Nzioki Githui   ┆ nzioki991@icloud.com     ┆ Nanyuki    ┆ free │
│ Bastian Neuhaus ┆ b_neuhaus@yahoo.de       ┆ Cologne    ┆ free │
│ Patrícia Mendes ┆ patricia192@yahoo.com.br ┆ Campinas   ┆ pro  │
│ Nicole Schmidt  ┆ n_schmidt@arcor.de       ┆ Duisburg   ┆ team │
└─────────────────┴──────────────────────────┴────────────┴──────┘
```

pytest 픽스처는 각 테스트에 재현 가능한 자체 데이터를 제공하고, `check_synthetic()`은 합성 데이터가 실제 테이블을 얼마나 잘 대신할 수 있는지 측정합니다.

[테스트 데이터 생성 →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [pytest 픽스처 →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## 계약과 파이프라인

데이터 계약은 테이블의 스키마와 규칙을 하나의 이식 가능한 객체로 묶은 것입니다. YAML로 작성하고, 버전 관리하고, 테이블이 경계를 넘는 모든 곳에서 적용할 수 있습니다:

```python
contract = pb.Contract(
    name="orders",
    schema=pb.Schema(order_id="Int64", customer="String", amount="Float64", status="String"),
    steps=[
        pb.Step("col_vals_gt", columns="amount", value=0),
        pb.Step("col_vals_in_set", columns="status", set=["pending", "shipped", "cancelled"]),
        pb.Step("rows_distinct", columns_subset="order_id"),
    ],
)

contract.validate(target)
```

계약은 JSON Schema, Frictionless, dbt, ODCS에서 가져올 수 있습니다. `Pipeline`은 변환의 입력에 한 계약을, 출력에 다른 계약을 적용하고, `Standard`는 디렉터리나 데이터베이스의 모든 테이블에 같은 규칙을 적용합니다.

[데이터 계약 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [파이프라인 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [데이터 표준 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## 그 밖의 기능

| | |
| --- | --- |
| **데이터 살펴보기** | `preview()`, `col_summary_tbl()`, `missing_vals_tbl()`은 검증하기 전에 테이블을 보여 주고, `DataScan`은 테이블을 프로파일링하고 버전 간의 드리프트를 찾아냅니다([가이드](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **세그먼트** | 지역, 월, 기타 행 그룹마다 단계를 따로 실행합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **코드화된 결측값** | `MissingSpec`으로 `-99`나 `"refused"` 같은 코드를 이유별로 결측값으로 취급합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **중첩 데이터** | struct 열의 필드와 리스트의 길이 및 요소를 검사합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **지리 공간 데이터** | 좌표와 지오메트리가 유효한지, 영역 안에 있는지, 예상한 CRS인지 검사합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **이력과 추세** | 각 실행을 이전 실행과 비교하고, 평소 값에서 벗어난 측정값을 표시합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **여러 검증** | 일련의 검증을 한꺼번에, 또는 `pb report`로 예약 작업의 결과 파일에 대해 보고합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **재사용 가능한 계획** | 계획 간에 단계를 공유하고, 계획을 Python 또는 YAML로 작성합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **메타데이터 가져오기** | SPSS, Stata, SAS, Frictionless, Define-XML 메타데이터를 검증으로 변환합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **임상 데이터** | SDTM과 ADaM 데이터셋을 CDISC 표준에 비추어 검사하고, 제출을 위한 적합성 규칙을 실행합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **모니터링** | OpenTelemetry를 통해 결과를 Grafana, Datadog 등의 도구로 보냅니다([가이드](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | [ccflow](https://github.com/Point72/ccflow) 워크플로에서 검증을 모델로 실행합니다([가이드](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

[사용자 가이드](https://posit-dev.github.io/pointblank/user-guide/)는 이 모든 것을 다루고, [데모](https://posit-dev.github.io/pointblank/examples/)는 실제 동작을 보여 주며, [API 레퍼런스](https://posit-dev.github.io/pointblank/reference/)는 모든 함수를 설명합니다.

## 커뮤니티에 참여하기

여러분의 의견을 기다립니다:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues)에서 버그 보고와 기능 요청을
- [Discord](https://discord.com/invite/YH7CybCNCQ)에서 토론과 도움을

기여하는 방법은 많습니다. 몇 분이면 되는 것(오타 수정, 문서 개선, 기능이나 문제에 대한 issue 작성)도 있고, 시간이 더 드는 것(질문에 답하기, 코드 변경이 담긴 PR 보내기)도 있습니다. 어떤 도움이든 정말 감사합니다! [기여 가이드라인](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md)에서 시작하는 방법을 설명합니다.

## R용 Pointblank

Pointblank에는 R 버전도 있으며, 2017년부터 제공되어 R 커뮤니티에서 널리 쓰이고 있습니다. [rstudio/pointblank](https://github.com/rstudio/pointblank)에 있습니다.

## 행동 강령

Pointblank 프로젝트는 [기여자 행동 강령](https://www.contributor-covenant.org/version/2/1/code_of_conduct/)과 함께 공개되어 있습니다. 이 프로젝트에 참여하면 그 조건을 따르는 데 동의하는 것입니다.

## 라이선스

Pointblank는 MIT 라이선스로 제공됩니다.

© Posit Software, PBC.

## 거버넌스

이 프로젝트는 주로 [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social)에 의해 유지 관리됩니다. 다른 저자들이 가끔 이 작업 중 일부를 돕기도 합니다.
