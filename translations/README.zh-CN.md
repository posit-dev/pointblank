<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="Pointblank 标志浮现在一片点阵之上，一条红色扫描线扫过点阵，通过检查的点变为绿色，未通过的点保持红色。下方是「Data validation for Python, with reports everyone can read」，然后是 74 种验证方法、11 种数据后端、40 种报告语言和 100 个国家的测试数据，最后是 pip install pointblank。">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python 版本"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="下载量"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT 许可证"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="覆盖率"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>文档</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">用户指南</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API 参考</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">演示</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">本书</a>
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
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** 是一个 Python 数据验证库。您在一个由验证步骤组成的计划中描述数据应有的样子，Pointblank 依照该计划检查每一个值，结果以**人人都能读懂的报告**呈现：无论是编写检查的人、负责数据的人，还是只想知道数据能否使用的人。

同一个计划适用于 Polars 和 Pandas、PySpark，以及 DuckDB、PostgreSQL、Snowflake、BigQuery 等数据库中的表，检查会直接在数据库中运行。在此基础上，它能延伸到您需要的任何地方：阈值与告警、用于流水线的 YAML 和命令行、表格比较、数据契约、覆盖 100 个国家的测试数据、训练数据检查，以及由 LLM 起草的计划。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="small_table 的一次验证，分为三个面板。左侧是计划：pb.Validate(small_table, thresholds=(1, 3, 5))，包含七个步骤和 .interrogate()。中间是表格的 13 行，每个步骤高亮其所检查的列，并将未通过的值标为红色，虚线框标出两行不唯一的行。右侧是报告，每个步骤一行逐步填充：c 列上的 col_vals_le 有 8/13 未通过，为 critical；a 列上的 col_vals_ge 有 4 个未通过，为 error；col_vals_not_null 和 rows_distinct 各有 2 个未通过，为 warning；其余三个步骤通过。">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** 是一本关于使用 Pointblank 进行数据验证的免费书籍（英文），目前正在撰写中。内容涵盖从入门到高级验证模式以及 AI 辅助工作流的方方面面。

## 安装

```bash
pip install pointblank
```

或者从 conda-forge 安装：

```bash
conda install conda-forge::pointblank
```

Pointblank 需要 Python 3.10 或更高版本，以及一个可配合使用的 DataFrame 库。可选依赖项可以添加一个 DataFrame 库，或某个数据库的后端：

```bash
pip install "pointblank[pl]"         # 搭配 Polars
pip install "pointblank[pd]"         # 搭配 Pandas
pip install "pointblank[duckdb]"     # DuckDB（postgres、mysql、sqlite、mssql、
                                     # snowflake、bigquery、databricks 和 pyspark 同理）
```

其他可选依赖项用于启用功能：`generate`（由 LLM 起草计划）、`mcp`（MCP 服务器）、`otel`（OpenTelemetry）、`geo`（地理空间检查）、`cdisc`（临床数据标准）和 `hydra`（组合式 YAML 配置）。完整列表请参阅[安装指南](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html)。

## 快速入门

这就是上图中的验证。每个步骤检查表格的一个方面，阈值决定多少个未通过的值会触发 'warning'、'error' 和 'critical'。使用 `lang="zh-Hans"`，报告将以简体中文显示：

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="zh-Hans")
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

在 notebook 中，`validation` 会显示报告（在其他环境中，`validation.get_tabular_report().show("browser")` 会在浏览器中打开它）：

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.zh-CN.png" width="100%" alt="快速入门的 Pointblank 验证报告，简体中文版。七个步骤各占一行，显示步骤的方法和列、比较的值、13 个测试单元，以及通过和未通过的数量与比例；实心圆表示已超过的 warning、error 和 critical 阈值；CSV 按钮可下载未通过的行。每行左侧的彩色条表示其状态：三个通过的步骤为绿色，critical 的 col_vals_le 步骤为红色，col_vals_ge 的 error 为黄色，两个 warning 为灰色。">
</p>

报告中的每一项结果也都可以通过代码获取：

```python
validation.get_step_report(i=2)                  # 步骤 2 中未通过的行及其上下文
validation.get_data_extracts(i=2, frame=True)    # 同样的行，以 DataFrame 形式
validation.get_sundered_data(type="pass")        # 通过所有步骤的行
validation.all_passed()                          # False
```

[开始使用 Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## 每种检查都有对应的方法

Pointblank 拥有 74 种验证方法，涵盖比较和模式、聚合、数据新鲜度、离群值、几何图形，以及用于训练模型的文本质量。每种方法都可以一次检查多列、针对每组行分别运行，或检查表格的变换副本。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="全部 74 种验证方法，分为九个彩色组：比较（8 种，如 col_vals_gt 和 col_vals_between）、集合与模式（6 种，如 col_vals_in_set 和 col_vals_regex）、缺失值（9 种）、趋势与离群值（4 种）、行与表（9 种，如 rows_distinct、col_schema_match 和 tbl_match）、自定义与 AI（5 种，如 col_vals_expr、col_vals_sql 和 prompt）、聚合（15 种，col_sum、col_avg 和 col_sd 系列）、文本与 ML（8 种，如 col_vals_text_quality 和 col_vals_no_pii）以及地理空间（10 种）。">
  </picture>
</p>

下面是一个针对游戏内购买记录表的计划。它的阈值是未通过值的比例（1%、5% 和 10%），并有一个动作会报告任何触发 warning 的步骤：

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
    .col_vals_not_null(pb.ends_with("_id"))                    # 每个匹配的列一个步骤
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # 每种物品类型一个步骤
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # 任意 Polars 表达式
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

动作可以是任意函数，`FinalActions` 会在整个验证完成后运行一个动作：`pb.send_slack_notification()` 将结果发布到 Slack，`pb.emit_otel()` 则通过 OpenTelemetry 将结果发送到 Grafana、Datadog 等监控工具。

[验证方法 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [阈值 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [动作 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## 任意表格，各种结果

计划不依赖于数据所在的位置。向 `Validate()` 传入一个 DataFrame、一个文件或文件模式，或数据库中的一张表，检查就会通过 [Narwhals](https://github.com/narwhals-dev/narwhals) 和 [Ibis](https://github.com/ibis-project/ibis) 在数据所在之处运行。然后，以下一步所需的形式获取结果。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="十三种数据汇入同一个计划 pb.Validate(data)：Polars、Pandas 和 PySpark 的 DataFrame，CSV 和 Parquet 文件，以及 DuckDB、PostgreSQL、MySQL、SQLite、SQL Server、Snowflake、BigQuery 和 Databricks 中的表。从中输出九种结果：验证报告、每个步骤的报告、未通过的行、拆分为通过行和未通过行的数据、各质量维度的评分、JSON 结果、数据卡片、Slack 或 OpenTelemetry 告警，以及供 CI 使用的通过或失败。">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # CSV 或 Parquet 文件，或文件模式
pb.Validate("duckdb:///warehouse.ddb::orders")   # 数据库中的表
pb.Validate(spark.table("orders"))               # PySpark DataFrame
```

报告支持 40 种语言（`lang="zh-Hans"`、`lang="ja"` 等），验证还可以按完整性和有效性等质量维度为表格评分、将结果与之前的运行进行比较，或在数据卡片中描述数据集。

[验证报告 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [步骤报告 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [质量评分 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## 找出两张表之间的变化

`pb.compare()` 按键对齐两张表的行，找出缺失、多出和已更改的行，精确到不同的值。在重构流水线、迁移表格或收到新的数据导出之后，就应该运行这项检查。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="对两张订单表运行 pb.compare(source, target, keys='order_id')。行按 order_id 对齐：订单 1001、1004 和 1005 一致，订单 1002 的金额从 40.50 变为 45.50，订单 1003 在目标表中缺失，订单 1006 为多出的行。结论卡片显示 DIFFERENT，6 行中有 3 行未通过，其中 3 行匹配、1 行更改、1 行缺失、1 行多出，以及「1 of the 12 compared values differs」。">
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

比较支持容差、重命名的列以及超出内存容量的表。同样的比较也是一个验证步骤（`tbl_match()`，以及用于核对总计的 `tbl_reconcile()`），`pb compare` 则可以在命令行中运行它。

[比较表格 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [大文件 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML 与命令行

计划可以保存在 YAML 文件中，与它所守护的代码放在一起。下面再次展示快速入门的计划：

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

`pb.yaml_interrogate("validation.yaml")` 在 Python 中运行它，`pb` 命令则在 shell 或 CI 作业中运行它，退出码会让构建失败：

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="使用 pb 命令的终端会话：预览表格、扫描表格、报告其缺失值并运行验证。">
</div>

`pb` 命令还可以预览表格（`pb preview`）、分析表格（`pb scan`）、绘制缺失值分布（`pb missing`）、运行单项检查（`pb validate data.csv --check rows-distinct`）、比较表格（`pb compare`）以及汇总多次运行的报告（`pb report`）。共享的检查可以借助 [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html) 由多个部分组合而成。

<details>
<summary>更多终端录屏</summary>

<br>

**CLI 入门**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="pb 命令入门。">

**探索数据**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="使用 pb preview、pb scan 和 pb missing 探索数据。">

**验证数据**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="使用 pb validate 运行验证。">

**使用 Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="使用 pb pl 运行 Polars 表达式。">

**CI/CD 工作流**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="在 CI 作业中使用 pb 的退出码。">

</details>

[YAML 工作流 →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [`pb` CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## 借助 LLM 进行验证

不知道从哪里开始验证一张表？`DraftValidation` 会将表格的摘要（而不是表格本身）发送给 LLM，并返回一个可以直接运行或加以调整的计划：

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation`（以及 shell 中的 `pb edit`）根据日常语言的指令修改现有计划，而验证方法 `prompt()` 会依据难以用代码表达的规则检查每一行，例如「评论的评分与其文字相符」。借助 [MCP 服务器](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html)，VS Code 或 Positron 中的 AI 助手可以替您验证数据。

[起草计划 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [验证编辑器 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## 用于训练模型的数据

模型会从训练数据中的一切内容中学习：模板化文本、重复项，以及混入其中的测试集行。Pointblank 的训练数据检查都是普通的验证步骤，拥有与其他步骤相同的报告、阈值和动作：

```python
corpus = pl.read_parquet("web_corpus.parquet")   # 每行一个文档

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # Gopher 模型的质量过滤器
    .rows_near_distinct("text")      # 几乎相同的文档
    .col_vals_no_pii("text")         # 电子邮件地址、电话号码和卡号
    .interrogate()
)

# 通过检查的文档，每组近似重复项保留一份
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` 查找测试集中同样出现在训练集中的行，以及在各个划分之间不一致的标签和分布。`Ablation` 通过在不含这些行的情况下训练模型，来判断某个步骤中未通过的行是否真的会损害模型；数据卡片（`to_data_card()`）则以验证结果为依据描述数据集。

[文本检查 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG 检查 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [检查数据划分 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [数据消融 →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## 逼真的测试数据

`generate_dataset()` 根据模式生成合成数据，适用于没有生产数据的流水线，以及需要自有数据的测试。它的 54 个预设可以生成姓名、地址、电子邮件、电话号码等，同一行内的信息相互一致，支持 100 个国家中的任意一个或它们的组合：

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

pytest fixture 为每个测试提供各自可复现的数据，`check_synthetic()` 则衡量合成数据能在多大程度上替代真实的表。

[生成测试数据 →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [pytest fixture →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## 契约与流水线

数据契约将表的模式和规则汇集到一个可移植的对象中，它可以用 YAML 编写、纳入版本控制，并在表跨越边界的任何地方强制执行：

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

契约可以从 JSON Schema、Frictionless、dbt 和 ODCS 导入。`Pipeline` 对转换的输入应用一个契约，对其输出应用另一个契约；`Standard` 则对目录或数据库中的每张表应用相同的规则。

[数据契约 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [流水线 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [数据标准 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## 更多功能

| | |
| --- | --- |
| **数据检视** | `preview()`、`col_summary_tbl()` 和 `missing_vals_tbl()` 在验证之前展示表格，`DataScan` 则分析表格并发现版本之间的漂移（[指南](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)） |
| **分段** | 针对每个地区、月份或其他行组分别运行步骤（[指南](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)） |
| **编码的缺失值** | 使用 `MissingSpec` 将 `-99` 或 `"refused"` 等代码按原因视为缺失值（[指南](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)） |
| **嵌套数据** | 检查 struct 列的字段以及列表的长度和元素（[指南](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)） |
| **地理空间数据** | 检查坐标和几何图形是否有效、是否位于某个区域内以及是否使用预期的 CRS（[指南](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)） |
| **历史与趋势** | 将每次运行与之前的运行进行比较，并标记偏离常规值的度量（[指南](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)） |
| **多个验证** | 一次汇总一组验证，或使用 `pb report` 汇总计划任务的结果文件（[指南](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)） |
| **可复用的计划** | 在计划之间共享步骤，并以 Python 或 YAML 编写计划（[指南](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)） |
| **元数据导入** | 将 SPSS、Stata、SAS、Frictionless 和 Define-XML 元数据转换为验证（[指南](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)） |
| **临床数据** | 依据 CDISC 标准检查 SDTM 和 ADaM 数据集，并运行用于申报的合规规则（[指南](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)） |
| **监控** | 通过 OpenTelemetry 将结果发送到 Grafana、Datadog 等工具（[指南](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)） |
| **ccflow** | 在 [ccflow](https://github.com/Point72/ccflow) 工作流中将验证作为模型运行（[指南](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)） |

[用户指南](https://posit-dev.github.io/pointblank/user-guide/)涵盖了以上所有内容，[演示](https://posit-dev.github.io/pointblank/examples/)展示了它们的实际效果，[API 参考](https://posit-dev.github.io/pointblank/reference/)则记录了每一个函数。

## 加入社区

我们很乐意听到您的声音：

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) 用于报告错误和请求功能
- [Discord](https://discord.com/invite/YH7CybCNCQ) 用于讨论和获取帮助

参与贡献的方式有很多。有些只需几分钟（修正错别字、改进文档、为功能或问题提交 issue），有些则需要更多时间（回答问题，或提交包含代码更改的 PR）。我们非常感谢任何形式的帮助！[贡献指南](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md)介绍了如何开始。

## R 版 Pointblank

Pointblank 还有一个 R 版本，自 2017 年起就已推出，在 R 社区中被广泛使用。它位于 [rstudio/pointblank](https://github.com/rstudio/pointblank)。

## 行为准则

请注意，Pointblank 项目发布时附有[贡献者行为准则](https://www.contributor-covenant.org/version/2/1/code_of_conduct/)。参与本项目即表示您同意遵守其条款。

## 许可证

Pointblank 采用 MIT 许可证。

© Posit Software, PBC.

## 治理

本项目主要由 [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social) 维护。其他作者偶尔也会协助完成其中的部分工作。
