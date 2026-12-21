<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="ドットのグリッドの上に Pointblank のロゴが現れ、赤いスキャンラインがグリッドを横切って、合格したドットを緑に変え、不合格のドットを赤のまま残します。その下に「Data validation for Python, with reports everyone can read」、続いて 75 の検証メソッド、11 のデータバックエンド、40 のレポート言語、100 か国のテストデータ、そして pip install pointblank。">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python のバージョン"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="ダウンロード数"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT ライセンス"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="カバレッジ"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>ドキュメント</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">ユーザーガイド</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API リファレンス</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">デモ</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">書籍</a>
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
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** は Python 向けのデータ検証ライブラリです。データのあるべき姿を検証ステップの計画として記述すると、Pointblank はすべての値をその計画に照らしてチェックし、結果を**誰もが読めるレポート**として返します。チェックを書いた人にも、データに責任を持つ人にも、データが使えるかどうかだけを知りたい人にも読めるレポートです。

同じ計画が Polars と Pandas、PySpark、そして DuckDB、PostgreSQL、Snowflake、BigQuery などのデータベースのテーブルで動作し、データベースではチェックがデータベース内で実行されます。そこから、必要なところまで広がります。しきい値とアラート、パイプライン向けの YAML とコマンドライン、テーブル比較、データコントラクト、100 か国分のテストデータ、学習データのチェック、そして LLM が起草する計画です。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="small_table の検証を 3 つのパネルで示した図。左は計画で、pb.Validate(small_table, thresholds=(1, 3, 5)) に 7 つのステップと .interrogate() が続きます。中央はテーブルの 13 行で、各ステップが対象の列を強調し、不合格の値を赤く示し、破線の枠が重複している 2 行を示します。右ではレポートがステップごとに 1 行ずつ埋まっていきます。c 列の col_vals_le は 13 件中 8 件が不合格で critical、a 列の col_vals_ge は 4 件が不合格で error、col_vals_not_null と rows_distinct はそれぞれ 2 件が不合格で warning、残りの 3 つは合格です。">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** は、Pointblank によるデータ検証についての無料の書籍（英語）で、現在執筆中です。はじめの一歩から高度な検証パターン、AI を活用したワークフローまで、すべてを扱います。

## インストール

```bash
pip install pointblank
```

または conda-forge から:

```bash
conda install conda-forge::pointblank
```

Pointblank には Python 3.10 以降と、組み合わせて使う DataFrame ライブラリが必要です。extras で DataFrame ライブラリ、またはデータベースのバックエンドを追加できます:

```bash
pip install "pointblank[pl]"         # Polars と一緒に
pip install "pointblank[pd]"         # Pandas と一緒に
pip install "pointblank[duckdb]"     # DuckDB（postgres、mysql、sqlite、mssql、
                                     # snowflake、bigquery、databricks、pyspark も同様）
```

ほかの extras は機能を有効にします: `generate`（LLM が起草する計画）、`mcp`（MCP サーバー）、`otel`（OpenTelemetry）、`geo`（地理空間チェック）、`cdisc`（臨床データ標準）、`hydra`（合成された YAML 設定）。完全な一覧は[インストールガイド](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html)にあります。

## クイックスタート

これは上の図の検証です。各ステップはテーブルの 1 つの側面をチェックし、しきい値は不合格の値がいくつで 'warning'、'error'、'critical' になるかを決めます。`lang="ja"` を指定すると、レポートは日本語になります:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="ja")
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

ノートブックでは `validation` がレポートを表示します（それ以外の環境では、`validation.get_tabular_report().show("browser")` がブラウザでレポートを開きます）:

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.ja.png" width="100%" alt="クイックスタートの Pointblank 検証レポート（日本語）。7 つのステップそれぞれの行に、ステップのメソッドと列、比較する値、13 のテスト単位、合格と不合格の件数と割合、超えた warning・error・critical しきい値を示す塗りつぶしの円、不合格の行をダウンロードする CSV ボタンが表示されます。各行の左にある色の帯が状態を示し、合格した 3 つは緑、critical の col_vals_le ステップは赤、col_vals_ge の error は黄色、2 つの warning は灰色です。">
</p>

レポートのすべての結果は、コードからも取得できます:

```python
validation.get_step_report(i=2)                  # ステップ 2 で不合格の行を文脈付きで
validation.get_data_extracts(i=2, frame=True)    # 同じ行を DataFrame として
validation.get_sundered_data(type="pass")        # すべてのステップに合格した行
validation.all_passed()                          # False
```

[Pointblank をはじめる →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## あらゆる種類のチェックにメソッドがある

Pointblank には 75 の検証メソッドがあり、比較やパターンから、集計、データの鮮度、外れ値、ジオメトリ、モデルの学習に使うテキストの品質までをカバーします。どのメソッドも、多くの列を一度にチェックしたり、行のグループごとに別々に実行したり、テーブルを変換したコピーをチェックしたりできます。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="75 の検証メソッドすべてを 9 つの色分けされたグループで示した図: 比較（8、col_vals_gt や col_vals_between など）、集合とパターン（6、col_vals_in_set や col_vals_regex など）、欠損値（9）、トレンドと外れ値（4）、行とテーブル（9、rows_distinct、col_schema_match、tbl_match など）、カスタムと AI（5、col_vals_expr、col_vals_sql、prompt など）、集計（15、col_sum、col_avg、col_sd の各ファミリー）、テキストと ML（8、col_vals_text_quality や col_vals_no_pii など）、地理空間（11）。">
  </picture>
</p>

次は、ゲーム内購入のテーブルに対する計画です。しきい値は不合格の値の割合（1%、5%、10%）で、アクションが warning を引き起こしたステップを報告します:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # 一致する列ごとに 1 ステップ
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # アイテムの種類ごとに 1 ステップ
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # 任意の Polars 式
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

アクションには任意の関数を使え、`FinalActions` は検証全体が終わったときに 1 つ実行します。`pb.send_slack_notification()` は結果を Slack に投稿し、`pb.emit_otel()` は OpenTelemetry を通じて Grafana、Datadog などの監視ツールに送信します。

[検証メソッド →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [しきい値 →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [アクション →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## どんなテーブルでも、どんな形の結果でも

計画はデータの置き場所に依存しません。`Validate()` に DataFrame、ファイルやファイルパターン、データベースのテーブルを渡すと、[Narwhals](https://github.com/narwhals-dev/narwhals) と [Ibis](https://github.com/ibis-project/ibis) を通じて、データのある場所でチェックが実行されます。そして、次のステップに必要な形で結果を受け取れます。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="13 種類のデータが 1 つの計画 pb.Validate(data) に流れ込む図: Polars、Pandas、PySpark の DataFrame、CSV と Parquet のファイル、そして DuckDB、PostgreSQL、MySQL、SQLite、SQL Server、Snowflake、BigQuery、Databricks のテーブル。そこから 9 種類の結果が出ていきます: 検証レポート、ステップごとのレポート、不合格の行、合格行と不合格行に分割したデータ、品質の次元ごとのスコア、JSON の結果、データカード、Slack または OpenTelemetry のアラート、CI 向けの合否。">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # CSV または Parquet のファイル、またはファイルパターン
pb.Validate("duckdb:///warehouse.ddb::orders")   # データベースのテーブル
pb.Validate(spark.table("orders"))               # PySpark の DataFrame
```

レポートは 40 の言語で利用でき（`lang="ja"`、`lang="fr"` など）、検証では完全性や妥当性といった品質の次元でテーブルを採点したり、結果を以前の実行と比較したり、データセットをデータカードで説明したりできます。

[検証レポート →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [ステップレポート →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [品質スコア →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## 2 つのテーブルの間で何が変わったかを見つける

`pb.compare()` はキーで 2 つのテーブルの行を揃え、欠けている行、余分な行、変更された行を、異なる値の単位まで見つけ出します。パイプラインのリファクタリング、テーブルの移行、新しい抽出データの受け取りの後に実行するチェックです。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="2 つの注文テーブルに対する pb.compare(source, target, keys='order_id')。行は order_id で揃えられています: 注文 1001、1004、1005 は一致し、注文 1002 の金額は 40.50 から 45.50 に変わり、注文 1003 はターゲットに存在せず、注文 1006 は余分です。判定カードには DIFFERENT、6 行中 3 行が不合格、一致 3、変更 1、欠落 1、余分 1、そして「1 of the 12 compared values differs」と表示されます。">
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

比較は許容誤差、名前を変更した列、メモリに収まらないテーブルにも対応します。同じ比較は検証ステップとしても使え（`tbl_match()`、そして一致すべき合計には `tbl_reconcile()`）、`pb compare` でシェルから実行できます。

[テーブルの比較 →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [大きなファイル →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML とコマンドライン

計画は、それが守るコードの隣に YAML ファイルとして置くことができます。もう一度クイックスタートの計画です:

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

`pb.yaml_interrogate("validation.yaml")` は Python から実行し、`pb` コマンドはシェルや CI ジョブから実行します。CI では終了コードによってビルドが失敗します:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="pb コマンドを使ったターミナルセッション: テーブルのプレビュー、スキャン、欠損値のレポート、検証の実行。">
</div>

`pb` コマンドは、テーブルのプレビュー（`pb preview`）、プロファイリング（`pb scan`）、欠損値のマッピング（`pb missing`）、単発のチェック（`pb validate data.csv --check rows-distinct`）、テーブルの比較（`pb compare`）、多数の実行のレポート（`pb report`）も行えます。共有のチェックは [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html) で部品から組み立てられます。

<details>
<summary>その他のターミナル録画</summary>

<br>

**CLI をはじめる**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="pb コマンドをはじめる。">

**データを探索する**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="pb preview、pb scan、pb missing でデータを探索する。">

**データを検証する**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="pb validate で検証を実行する。">

**Polars を使う**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="pb pl で Polars の式を実行する。">

**CI/CD ワークフロー**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="CI ジョブで pb の終了コードを使う。">

</details>

[YAML ワークフロー →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [`pb` CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## LLM による検証

テーブルの検証をどこから始めればよいかわからない場合は、`DraftValidation` がテーブルの要約（テーブルそのものではありません）を LLM に送り、そのまま実行することも調整することもできる計画を受け取ります:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation`（およびシェルの `pb edit`）は、普段の言葉で書いた指示から既存の計画を修正し、検証メソッド `prompt()` は、コードで書きにくいルール（たとえば「レビューの評価が本文と一致している」）に照らして各行をチェックします。[MCP サーバー](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html)を使えば、VS Code や Positron の AI アシスタントがデータを検証してくれます。

[計画の起草 →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [検証エディター →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## モデルの学習用データ

モデルは学習データに含まれるすべてのものから学びます。定型文も、重複も、紛れ込んだテストセットの行もです。Pointblank の学習データのチェックは通常の検証ステップであり、ほかのステップと同じレポート、しきい値、アクションを備えています:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # 1 行に 1 文書

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # Gopher モデルの品質フィルター
    .rows_near_distinct("text")      # ほぼ同じ文書
    .col_vals_no_pii("text")         # メールアドレス、電話番号、カード番号
    .interrogate()
)

# 合格した文書（ほぼ重複するグループごとに 1 件を残す）
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` は、学習セットにも含まれているテストセットの行や、分割の間で異なるラベルと分布を探します。`Ablation` は、あるステップで不合格の行を除いてモデルを学習させることで、それらの行が本当にモデルを損なうかどうかを調べ、データカード（`to_data_card()`）は検証を根拠としてデータセットを説明します。

[テキストのチェック →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG のチェック →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [分割のチェック →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [データアブレーション →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## リアルなテストデータ

`generate_dataset()` はスキーマから合成データを作成します。本番データのないパイプラインや、独自のデータが必要なテストのためのものです。54 のプリセットが、名前、住所、メールアドレス、電話番号などを行内で整合した形で生成し、100 か国のどれか、またはその組み合わせに対応します:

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

pytest のフィクスチャーは各テストに再現可能な独自のデータを与え、`check_synthetic()` は合成データが実際のテーブルの代わりをどれだけ務められるかを測定します。

[テストデータの生成 →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [pytest フィクスチャー →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## コントラクトとパイプライン

データコントラクトは、テーブルのスキーマとルールを 1 つの持ち運べるオブジェクトにまとめたものです。YAML で書き、バージョン管理し、テーブルが境界を越えるあらゆる場所で適用できます:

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

コントラクトは JSON Schema、Frictionless、dbt、ODCS からインポートできます。`Pipeline` は変換の入力に 1 つのコントラクトを、出力に別のコントラクトを適用し、`Standard` はディレクトリやデータベース内のすべてのテーブルに同じルールを適用します。

[データコントラクト →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [パイプライン →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [データ標準 →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## その他の機能

| | |
| --- | --- |
| **データの確認** | `preview()`、`col_summary_tbl()`、`missing_vals_tbl()` は検証の前にテーブルを表示し、`DataScan` はテーブルをプロファイリングしてバージョン間のドリフトを見つけます（[ガイド](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)） |
| **セグメント** | 地域、月、その他の行のグループごとにステップを別々に実行します（[ガイド](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)） |
| **コード化された欠損値** | `MissingSpec` で `-99` や `"refused"` などのコードを理由別に欠損値として扱います（[ガイド](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)） |
| **ネストしたデータ** | struct 列のフィールドや、リストの長さと要素をチェックします（[ガイド](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)） |
| **地理空間データ** | 座標とジオメトリが有効で、領域内にあり、想定どおりの CRS であることをチェックします（[ガイド](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)） |
| **履歴とトレンド** | 各実行を以前の実行と比較し、通常の値から外れた指標にフラグを立てます（[ガイド](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)） |
| **多数の検証** | 一連の検証をまとめて、または `pb report` でスケジュールされたジョブの結果ファイルについてレポートします（[ガイド](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)） |
| **再利用できる計画** | 計画の間でステップを共有し、計画を Python または YAML で書きます（[ガイド](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)） |
| **メタデータのインポート** | SPSS、Stata、SAS、Frictionless、Define-XML のメタデータを検証に変換します（[ガイド](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)） |
| **臨床データ** | SDTM と ADaM のデータセットを CDISC 標準に照らしてチェックし、申請のための適合性ルールを実行します（[ガイド](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)） |
| **監視** | OpenTelemetry を通じて結果を Grafana、Datadog などのツールに送信します（[ガイド](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)） |
| **ccflow** | [ccflow](https://github.com/Point72/ccflow) のワークフローで検証をモデルとして実行します（[ガイド](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)） |

[ユーザーガイド](https://posit-dev.github.io/pointblank/user-guide/)はこれらすべてを扱い、[デモ](https://posit-dev.github.io/pointblank/examples/)は実際の動作を示し、[API リファレンス](https://posit-dev.github.io/pointblank/reference/)はすべての関数を説明しています。

## コミュニティに参加する

皆さんの声をお待ちしています:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) でバグの報告や機能のリクエストを
- [Discord](https://discord.com/invite/YH7CybCNCQ) で議論やサポートを

貢献の方法はたくさんあります。数分で済むもの（誤字の修正、ドキュメントの改善、機能や問題についての issue の作成）もあれば、もっと時間のかかるもの（質問への回答、コード変更を含む PR の送信）もあります。どんな助けも大歓迎です！[コントリビューションガイドライン](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md)で始め方を説明しています。

## R 版 Pointblank

Pointblank には R 版もあり、2017 年から提供され、R コミュニティで広く使われています。[rstudio/pointblank](https://github.com/rstudio/pointblank) にあります。

## 行動規範

Pointblank プロジェクトは[コントリビューター行動規範](https://www.contributor-covenant.org/version/2/1/code_of_conduct/)とともに公開されています。このプロジェクトに参加することで、その条件に従うことに同意したものとみなされます。

## ライセンス

Pointblank は MIT ライセンスのもとで提供されています。

© Posit Software, PBC.

## ガバナンス

このプロジェクトは主に [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social) によってメンテナンスされています。ほかの作者がこれらの作業の一部を手伝うこともあります。
