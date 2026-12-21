<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="Der Pointblank-Schriftzug erhebt sich über einem Raster aus Punkten, während eine rote Scanlinie darüber fährt, die bestandenen Punkte grün färbt und die fehlgeschlagenen rot lässt. Darunter: „Data validation for Python, with reports everyone can read“, dann 74 Validierungsmethoden, 11 Daten-Backends, 40 Berichtssprachen und 100 Länder für Testdaten, dann pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python-Versionen"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Downloads"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT-Lizenz"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Testabdeckung"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Dokumentation</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Benutzerhandbuch</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API-Referenz</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demos</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">Das Buch</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** ist eine Bibliothek zur Datenvalidierung für Python. Sie beschreiben in einem Plan aus Validierungsschritten, wie Ihre Daten aussehen sollen, Pointblank prüft jeden Wert anhand dieses Plans, und die Ergebnisse kommen als **ein Bericht zurück, den alle lesen können**: diejenigen, die die Prüfungen geschrieben haben, diejenigen, denen die Daten gehören, und diejenigen, die nur wissen müssen, ob die Daten verwendbar sind.

Derselbe Plan läuft mit Polars und Pandas, mit PySpark und mit Tabellen in DuckDB, PostgreSQL, Snowflake, BigQuery und anderen Datenbanken, wo die Prüfungen in der Datenbank selbst laufen. Und von dort aus geht es so weit, wie Sie es brauchen: Schwellenwerte und Benachrichtigungen, YAML und eine Kommandozeile für Pipelines, Tabellenvergleiche, Datenverträge, Testdaten für 100 Länder, Prüfungen für Trainingsdaten und Pläne, die ein LLM entwirft.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Eine Validierung von small_table in drei Feldern. Links der Plan: pb.Validate(small_table, thresholds=(1, 3, 5)) mit sieben Schritten und .interrogate(). In der Mitte die 13 Zeilen der Tabelle, in denen jeder Schritt seine Spalte hervorhebt und die fehlgeschlagenen Werte rot markiert, und eine gestrichelte Umrandung markiert die zwei Zeilen, die nicht eindeutig sind. Rechts füllt sich der Bericht mit einer Zeile pro Schritt: col_vals_le auf c scheitert bei 8 von 13 und ist kritisch, col_vals_ge auf a scheitert bei 4 und ist ein Fehler, col_vals_not_null und rows_distinct scheitern bei je 2 und sind Warnungen, und die anderen drei bestehen.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** ist ein kostenloses Buch (auf Englisch) über Datenvalidierung mit Pointblank, an dem gerade geschrieben wird. Es reicht von den ersten Schritten bis zu fortgeschrittenen Validierungsmustern und KI-gestützten Arbeitsabläufen.

## Installation

```bash
pip install pointblank
```

oder, von conda-forge:

```bash
conda install conda-forge::pointblank
```

Pointblank benötigt Python 3.10 oder neuer und eine DataFrame-Bibliothek, mit der es arbeiten kann. Extras fügen eine hinzu, oder das Backend für eine Datenbank:

```bash
pip install "pointblank[pl]"         # mit Polars
pip install "pointblank[pd]"         # mit Pandas
pip install "pointblank[duckdb]"     # DuckDB (ebenso postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks und pyspark)
```

Weitere Extras schalten Funktionen frei: `generate` (Pläne, die ein LLM entwirft), `mcp` (der MCP-Server), `otel` (OpenTelemetry), `geo` (Geodaten-Prüfungen), `cdisc` (klinische Datenstandards) und `hydra` (zusammengesetzte YAML-Konfigurationen). Die [Installationsanleitung](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) enthält die vollständige Liste.

## Schnellstart

Das ist die Validierung aus der Abbildung oben. Jeder Schritt prüft eine Eigenschaft der Tabelle, und die Schwellenwerte legen fest, wie viele fehlgeschlagene Werte eine 'warning', einen 'error' und einen 'critical' ergeben. Mit `lang="de"` ist der Bericht auf Deutsch:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="de")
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

In einem Notebook zeigt `validation` den Bericht an (anderswo öffnet ihn `validation.get_tabular_report().show("browser")` in einem Browser):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.de.png" width="100%" alt="Der Validierungsbericht von Pointblank für den Schnellstart, auf Deutsch. Eine Zeile für jeden der sieben Schritte zeigt die Methode und Spalte des Schritts, die Werte, mit denen er vergleicht, seine 13 Testeinheiten und die Anzahl und den Anteil der bestandenen und fehlgeschlagenen, ausgefüllte Kreise für die überschrittenen Schwellenwerte warning, error und critical und eine CSV-Schaltfläche zum Herunterladen der fehlgeschlagenen Zeilen. Ein farbiger Streifen links an jeder Zeile zeigt ihren Status: grün für die drei bestandenen, rot für den kritischen Schritt col_vals_le, gelb für den Fehler bei col_vals_ge und grau für die zwei Warnungen.">
</p>

Jedes Ergebnis im Bericht ist auch im Code verfügbar:

```python
validation.get_step_report(i=2)                  # die fehlgeschlagenen Zeilen von Schritt 2, im Kontext
validation.get_data_extracts(i=2, frame=True)    # dieselben Zeilen, als DataFrame
validation.get_sundered_data(type="pass")        # die Zeilen, die jeden Schritt bestehen
validation.all_passed()                          # False
```

[Erste Schritte mit Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Eine Methode für jede Art von Prüfung

Pointblank hat 74 Validierungsmethoden, von Vergleichen und Mustern bis zu Aggregaten, Aktualität, Ausreißern, Geometrien und der Qualität von Texten für das Training eines Modells. Jede kann viele Spalten auf einmal prüfen, getrennt für jede Gruppe von Zeilen laufen oder eine transformierte Kopie der Tabelle prüfen.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Alle 74 Validierungsmethoden in neun farbigen Gruppen: Vergleiche (8, etwa col_vals_gt und col_vals_between), Mengen und Muster (6, etwa col_vals_in_set und col_vals_regex), fehlende Werte (9), Trends und Ausreißer (4), Zeilen und Tabellen (9, etwa rows_distinct, col_schema_match und tbl_match), Benutzerdefiniert und KI (5, etwa col_vals_expr, col_vals_sql und prompt), Aggregate (15, die Familien col_sum, col_avg und col_sd), Text und ML (8, etwa col_vals_text_quality und col_vals_no_pii) und Geodaten (10).">
  </picture>
</p>

Hier ist ein Plan für eine Tabelle mit Käufen in einem Spiel. Seine Schwellenwerte sind Anteile fehlgeschlagener Werte (1 %, 5 % und 10 %), und eine Aktion meldet jeden Schritt, der eine Warnung auslöst:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # ein Schritt für jede passende Spalte
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # ein Schritt für jede Art von Artikel
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # ein beliebiger Polars-Ausdruck
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Eine Aktion kann jede beliebige Funktion sein, und `FinalActions` führt eine aus, wenn die ganze Validierung abgeschlossen ist: `pb.send_slack_notification()` schickt die Ergebnisse an Slack, und `pb.emit_otel()` sendet sie über OpenTelemetry an Grafana, Datadog und andere Monitoring-Werkzeuge.

[Validierungsmethoden →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Schwellenwerte →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Aktionen →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Jede Tabelle, und jede Art von Ergebnis

Ein Plan hängt nicht davon ab, wo die Daten liegen. Übergeben Sie `Validate()` einen DataFrame, eine Datei oder ein Muster für mehrere Dateien oder eine Tabelle in einer Datenbank, und die Prüfungen laufen dort, wo die Daten sind, über [Narwhals](https://github.com/narwhals-dev/narwhals) und [Ibis](https://github.com/ibis-project/ibis). Die Ergebnisse erhalten Sie dann in der Form, die der nächste Schritt braucht.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Dreizehn Arten von Daten fließen in einen einzigen Plan pb.Validate(data): DataFrames von Polars, Pandas und PySpark, CSV- und Parquet-Dateien und Tabellen in DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery und Databricks. Heraus kommen neun Arten von Ergebnissen: der Validierungsbericht, ein Bericht für jeden Schritt, die fehlgeschlagenen Zeilen, die in bestandene und fehlgeschlagene Zeilen aufgeteilten Daten, Bewertungen nach Qualitätsdimension, Ergebnisse als JSON, eine Datenkarte, Benachrichtigungen über Slack oder OpenTelemetry und ein Bestanden oder Nicht bestanden für die CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # eine CSV- oder Parquet-Datei, oder ein Muster für mehrere
pb.Validate("duckdb:///warehouse.ddb::orders")   # eine Tabelle in einer Datenbank
pb.Validate(spark.table("orders"))               # ein PySpark-DataFrame
```

Berichte gibt es in 40 Sprachen (`lang="de"`, `lang="ja"`, ...), und eine Validierung kann die Tabelle nach Qualitätsdimensionen wie Vollständigkeit und Gültigkeit bewerten, ihre Ergebnisse mit früheren Läufen vergleichen oder den Datensatz in einer Datenkarte beschreiben.

[Validierungsberichte →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Schrittberichte →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Qualitätsbewertungen →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Finden, was sich zwischen zwei Tabellen geändert hat

`pb.compare()` richtet die Zeilen zweier Tabellen an einem Schlüssel aus und findet die Zeilen, die fehlen, hinzugekommen sind oder sich geändert haben, bis hin zu den Werten, die sich unterscheiden. Das ist die Prüfung nach dem Umbau einer Pipeline, der Migration einer Tabelle oder dem Eingang eines neuen Datenauszugs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') für zwei Tabellen mit Bestellungen. Die Zeilen sind nach order_id ausgerichtet: Die Bestellungen 1001, 1004 und 1005 stimmen überein, der Betrag von Bestellung 1002 hat sich von 40.50 auf 45.50 geändert, Bestellung 1003 fehlt im Ziel, und Bestellung 1006 ist hinzugekommen. Eine Ergebniskarte zeigt DIFFERENT, 3 von 6 Zeilen scheitern, mit 3 übereinstimmenden, 1 geänderten, 1 fehlenden und 1 zusätzlichen Zeile, und „1 of the 12 compared values differs“.">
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

Vergleiche berücksichtigen Toleranzen, umbenannte Spalten und Tabellen, die zu groß für den Arbeitsspeicher sind. Derselbe Vergleich ist auch ein Validierungsschritt (`tbl_match()`, und `tbl_reconcile()` für Summen, die übereinstimmen sollen), und `pb compare` führt ihn in einer Shell aus.

[Tabellen vergleichen →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Große Dateien →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML und die Kommandozeile

Ein Plan kann in einer YAML-Datei neben dem Code liegen, den er absichert. Hier noch einmal der Schnellstart:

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

`pb.yaml_interrogate("validation.yaml")` führt ihn aus Python aus, und der Befehl `pb` führt ihn in einer Shell oder einem CI-Job aus, wo der Exit-Code den Build scheitern lässt:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Eine Terminalsitzung mit dem Befehl pb: Vorschau einer Tabelle, ihre Analyse, ein Bericht über ihre fehlenden Werte und Validierungen der Tabelle.">
</div>

Der Befehl `pb` zeigt außerdem Vorschauen von Tabellen (`pb preview`), erstellt Profile (`pb scan`), stellt fehlende Werte dar (`pb missing`), führt einzelne Prüfungen aus (`pb validate data.csv --check rows-distinct`), vergleicht Tabellen (`pb compare`) und berichtet über viele Läufe (`pb report`). Gemeinsam genutzte Prüfungen lassen sich mit [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html) aus Teilen zusammensetzen.

<details>
<summary>Weitere Terminalaufnahmen</summary>

<br>

**Erste Schritte mit der CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Erste Schritte mit dem Befehl pb.">

**Daten erkunden**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Daten mit pb preview, pb scan und pb missing erkunden.">

**Daten validieren**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Validierungen mit pb validate ausführen.">

**Polars verwenden**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Polars-Ausdrücke mit pb pl ausführen.">

**CI/CD-Workflows**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Exit-Codes von pb in einem CI-Job verwenden.">

</details>

[YAML-Workflows →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [Die `pb`-CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validierung mit einem LLM

Sie wissen nicht, wo Sie bei einer Tabelle anfangen sollen? `DraftValidation` schickt einem LLM eine Zusammenfassung der Tabelle (nicht die Tabelle selbst) und erhält einen Plan zurück, den Sie so ausführen oder anpassen können:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (und `pb edit` in einer Shell) überarbeitet einen bestehenden Plan nach einer Anweisung in Alltagssprache, und die Validierungsmethode `prompt()` prüft jede Zeile anhand einer Regel, die sich schwer als Code schreiben lässt, etwa „die Bewertung der Rezension passt zu ihrem Text“. Mit dem [MCP-Server](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html) kann ein KI-Assistent in VS Code oder Positron Daten für Sie validieren.

[Pläne entwerfen →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [Der Validierungseditor →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Daten für das Training von Modellen

Ein Modell lernt aus allem, was in seinen Trainingsdaten steht: aus den Textbausteinen, den Duplikaten und allen Zeilen des Testsets, die hineingeraten sind. Die Prüfungen von Pointblank für Trainingsdaten sind gewöhnliche Validierungsschritte, mit denselben Berichten, Schwellenwerten und Aktionen wie alle anderen:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # ein Dokument pro Zeile

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # die Qualitätsfilter der Gopher-Modelle
    .rows_near_distinct("text")      # Dokumente, die fast gleich sind
    .col_vals_no_pii("text")         # E-Mail-Adressen, Telefon- und Kartennummern
    .interrogate()
)

# Die bestandenen Dokumente, mit einer Kopie aus jeder Gruppe von Beinahe-Duplikaten
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` sucht nach Zeilen eines Testsets, die auch im Trainingsset stehen, und nach Labels und Verteilungen, die sich zwischen den Splits unterscheiden. `Ablation` findet heraus, ob die fehlgeschlagenen Zeilen eines Schritts dem Modell tatsächlich schaden, indem es ohne sie trainiert wird, und eine Datenkarte (`to_data_card()`) beschreibt den Datensatz mit der Validierung als Beleg.

[Textprüfungen →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG-Prüfungen →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Splits prüfen →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Datenablation →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Realistische Testdaten

`generate_dataset()` erzeugt synthetische Daten aus einem Schema, für Pipelines ohne Produktionsdaten und für Tests, die eigene Daten brauchen. Seine 54 Voreinstellungen liefern Namen, Adressen, E-Mail-Adressen, Telefonnummern und mehr, die innerhalb einer Zeile zusammenpassen, für jedes von 100 Ländern oder eine Mischung daraus:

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

Eine pytest-Fixture gibt jedem Test eigene, reproduzierbare Daten, und `check_synthetic()` misst, wie gut synthetische Daten eine echte Tabelle ersetzen.

[Testdaten erzeugen →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [Die pytest-Fixture →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Verträge und Pipelines

Ein Datenvertrag fasst das Schema und die Regeln einer Tabelle in einem portablen Objekt zusammen, das als YAML geschrieben, in der Versionskontrolle abgelegt und überall durchgesetzt werden kann, wo die Tabelle eine Grenze überschreitet:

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

Verträge lassen sich aus JSON Schema, Frictionless, dbt und ODCS importieren. Eine `Pipeline` setzt einen Vertrag am Eingang einer Transformation durch und einen anderen an ihrem Ausgang, und ein `Standard` wendet dieselben Regeln auf jede Tabelle in einem Verzeichnis oder einer Datenbank an.

[Datenverträge →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Datenstandards →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## Und mehr

| | |
| --- | --- |
| **Dateninspektion** | `preview()`, `col_summary_tbl()` und `missing_vals_tbl()` zeigen eine Tabelle, bevor Sie sie validieren, und `DataScan` erstellt ein Profil und erkennt Abweichungen zwischen Versionen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segmente** | Einen Schritt getrennt für jede Region, jeden Monat oder eine andere Gruppe von Zeilen ausführen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Codierte fehlende Werte** | Codes wie `-99` oder `"refused"` als fehlend behandeln, nach Grund, mit `MissingSpec` ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Verschachtelte Daten** | Die Felder von Struct-Spalten sowie die Längen und Elemente von Listen prüfen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Geodaten** | Prüfen, ob Koordinaten und Geometrien gültig sind, innerhalb einer Region liegen und das erwartete CRS haben ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Verlauf und Trends** | Jeden Lauf mit früheren vergleichen und Messgrößen markieren, die von ihren üblichen Werten abweichen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Viele Validierungen** | Über eine Reihe von Validierungen zusammen berichten, oder mit `pb report` über die Ergebnisdateien geplanter Jobs ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Wiederverwendbare Pläne** | Schritte zwischen Plänen teilen und einen Plan als Python oder YAML ausgeben ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Metadatenimport** | Metadaten aus SPSS, Stata, SAS, Frictionless und Define-XML in Validierungen umwandeln ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Klinische Daten** | SDTM- und ADaM-Datensätze gegen die CDISC-Standards prüfen und Konformitätsregeln für Einreichungen ausführen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitoring** | Ergebnisse über OpenTelemetry an Grafana, Datadog und andere Werkzeuge senden ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Eine Validierung als Modell in einem [ccflow](https://github.com/Point72/ccflow)-Workflow ausführen ([Anleitung](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

Das [Benutzerhandbuch](https://posit-dev.github.io/pointblank/user-guide/) behandelt all das, die [Demos](https://posit-dev.github.io/pointblank/examples/) zeigen es in Aktion, und die [API-Referenz](https://posit-dev.github.io/pointblank/reference/) dokumentiert jede Funktion.

## Werden Sie Teil der Community

Wir freuen uns, von Ihnen zu hören:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) für Fehlerberichte und Funktionswünsche
- [Discord](https://discord.com/invite/YH7CybCNCQ) für Diskussionen und Hilfe

Es gibt viele Möglichkeiten, beizutragen. Manche dauern nur ein paar Minuten (einen Tippfehler korrigieren, die Dokumentation verbessern, ein Issue für eine Funktion oder ein Problem anlegen) und andere mehr Zeit (Fragen beantworten oder einen PR mit Codeänderungen einreichen). Jeder Beitrag wird sehr geschätzt! Die [Richtlinien für Beiträge](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) erklären, wie Sie anfangen.

## Pointblank für R

Es gibt auch eine Version von Pointblank für R, die es seit 2017 gibt und die in der R-Community weit verbreitet ist. Sie finden sie unter [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Verhaltenskodex

Bitte beachten Sie, dass das Pointblank-Projekt mit einem [Verhaltenskodex für Mitwirkende](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) veröffentlicht wird. Mit der Teilnahme an diesem Projekt erklären Sie sich mit seinen Bedingungen einverstanden.

## Lizenz

Pointblank steht unter der MIT-Lizenz.

© Posit Software, PBC.

## Governance

Dieses Projekt wird hauptsächlich von [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social) gepflegt. Andere Autoren unterstützen gelegentlich bei einigen dieser Aufgaben.
