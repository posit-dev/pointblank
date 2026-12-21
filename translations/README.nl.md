<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="Het Pointblank-logo verschijnt boven een raster van stippen, terwijl een rode scanlijn eroverheen gaat, de stippen die slagen groen kleurt en de stippen die falen rood laat. Daaronder: «Data validation for Python, with reports everyone can read», dan 75 validatiemethoden, 11 databackends, 40 rapporttalen en 100 landen met testdata, en dan pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python-versies"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Downloads"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT-licentie"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Dekking"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentatie</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Gebruikershandleiding</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API-referentie</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demo's</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">Het boek</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** is een datavalidatiebibliotheek voor Python. U beschrijft hoe uw data eruit moet zien in een plan van validatiestappen, Pointblank controleert elke waarde tegen dat plan, en de resultaten komen terug als **een rapport dat iedereen kan lezen**: wie de controles schreef, wie verantwoordelijk is voor de data, en wie alleen wil weten of de data bruikbaar is.

Hetzelfde plan werkt met Polars en Pandas, met PySpark en met tabellen in DuckDB, PostgreSQL, Snowflake, BigQuery en andere databases, waar de controles in de database zelf worden uitgevoerd. En van daaruit reikt het zo ver als u nodig hebt: drempels en meldingen, YAML en een opdrachtregel voor pipelines, tabelvergelijking, datacontracten, testdata voor 100 landen, controles van trainingsdata, en plannen die een LLM opstelt.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Een validatie van small_table in drie panelen. Links het plan: pb.Validate(small_table, thresholds=(1, 3, 5)) met zeven stappen en .interrogate(). In het midden de 13 rijen van de tabel, waarbij elke stap zijn kolom markeert en de waarden die falen rood kleurt, en een gestippelde omtrek de twee rijen aangeeft die niet uniek zijn. Rechts vult het rapport zich met een rij per stap: col_vals_le op c faalt voor 8 van de 13 en is kritiek, col_vals_ge op a faalt voor 4 en is een fout, col_vals_not_null en rows_distinct falen elk voor 2 en zijn waarschuwingen, en de andere drie slagen.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** is een gratis boek (in het Engels) over datavalidatie met Pointblank, dat nu wordt geschreven. Het behandelt alles, van de eerste stappen tot geavanceerde validatiepatronen en AI-ondersteunde workflows.

## Installatie

```bash
pip install pointblank
```

of, via conda-forge:

```bash
conda install conda-forge::pointblank
```

Pointblank heeft Python 3.10 of nieuwer nodig, en een DataFrame-bibliotheek om mee te werken. Extra's voegen er een toe, of de backend voor een database:

```bash
pip install "pointblank[pl]"         # met Polars
pip install "pointblank[pd]"         # met Pandas
pip install "pointblank[duckdb]"     # DuckDB (en op dezelfde manier postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks en pyspark)
```

Andere extra's schakelen functies in: `generate` (plannen die een LLM opstelt), `mcp` (de MCP-server), `otel` (OpenTelemetry), `geo` (geospatiale controles), `cdisc` (standaarden voor klinische data) en `hydra` (samengestelde YAML-configuraties). De [installatiehandleiding](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) bevat de volledige lijst.

## Snel aan de slag

Dit is de validatie uit de figuur hierboven. Elke stap controleert één aspect van de tabel, en de drempels bepalen hoeveel falende waarden een 'warning', een 'error' en een 'critical' opleveren. Met `lang="nl"` is het rapport in het Nederlands:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="nl")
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

In een notebook toont `validation` het rapport (elders opent `validation.get_tabular_report().show("browser")` het in een browser):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.nl.png" width="100%" alt="Het validatierapport van Pointblank voor de snelstart, in het Nederlands. Een rij voor elk van de zeven stappen toont de methode en kolom van de stap, de waarden waarmee wordt vergeleken, de 13 testeenheden en het aantal en aandeel dat slaagt en faalt, gevulde cirkels voor de overschreden drempels warning, error en critical, en een CSV-knop om de falende rijen te downloaden. Een gekleurde strook links van elke rij geeft de status aan: groen voor de drie die slagen, rood voor de kritieke stap col_vals_le, geel voor de fout van col_vals_ge en grijs voor de twee waarschuwingen.">
</p>

Elk resultaat in het rapport is ook in code beschikbaar:

```python
validation.get_step_report(i=2)                  # de rijen die bij stap 2 falen, in context
validation.get_data_extracts(i=2, frame=True)    # dezelfde rijen, als DataFrame
validation.get_sundered_data(type="pass")        # de rijen die elke stap doorstaan
validation.all_passed()                          # False
```

[Aan de slag met Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Een methode voor elk soort controle

Pointblank heeft 75 validatiemethoden, van vergelijkingen en patronen tot aggregaten, actualiteit van data, uitschieters, geometrieën en de kwaliteit van teksten om een model mee te trainen. Elke methode kan veel kolommen tegelijk controleren, apart worden uitgevoerd voor elke groep rijen, of een getransformeerde kopie van de tabel controleren.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Alle 75 validatiemethoden in negen gekleurde groepen: vergelijkingen (8, zoals col_vals_gt en col_vals_between), verzamelingen en patronen (6, zoals col_vals_in_set en col_vals_regex), ontbrekende waarden (9), trends en uitschieters (4), rijen en tabellen (9, zoals rows_distinct, col_schema_match en tbl_match), aangepast en AI (5, zoals col_vals_expr, col_vals_sql en prompt), aggregaten (15, de families col_sum, col_avg en col_sd), tekst en ML (8, zoals col_vals_text_quality en col_vals_no_pii) en geospatiaal (11).">
  </picture>
</p>

Hier is een plan voor een tabel met aankopen in een game. De drempels zijn aandelen falende waarden (1%, 5% en 10%), en een actie meldt elke stap die een waarschuwing oplevert:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # een stap voor elke overeenkomende kolom
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # een stap voor elk soort item
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # elke Polars-expressie
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Een actie kan elke functie zijn, en `FinalActions` voert er een uit wanneer de hele validatie klaar is: `pb.send_slack_notification()` plaatst de resultaten in Slack, en `pb.emit_otel()` stuurt ze via OpenTelemetry naar Grafana, Datadog en andere monitoringtools.

[Validatiemethoden →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Drempels →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Acties →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Elke tabel, en elk soort resultaat

Een plan hangt niet af van waar de data staat. Geef `Validate()` een DataFrame, een bestand of bestandspatroon, of een tabel in een database, en de controles worden uitgevoerd waar de data staat, via [Narwhals](https://github.com/narwhals-dev/narwhals) en [Ibis](https://github.com/ibis-project/ibis). Haal daarna de resultaten op in de vorm die de volgende stap nodig heeft.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Dertien soorten data die in één plan pb.Validate(data) samenkomen: DataFrames van Polars, Pandas en PySpark, CSV- en Parquet-bestanden, en tabellen in DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery en Databricks. Eruit komen negen soorten resultaten: het validatierapport, een rapport per stap, de falende rijen, de data opgesplitst in slagende en falende rijen, scores per kwaliteitsdimensie, JSON-resultaten, een datakaart, meldingen via Slack of OpenTelemetry, en geslaagd of gezakt voor CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # een CSV- of Parquet-bestand, of een bestandspatroon
pb.Validate("duckdb:///warehouse.ddb::orders")   # een tabel in een database
pb.Validate(spark.table("orders"))               # een PySpark-DataFrame
```

Rapporten zijn er in 40 talen (`lang="nl"`, `lang="ja"`, ...), en een validatie kan de tabel scoren op kwaliteitsdimensies zoals volledigheid en geldigheid, de resultaten vergelijken met eerdere runs, of de dataset beschrijven in een datakaart.

[Validatierapporten →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Staprapporten →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Kwaliteitsscores →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Ontdekken wat er tussen twee tabellen veranderde

`pb.compare()` brengt de rijen van twee tabellen op één lijn via een sleutel en vindt de ontbrekende, extra en gewijzigde rijen, tot op de waarden die verschillen. Het is de controle om uit te voeren na het refactoren van een pipeline, het migreren van een tabel of het ontvangen van een nieuwe extractie.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') op twee tabellen met bestellingen. De rijen staan op één lijn via order_id: bestellingen 1001, 1004 en 1005 komen overeen, het bedrag van bestelling 1002 veranderde van 40.50 naar 45.50, bestelling 1003 ontbreekt in het doel en bestelling 1006 is extra. Een kaart met het oordeel toont DIFFERENT, 3 van de 6 rijen falen, met 3 overeenkomend, 1 gewijzigd, 1 ontbrekend en 1 extra, en «1 of the 12 compared values differs».">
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

Vergelijkingen kunnen overweg met toleranties, hernoemde kolommen en tabellen die te groot zijn voor het geheugen. Dezelfde vergelijking is een validatiestap (`tbl_match()`, en `tbl_reconcile()` voor totalen die moeten kloppen), en `pb compare` voert haar uit in een shell.

[Tabellen vergelijken →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Grote bestanden →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML en de opdrachtregel

Een plan kan in een YAML-bestand staan, naast de code die het beschermt. Hier is opnieuw de snelstart:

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

`pb.yaml_interrogate("validation.yaml")` voert het uit vanuit Python, en de opdracht `pb` voert het uit vanuit een shell of een CI-job, waar de afsluitcode de build laat mislukken:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Een terminalsessie met de opdracht pb: een tabel bekijken, scannen, een rapport over de ontbrekende waarden maken en validaties uitvoeren.">
</div>

De opdracht `pb` bekijkt ook tabellen (`pb preview`), profileert ze (`pb scan`), brengt hun ontbrekende waarden in kaart (`pb missing`), voert losse controles uit (`pb validate data.csv --check rows-distinct`), vergelijkt tabellen (`pb compare`) en rapporteert over veel runs (`pb report`). Gedeelde controles kunnen met [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html) uit onderdelen worden samengesteld.

<details>
<summary>Meer terminalopnames</summary>

<br>

**Aan de slag met de CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Aan de slag met de opdracht pb.">

**Data verkennen**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Data verkennen met pb preview, pb scan en pb missing.">

**Data valideren**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Validaties uitvoeren met pb validate.">

**Polars gebruiken**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Polars-expressies uitvoeren met pb pl.">

**CI/CD-workflows**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="De afsluitcodes van pb gebruiken in een CI-job.">

</details>

[YAML-workflows →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [De `pb`-CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validatie met een LLM

Weet u niet waar u met een tabel moet beginnen? `DraftValidation` stuurt een LLM een samenvatting van de tabel (niet de tabel zelf) en krijgt een plan terug dat u ongewijzigd kunt uitvoeren, of kunt bijstellen:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (en `pb edit` in een shell) herziet een bestaand plan op basis van een instructie in gewone taal, en de validatiemethode `prompt()` controleert elke rij tegen een regel die moeilijk als code te schrijven is: «de score van de recensie past bij de tekst», bijvoorbeeld. Met de [MCP-server](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html) kan een AI-assistent in VS Code of Positron data voor u valideren.

[Plannen opstellen →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [De validatie-editor →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Data om modellen te trainen

Een model leert van alles wat in zijn trainingsdata zit: de standaardtekst, de duplicaten en elke rij uit de testset die erin is beland. De controles van Pointblank voor trainingsdata zijn gewone validatiestappen, met dezelfde rapporten, drempels en acties als alle andere:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # één document per rij

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # de kwaliteitsfilters van de Gopher-modellen
    .rows_near_distinct("text")      # bijna identieke documenten
    .col_vals_no_pii("text")         # e-mailadressen, telefoon- en kaartnummers
    .interrogate()
)

# De documenten die slagen, met één exemplaar van elke groep bijna-duplicaten
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` zoekt naar rijen van een testset die ook in de trainingsset staan, en naar labels en verdelingen die tussen de splitsingen verschillen. `Ablation` zoekt uit of de rijen die bij een stap falen het model echt schaden, door het zonder die rijen te trainen, en een datakaart (`to_data_card()`) beschrijft de dataset met de validatie als bewijs.

[Tekstcontroles →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG-controles →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Splitsingen controleren →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Data-ablatie →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Realistische testdata

`generate_dataset()` maakt synthetische data op basis van een schema, voor pipelines zonder productiedata en voor tests die hun eigen data nodig hebben. De 54 presets leveren namen, adressen, e-mailadressen, telefoonnummers en meer, consistent binnen een rij, voor elk van 100 landen of een mix daarvan:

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

Een pytest-fixture geeft elke test zijn eigen reproduceerbare data, en `check_synthetic()` meet hoe goed synthetische data een echte tabel kan vervangen.

[Testdata genereren →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [De pytest-fixture →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contracten en pipelines

Een datacontract bundelt het schema en de regels van een tabel in één draagbaar object, dat in YAML kan worden geschreven, onder versiebeheer kan staan en kan worden afgedwongen overal waar de tabel een grens passeert:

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

Contracten kunnen worden geïmporteerd uit JSON Schema, Frictionless, dbt en ODCS. Een `Pipeline` past het ene contract toe op de invoer van een transformatie en een ander op de uitvoer, en een `Standard` past dezelfde regels toe op elke tabel in een map of database.

[Datacontracten →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Datastandaarden →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## En nog veel meer

| | |
| --- | --- |
| **Data-inspectie** | `preview()`, `col_summary_tbl()` en `missing_vals_tbl()` tonen een tabel voordat u die valideert, en `DataScan` profileert haar en vindt afwijkingen tussen versies ([handleiding](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segmenten** | Een stap apart uitvoeren voor elke regio, maand of andere groep rijen ([handleiding](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Gecodeerde ontbrekende waarden** | Codes zoals `-99` of `"refused"` als ontbrekend behandelen, per reden, met `MissingSpec` ([handleiding](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Geneste data** | De velden van struct-kolommen en de lengtes en elementen van lijsten controleren ([handleiding](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Geospatiale data** | Controleren of coördinaten en geometrieën geldig zijn, binnen een regio liggen en in de verwachte CRS staan ([handleiding](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Geschiedenis en trends** | Elke run vergelijken met eerdere runs en metingen markeren die van hun gebruikelijke waarden afwijken ([handleiding](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Veel validaties** | Rapporteren over een reeks validaties tegelijk, of over de resultaatbestanden van geplande jobs met `pb report` ([handleiding](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Herbruikbare plannen** | Stappen delen tussen plannen, en een plan schrijven als Python of YAML ([handleiding](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Metadata importeren** | Metadata van SPSS, Stata, SAS, Frictionless en Define-XML omzetten in validaties ([handleiding](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Klinische data** | SDTM- en ADaM-datasets controleren tegen de CDISC-standaarden en de conformiteitsregels voor indieningen uitvoeren ([handleiding](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitoring** | Resultaten via OpenTelemetry naar Grafana, Datadog en andere tools sturen ([handleiding](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Een validatie uitvoeren als model in een [ccflow](https://github.com/Point72/ccflow)-workflow ([handleiding](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

De [gebruikershandleiding](https://posit-dev.github.io/pointblank/user-guide/) behandelt dit allemaal, de [demo's](https://posit-dev.github.io/pointblank/examples/) laten het in actie zien en de [API-referentie](https://posit-dev.github.io/pointblank/reference/) documenteert elke functie.

## Word lid van de community

We horen graag van u:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) voor bugmeldingen en functieverzoeken
- [Discord](https://discord.com/invite/YH7CybCNCQ) voor discussies en hulp

Er zijn veel manieren om bij te dragen. Sommige kosten een paar minuten (een typfout verbeteren, de documentatie verbeteren, een issue openen voor een functie of probleem) en andere meer tijd (vragen beantwoorden, of een PR met codewijzigingen insturen). Alle hulp wordt zeer gewaardeerd! De [richtlijnen voor bijdragen](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) leggen uit hoe u begint.

## Pointblank voor R

Er is ook een versie van Pointblank voor R, die sinds 2017 beschikbaar is en veel wordt gebruikt in de R-community. Die vindt u op [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Gedragscode

Houd er rekening mee dat het Pointblank-project wordt uitgebracht met een [gedragscode voor bijdragers](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). Door deel te nemen aan dit project gaat u ermee akkoord de voorwaarden ervan na te leven.

## Licentie

Pointblank valt onder de MIT-licentie.

© Posit Software, PBC.

## Bestuur

Dit project wordt voornamelijk onderhouden door [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). Andere auteurs kunnen af en toe helpen met sommige van deze taken.
