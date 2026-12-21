<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="Il logo di Pointblank emerge sopra una griglia di punti, mentre una linea di scansione rossa la attraversa, colora di verde i punti che superano il controllo e lascia rossi quelli che falliscono. Sotto: «Data validation for Python, with reports everyone can read», poi 76 metodi di validazione, 11 backend di dati, 40 lingue per i report e 100 paesi per i dati di test, poi pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Versioni di Python"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Download"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="Licenza MIT"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Copertura"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentazione</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Guida utente</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">Riferimento API</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demo</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">Il libro</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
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

**Pointblank** è una libreria di validazione dei dati per Python. Descrivete come devono essere i vostri dati in un piano di passaggi di validazione, Pointblank controlla ogni valore rispetto al piano, e i risultati arrivano come **un report che tutti possono leggere**: chi ha scritto i controlli, chi è responsabile dei dati e chi ha solo bisogno di sapere se sono utilizzabili.

Lo stesso piano funziona con Polars e Pandas, con PySpark e con le tabelle di DuckDB, PostgreSQL, Snowflake, BigQuery e altri database, dove i controlli vengono eseguiti nel database stesso. E da lì arriva fin dove serve: soglie e avvisi, YAML e una riga di comando per le pipeline, confronto tra tabelle, contratti di dati, dati di test per 100 paesi, controlli per i dati di addestramento e piani scritti da un LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Una validazione di small_table in tre pannelli. A sinistra, il piano: pb.Validate(small_table, thresholds=(1, 3, 5)) con sette passaggi e .interrogate(). Al centro, le 13 righe della tabella, dove ogni passaggio evidenzia la sua colonna e segna in rosso i valori che falliscono, e un contorno tratteggiato indica le due righe che non sono distinte. A destra, il report si riempie di una riga per passaggio: col_vals_le su c fallisce per 8 valori su 13 ed è critico, col_vals_ge su a fallisce per 4 ed è un errore, col_vals_not_null e rows_distinct falliscono per 2 ciascuno e sono avvisi, e gli altri tre superano il controllo.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** è un libro gratuito (in inglese) sulla validazione dei dati con Pointblank, in fase di scrittura. Copre tutto, dai primi passi ai modelli di validazione avanzati e ai flussi di lavoro assistiti dall'IA.

## Installazione

```bash
pip install pointblank
```

oppure, da conda-forge:

```bash
conda install conda-forge::pointblank
```

Pointblank richiede Python 3.10 o successivo e una libreria di DataFrame con cui lavorare. Gli extra ne aggiungono una, oppure il backend per un database:

```bash
pip install "pointblank[pl]"         # con Polars
pip install "pointblank[pd]"         # con Pandas
pip install "pointblank[duckdb]"     # DuckDB (e allo stesso modo postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks e pyspark)
```

Altri extra attivano funzionalità: `generate` (piani scritti da un LLM), `mcp` (il server MCP), `otel` (OpenTelemetry), `geo` (controlli geospaziali), `cdisc` (standard per i dati clinici) e `hydra` (configurazioni YAML composte). La [guida all'installazione](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) riporta l'elenco completo.

## Avvio rapido

Questa è la validazione della figura qui sopra. Ogni passaggio controlla un aspetto della tabella, e le soglie indicano quanti valori che falliscono producono un 'warning', un 'error' e un 'critical'. Con `lang="it"`, il report è in italiano:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="it")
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

In un notebook, `validation` mostra il report (altrove, `validation.get_tabular_report().show("browser")` lo apre in un browser):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.it.png" width="100%" alt="Il report di validazione di Pointblank per l'avvio rapido, in italiano. Una riga per ciascuno dei sette passaggi mostra il metodo e la colonna del passaggio, i valori con cui confronta, le sue 13 unità di test e il numero e la quota di quelle che superano e falliscono, cerchi pieni per le soglie warning, error e critical superate, e un pulsante CSV per scaricare le righe che falliscono. Una striscia colorata a sinistra di ogni riga ne indica lo stato: verde per i tre che superano, rosso per il passaggio critico col_vals_le, giallo per l'errore di col_vals_ge e grigio per i due avvisi.">
</p>

Ogni risultato del report è disponibile anche nel codice:

```python
validation.get_step_report(i=2)                  # le righe che falliscono il passaggio 2, nel contesto
validation.get_data_extracts(i=2, frame=True)    # le stesse righe, come DataFrame
validation.get_sundered_data(type="pass")        # le righe che superano ogni passaggio
validation.all_passed()                          # False
```

[Iniziare con Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Un metodo per ogni tipo di controllo

Pointblank ha 76 metodi di validazione, dai confronti e dai pattern agli aggregati, all'aggiornamento dei dati, ai valori anomali, alle geometrie e alla qualità dei testi per addestrare un modello. Ognuno può controllare molte colonne alla volta, essere eseguito separatamente per ogni gruppo di righe o controllare una copia trasformata della tabella.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Tutti i 76 metodi di validazione in nove gruppi colorati: confronti (8, come col_vals_gt e col_vals_between), insiemi e pattern (6, come col_vals_in_set e col_vals_regex), valori mancanti (9), tendenze e valori anomali (4), righe e tabelle (9, come rows_distinct, col_schema_match e tbl_match), personalizzati e IA (5, come col_vals_expr, col_vals_sql e prompt), aggregati (15, le famiglie col_sum, col_avg e col_sd), testo e ML (8, come col_vals_text_quality e col_vals_no_pii) e geospaziali (12).">
  </picture>
</p>

Ecco un piano per una tabella di acquisti in un gioco. Le sue soglie sono quote di valori che falliscono (1%, 5% e 10%), e un'azione segnala ogni passaggio che fa scattare un avviso:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # un passaggio per ogni colonna corrispondente
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # un passaggio per ogni tipo di articolo
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # qualsiasi espressione Polars
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Un'azione può essere qualsiasi funzione, e `FinalActions` ne esegue una quando l'intera validazione è terminata: `pb.send_slack_notification()` pubblica i risultati su Slack, e `pb.emit_otel()` li invia a Grafana, Datadog e altri strumenti di monitoraggio tramite OpenTelemetry.

[Metodi di validazione →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Soglie →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Azioni →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Qualsiasi tabella, e ogni tipo di risultato

Un piano non dipende da dove si trovano i dati. Passate a `Validate()` un DataFrame, un file o un pattern di file, oppure una tabella in un database, e i controlli vengono eseguiti dove risiedono i dati, tramite [Narwhals](https://github.com/narwhals-dev/narwhals) e [Ibis](https://github.com/ibis-project/ibis). Poi ottenete i risultati nella forma che serve al passaggio successivo.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Tredici tipi di dati confluiscono in un unico piano pb.Validate(data): DataFrame di Polars, Pandas e PySpark, file CSV e Parquet, e tabelle di DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery e Databricks. Ne escono nove tipi di risultati: il report di validazione, un report per ogni passaggio, le righe che falliscono, i dati divisi in righe che superano e righe che falliscono, punteggi per dimensione di qualità, risultati in JSON, una scheda dei dati, avvisi su Slack o OpenTelemetry, e un esito positivo o negativo per la CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # un file CSV o Parquet, o un pattern di file
pb.Validate("duckdb:///warehouse.ddb::orders")   # una tabella in un database
pb.Validate(spark.table("orders"))               # un DataFrame PySpark
```

I report sono disponibili in 40 lingue (`lang="it"`, `lang="ja"`, ...), e una validazione può assegnare alla tabella un punteggio su dimensioni di qualità come completezza e validità, confrontare i suoi risultati con le esecuzioni precedenti o descrivere il dataset in una scheda dei dati.

[Report di validazione →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Report dei passaggi →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Punteggi di qualità →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Trovare cosa è cambiato tra due tabelle

`pb.compare()` allinea le righe di due tabelle in base a una chiave e trova le righe mancanti, in più o modificate, fino ai valori che differiscono. È il controllo da fare dopo aver ristrutturato una pipeline, migrato una tabella o ricevuto una nuova estrazione.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') su due tabelle di ordini. Le righe sono allineate per order_id: gli ordini 1001, 1004 e 1005 corrispondono, l'importo dell'ordine 1002 è passato da 40.50 a 45.50, l'ordine 1003 manca nella destinazione e l'ordine 1006 è in più. Una scheda con il verdetto indica DIFFERENT, 3 righe su 6 falliscono, con 3 corrispondenti, 1 modificata, 1 mancante e 1 in più, e «1 of the 12 compared values differs».">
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

I confronti gestiscono tolleranze, colonne rinominate e tabelle troppo grandi per la memoria. Lo stesso confronto è un passaggio di validazione (`tbl_match()`, e `tbl_reconcile()` per totali che devono coincidere), e `pb compare` lo esegue in una shell.

[Confrontare tabelle →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [File di grandi dimensioni →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML e la riga di comando

Un piano può stare in un file YAML accanto al codice che protegge. Ecco di nuovo l'avvio rapido:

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

`pb.yaml_interrogate("validation.yaml")` lo esegue da Python, e il comando `pb` lo esegue da una shell o da un job di CI, dove il codice di uscita fa fallire la build:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Una sessione di terminale con il comando pb: anteprima di una tabella, sua analisi, report dei suoi valori mancanti ed esecuzione di validazioni.">
</div>

Il comando `pb` mostra anche anteprime delle tabelle (`pb preview`), ne crea profili (`pb scan`), mappa i loro valori mancanti (`pb missing`), esegue controlli singoli (`pb validate data.csv --check rows-distinct`), confronta tabelle (`pb compare`) e produce report su molte esecuzioni (`pb report`). I controlli condivisi possono essere composti a partire da parti con [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>Altre registrazioni del terminale</summary>

<br>

**Primi passi con la CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Primi passi con il comando pb.">

**Esplorare i dati**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Esplorare i dati con pb preview, pb scan e pb missing.">

**Validare i dati**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Eseguire validazioni con pb validate.">

**Usare Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Eseguire espressioni Polars con pb pl.">

**Flussi di lavoro CI/CD**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Usare i codici di uscita di pb in un job di CI.">

</details>

[Flussi di lavoro YAML →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [La CLI `pb` →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validazione con un LLM

Non sapete da dove cominciare con una tabella? `DraftValidation` invia a un LLM un riepilogo della tabella (non la tabella stessa) e riceve un piano che potete eseguire così com'è, o modificare:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (e `pb edit` in una shell) rivede un piano esistente a partire da un'istruzione in linguaggio comune, e il metodo di validazione `prompt()` controlla ogni riga rispetto a una regola difficile da scrivere come codice: «il voto della recensione corrisponde al suo testo», per esempio. Con il [server MCP](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html), un assistente IA in VS Code o Positron può validare i dati per voi.

[Scrivere piani →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [L'editor di validazione →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Dati per addestrare modelli

Un modello impara da tutto ciò che si trova nei suoi dati di addestramento: il testo standard, i duplicati e le righe del test set che vi sono finite dentro. I controlli di Pointblank per i dati di addestramento sono normali passaggi di validazione, con gli stessi report, soglie e azioni di qualsiasi altro:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # un documento per riga

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # i filtri di qualità dei modelli Gopher
    .rows_near_distinct("text")      # documenti quasi uguali
    .col_vals_no_pii("text")         # indirizzi e-mail, numeri di telefono e di carta
    .interrogate()
)

# I documenti che superano i controlli, con una copia di ogni gruppo di quasi duplicati
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` cerca le righe di un test set che si trovano anche nel training set, e le etichette e le distribuzioni che differiscono tra le suddivisioni. `Ablation` scopre se le righe che falliscono un passaggio danneggiano davvero il modello, addestrandolo senza di esse, e una scheda dei dati (`to_data_card()`) descrive il dataset con la validazione come prova.

[Controlli sul testo →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [Controlli RAG →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Controllare le suddivisioni →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Ablazione dei dati →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Dati di test realistici

`generate_dataset()` crea dati sintetici a partire da uno schema, per pipeline senza dati di produzione e per test che hanno bisogno di dati propri. I suoi 54 preset forniscono nomi, indirizzi, e-mail, numeri di telefono e altro ancora, coerenti all'interno di una riga, per uno qualsiasi di 100 paesi o per un loro mix:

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

Una fixture di pytest dà a ogni test i propri dati riproducibili, e `check_synthetic()` misura quanto bene dei dati sintetici possono sostituire una tabella reale.

[Generare dati di test →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [La fixture di pytest →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contratti e pipeline

Un contratto di dati riunisce lo schema e le regole di una tabella in un oggetto portabile, che può essere scritto in YAML, tenuto sotto controllo di versione e applicato ovunque la tabella attraversi un confine:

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

I contratti possono essere importati da JSON Schema, Frictionless, dbt e ODCS. Una `Pipeline` applica un contratto all'ingresso di una trasformazione e un altro alla sua uscita, e uno `Standard` applica le stesse regole a ogni tabella di una directory o di un database.

[Contratti di dati →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipeline →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Standard di dati →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## E molto altro

| | |
| --- | --- |
| **Ispezione dei dati** | `preview()`, `col_summary_tbl()` e `missing_vals_tbl()` mostrano una tabella prima di validarla, e `DataScan` ne crea un profilo e individua le derive tra versioni ([guida](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segmenti** | Eseguire un passaggio separatamente per ogni regione, mese o altro gruppo di righe ([guida](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Valori mancanti codificati** | Trattare codici come `-99` o `"refused"` come mancanti, per motivo, con `MissingSpec` ([guida](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Dati annidati** | Controllare i campi delle colonne struct e le lunghezze e gli elementi delle liste ([guida](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Dati geospaziali** | Controllare che coordinate e geometrie siano valide, all'interno di una regione e nel CRS previsto ([guida](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Storico e tendenze** | Confrontare ogni esecuzione con le precedenti e segnalare le misure che si discostano dai loro valori abituali ([guida](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Molte validazioni** | Produrre un report su un insieme di validazioni, o sui file di risultati di job pianificati con `pb report` ([guida](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Piani riutilizzabili** | Condividere passaggi tra piani e scrivere un piano come Python o YAML ([guida](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Importazione di metadati** | Trasformare metadati SPSS, Stata, SAS, Frictionless e Define-XML in validazioni ([guida](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Dati clinici** | Controllare dataset SDTM e ADaM rispetto agli standard CDISC ed eseguire le regole di conformità per le sottomissioni ([guida](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitoraggio** | Inviare i risultati a Grafana, Datadog e altri strumenti tramite OpenTelemetry ([guida](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Eseguire una validazione come modello in un flusso di lavoro [ccflow](https://github.com/Point72/ccflow) ([guida](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

La [guida utente](https://posit-dev.github.io/pointblank/user-guide/) copre tutto questo, le [demo](https://posit-dev.github.io/pointblank/examples/) lo mostrano all'opera e il [riferimento API](https://posit-dev.github.io/pointblank/reference/) documenta ogni funzione.

## Unitevi alla community

Ci piacerebbe sentirvi:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) per segnalazioni di bug e richieste di funzionalità
- [Discord](https://discord.com/invite/YH7CybCNCQ) per discussioni e aiuto

Ci sono molti modi per contribuire. Alcuni richiedono pochi minuti (correggere un refuso, migliorare la documentazione, aprire una issue per una funzionalità o un problema) e altri più tempo (rispondere alle domande, o inviare una PR con modifiche al codice). Ogni contributo è molto apprezzato! Le [linee guida per i contributi](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) spiegano come iniziare.

## Pointblank per R

Esiste anche una versione di Pointblank per R, disponibile dal 2017 e molto usata nella community R. Si trova su [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Codice di condotta

Si prega di notare che il progetto Pointblank è pubblicato con un [codice di condotta per i contributori](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). Partecipando a questo progetto, accettate di rispettarne i termini.

## Licenza

Pointblank è distribuito con licenza MIT.

© Posit Software, PBC.

## Governance

Questo progetto è mantenuto principalmente da [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). Altri autori possono occasionalmente aiutare con alcune di queste attività.
