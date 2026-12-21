<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="Le logo de Pointblank s'élève au-dessus d'une grille de points, tandis qu'une ligne de balayage rouge la traverse, colore en vert les points qui réussissent et laisse en rouge ceux qui échouent. En dessous : « Data validation for Python, with reports everyone can read », puis 76 méthodes de validation, 11 backends de données, 40 langues de rapport et 100 pays de données de test, puis pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Versions de Python"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Téléchargements"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="Licence MIT"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Couverture"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentation</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Guide de l'utilisateur</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">Référence de l'API</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Démos</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">Le livre</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.de.md">Deutsch</a> ·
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

**Pointblank** est une bibliothèque de validation de données pour Python. Vous décrivez ce à quoi vos données doivent ressembler sous la forme d'un plan d'étapes de validation, Pointblank vérifie chaque valeur par rapport à ce plan, et les résultats vous parviennent sous la forme d'**un rapport que tout le monde peut lire** : les personnes qui ont écrit les vérifications, celles à qui appartiennent les données, et celles qui ont seulement besoin de savoir si elles sont utilisables.

Le même plan fonctionne avec Polars et Pandas, avec PySpark, et avec les tables de DuckDB, PostgreSQL, Snowflake, BigQuery et d'autres bases de données, où les vérifications s'exécutent dans la base elle-même. Et il va aussi loin que nécessaire : seuils et alertes, YAML et ligne de commande pour les pipelines, comparaison de tables, contrats de données, données de test pour 100 pays, vérifications des données d'entraînement, et plans rédigés par un LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Une validation de small_table en trois panneaux. À gauche, le plan : pb.Validate(small_table, thresholds=(1, 3, 5)) avec sept étapes et .interrogate(). Au milieu, les 13 lignes de la table, où chaque étape met en évidence sa colonne et marque en rouge les valeurs en échec, et un contour en pointillés entoure les deux lignes qui ne sont pas distinctes. À droite, le rapport se remplit d'une ligne par étape : col_vals_le sur c échoue pour 8 valeurs sur 13 et est critique, col_vals_ge sur a échoue pour 4 et est une erreur, col_vals_not_null et rows_distinct échouent pour 2 chacune et sont des avertissements, et les trois autres réussissent.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** est un livre gratuit (en anglais) sur la validation de données avec Pointblank, en cours d'écriture. Il couvre tout, des premiers pas aux modèles de validation avancés et aux flux de travail assistés par l'IA.

## Installation

```bash
pip install pointblank
```

ou, depuis conda-forge :

```bash
conda install conda-forge::pointblank
```

Pointblank nécessite Python 3.10 ou une version ultérieure, ainsi qu'une bibliothèque de DataFrames. Les extras en ajoutent une, ou le backend d'une base de données :

```bash
pip install "pointblank[pl]"         # avec Polars
pip install "pointblank[pd]"         # avec Pandas
pip install "pointblank[duckdb]"     # DuckDB (de même pour postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks et pyspark)
```

D'autres extras activent des fonctionnalités : `generate` (plans rédigés par un LLM), `mcp` (le serveur MCP), `otel` (OpenTelemetry), `geo` (vérifications géospatiales), `cdisc` (normes de données cliniques) et `hydra` (configurations YAML composées). Le [guide d'installation](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) en donne la liste complète.

## Démarrage rapide

Voici la validation de la figure ci-dessus. Chaque étape vérifie une chose à propos de la table, et les seuils indiquent combien de valeurs en échec déclenchent un « warning », une « error » et un « critical ». Avec `lang="fr"`, le rapport est en français :

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="fr")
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

Dans un notebook, `validation` affiche le rapport (ailleurs, `validation.get_tabular_report().show("browser")` l'ouvre dans un navigateur) :

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.fr.png" width="100%" alt="Le rapport de validation de Pointblank pour le démarrage rapide, en français. Une ligne pour chacune des sept étapes montre la méthode et la colonne de l'étape, les valeurs auxquelles elle compare, ses 13 unités de test et le nombre et la part de celles qui réussissent et qui échouent, des cercles pleins pour les seuils warning, error et critical qu'elle a dépassés, et un bouton CSV pour télécharger ses lignes en échec. Une bande de couleur à gauche de chaque ligne donne son état : vert pour les trois qui réussissent, rouge pour l'étape critique col_vals_le, jaune pour l'erreur de col_vals_ge, et gris pour les deux avertissements.">
</p>

Chaque résultat du rapport est aussi accessible dans le code :

```python
validation.get_step_report(i=2)                  # les lignes en échec de l'étape 2, en contexte
validation.get_data_extracts(i=2, frame=True)    # les mêmes lignes, sous forme de DataFrame
validation.get_sundered_data(type="pass")        # les lignes qui réussissent toutes les étapes
validation.all_passed()                          # False
```

[Commencer avec Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Une méthode pour chaque type de vérification

Pointblank propose 76 méthodes de validation, des comparaisons et des motifs aux agrégats, à la fraîcheur, aux valeurs aberrantes, aux géométries et à la qualité des textes destinés à entraîner un modèle. Chacune peut vérifier plusieurs colonnes à la fois, s'exécuter séparément pour chaque groupe de lignes, ou vérifier une copie transformée de la table.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Les 76 méthodes de validation en neuf groupes de couleur : comparaisons (8, comme col_vals_gt et col_vals_between), ensembles et motifs (6, comme col_vals_in_set et col_vals_regex), valeurs manquantes (9), tendances et valeurs aberrantes (4), lignes et tables (9, comme rows_distinct, col_schema_match et tbl_match), personnalisées et IA (5, comme col_vals_expr, col_vals_sql et prompt), agrégats (15, les familles col_sum, col_avg et col_sd), texte et ML (8, comme col_vals_text_quality et col_vals_no_pii), et géospatial (12).">
  </picture>
</p>

Voici un plan pour une table d'achats dans un jeu. Ses seuils sont des parts de valeurs en échec (1 %, 5 % et 10 %), et une action signale toute étape qui déclenche un avertissement :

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
    .col_vals_not_null(pb.ends_with("_id"))                    # une étape par colonne correspondante
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # une étape par type d'article
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # n'importe quelle expression Polars
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Une action peut être n'importe quelle fonction, et `FinalActions` en exécute une lorsque toute la validation est terminée : `pb.send_slack_notification()` publie les résultats sur Slack, et `pb.emit_otel()` les envoie à Grafana, Datadog et d'autres outils de surveillance via OpenTelemetry.

[Méthodes de validation →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Seuils →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Actions →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## N'importe quelle table, et toutes sortes de résultats

Un plan ne dépend pas de l'endroit où se trouvent les données. Passez à `Validate()` un DataFrame, un fichier ou un motif de fichiers, ou une table d'une base de données, et les vérifications s'exécutent là où vivent les données, grâce à [Narwhals](https://github.com/narwhals-dev/narwhals) et [Ibis](https://github.com/ibis-project/ibis). Récupérez ensuite les résultats sous la forme dont l'étape suivante a besoin.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Treize types de données convergent vers un seul plan pb.Validate(data) : des DataFrames Polars, Pandas et PySpark, des fichiers CSV et Parquet, et des tables DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery et Databricks. En sortent neuf types de résultats : le rapport de validation, un rapport par étape, les lignes en échec, les données séparées en lignes qui réussissent et lignes qui échouent, des scores par dimension de qualité, les résultats en JSON, une fiche de données, des alertes sur Slack ou OpenTelemetry, et un succès ou un échec pour la CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # un fichier CSV ou Parquet, ou un motif de fichiers
pb.Validate("duckdb:///warehouse.ddb::orders")   # une table d'une base de données
pb.Validate(spark.table("orders"))               # un DataFrame PySpark
```

Les rapports existent en 40 langues (`lang="fr"`, `lang="ja"`, ...), et une validation peut noter la table selon des dimensions de qualité comme la complétude et la validité, comparer ses résultats à ceux des exécutions précédentes, ou décrire le jeu de données dans une fiche de données.

[Rapports de validation →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Rapports d'étape →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Scores de qualité →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Trouver ce qui a changé entre deux tables

`pb.compare()` aligne les lignes de deux tables selon une clé et trouve les lignes manquantes, en trop ou modifiées, jusqu'aux valeurs qui diffèrent. C'est la vérification à faire après avoir remanié un pipeline, migré une table ou reçu un nouvel extrait.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') sur deux tables de commandes. Les lignes sont alignées par order_id : les commandes 1001, 1004 et 1005 correspondent, le montant de la commande 1002 est passé de 40.50 à 45.50, la commande 1003 manque dans la cible, et la commande 1006 est en trop. Une carte de verdict indique DIFFERENT, 3 lignes sur 6 en échec, avec 3 correspondances, 1 modification, 1 manquante et 1 en trop, et « 1 of the 12 compared values differs ».">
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

Les comparaisons gèrent les tolérances, les colonnes renommées et les tables trop grandes pour la mémoire. La même comparaison est une étape de validation (`tbl_match()`, et `tbl_reconcile()` pour des totaux qui doivent concorder), et `pb compare` l'exécute dans un terminal.

[Comparer des tables →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Fichiers volumineux →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML et la ligne de commande

Un plan peut se trouver dans un fichier YAML, à côté du code qu'il protège. Voici à nouveau le démarrage rapide :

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

`pb.yaml_interrogate("validation.yaml")` l'exécute depuis Python, et la commande `pb` l'exécute depuis un terminal ou une tâche de CI, où le code de sortie fait échouer le build :

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Une session de terminal avec la commande pb : aperçu d'une table, analyse de la table, rapport sur ses valeurs manquantes et exécution de validations.">
</div>

La commande `pb` permet aussi d'afficher un aperçu des tables (`pb preview`), de les profiler (`pb scan`), de cartographier leurs valeurs manquantes (`pb missing`), d'exécuter des vérifications ponctuelles (`pb validate data.csv --check rows-distinct`), de comparer des tables (`pb compare`) et de produire des rapports sur de nombreuses exécutions (`pb report`). Des vérifications partagées peuvent être composées à partir de morceaux avec [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>Plus d'enregistrements de terminal</summary>

<br>

**Premiers pas avec la CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Premiers pas avec la commande pb.">

**Explorer les données**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Explorer des données avec pb preview, pb scan et pb missing.">

**Valider les données**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Exécuter des validations avec pb validate.">

**Utiliser Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Exécuter des expressions Polars avec pb pl.">

**Flux de travail CI/CD**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Utiliser les codes de sortie de pb dans une tâche de CI.">

</details>

[Flux de travail YAML →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [La CLI `pb` →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## La validation avec un LLM

Vous ne savez pas par où commencer avec une table ? `DraftValidation` envoie à un LLM un résumé de la table (et non la table elle-même) et reçoit en retour un plan que vous pouvez exécuter tel quel, ou ajuster :

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (et `pb edit` dans un terminal) révise un plan existant à partir d'une instruction en langage courant, et la méthode de validation `prompt()` vérifie chaque ligne par rapport à une règle difficile à écrire en code : « la note de l'avis correspond à son texte », par exemple. Avec le [serveur MCP](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html), un assistant IA dans VS Code ou Positron peut valider des données pour vous.

[Rédiger des plans →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [L'éditeur de validation →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Des données pour entraîner des modèles

Un modèle apprend de tout ce qui se trouve dans ses données d'entraînement : le texte passe-partout, les doublons, et toutes les lignes du jeu de test qui s'y sont glissées. Les vérifications de Pointblank pour les données d'entraînement sont des étapes de validation ordinaires, avec les mêmes rapports, seuils et actions que les autres :

```python
corpus = pl.read_parquet("web_corpus.parquet")   # un document par ligne

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # les filtres de qualité des modèles Gopher
    .rows_near_distinct("text")      # les documents presque identiques
    .col_vals_no_pii("text")         # adresses e-mail, numéros de téléphone et de carte
    .interrogate()
)

# Les documents qui réussissent, avec une seule copie de chaque groupe de quasi-doublons
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` recherche les lignes d'un jeu de test qui se trouvent aussi dans le jeu d'entraînement, ainsi que les étiquettes et les distributions qui diffèrent entre les partitions. `Ablation` détermine si les lignes en échec d'une étape nuisent réellement au modèle, en l'entraînant sans elles, et une fiche de données (`to_data_card()`) décrit le jeu de données avec la validation comme preuve.

[Vérifications de texte →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [Vérifications RAG →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Vérifier les partitions →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Ablation de données →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Des données de test réalistes

`generate_dataset()` crée des données synthétiques à partir d'un schéma, pour les pipelines sans données de production et pour les tests qui ont besoin de leurs propres données. Ses 54 préréglages fournissent des noms, adresses, e-mails, numéros de téléphone et bien plus, cohérents au sein d'une même ligne, pour n'importe lequel de 100 pays ou un mélange de plusieurs :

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

Une fixture pytest donne à chaque test ses propres données reproductibles, et `check_synthetic()` mesure à quel point des données synthétiques peuvent remplacer une vraie table.

[Générer des données de test →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [La fixture pytest →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contrats et pipelines

Un contrat de données réunit le schéma et les règles d'une table dans un objet portable, qui peut être écrit en YAML, conservé dans un gestionnaire de versions et appliqué partout où la table franchit une frontière :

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

Les contrats peuvent être importés depuis JSON Schema, Frictionless, dbt et ODCS. Un `Pipeline` applique un contrat à l'entrée d'une transformation et un autre à sa sortie, et un `Standard` applique les mêmes règles à chaque table d'un répertoire ou d'une base de données.

[Contrats de données →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Normes de données →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## Et plus encore

| | |
| --- | --- |
| **Inspection des données** | `preview()`, `col_summary_tbl()` et `missing_vals_tbl()` montrent une table avant de la valider, et `DataScan` la profile et repère la dérive entre ses versions ([guide](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segments** | Exécuter une étape séparément pour chaque région, chaque mois ou tout autre groupe de lignes ([guide](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Valeurs manquantes codées** | Traiter des codes comme `-99` ou `"refused"` comme manquants, par motif, avec `MissingSpec` ([guide](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Données imbriquées** | Vérifier les champs des colonnes struct, ainsi que la longueur et les éléments des listes ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Données géospatiales** | Vérifier que les coordonnées et les géométries sont valides, à l'intérieur d'une région, et dans le CRS attendu ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Historique et tendances** | Comparer chaque exécution aux précédentes, et signaler les mesures qui s'écartent de leurs valeurs habituelles ([guide](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Plusieurs validations** | Produire un rapport sur un ensemble de validations, ou sur les fichiers de résultats de tâches planifiées avec `pb report` ([guide](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Plans réutilisables** | Partager des étapes entre plans, et écrire un plan sous forme de Python ou de YAML ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Import de métadonnées** | Transformer des métadonnées SPSS, Stata, SAS, Frictionless et Define-XML en validations ([guide](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Données cliniques** | Vérifier des jeux de données SDTM et ADaM par rapport aux normes CDISC, et exécuter les règles de conformité des soumissions ([guide](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Surveillance** | Envoyer les résultats à Grafana, Datadog et d'autres outils via OpenTelemetry ([guide](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Exécuter une validation en tant que modèle dans un flux de travail [ccflow](https://github.com/Point72/ccflow) ([guide](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

Le [guide de l'utilisateur](https://posit-dev.github.io/pointblank/user-guide/) couvre tout cela, les [démos](https://posit-dev.github.io/pointblank/examples/) le montrent à l'œuvre, et la [référence de l'API](https://posit-dev.github.io/pointblank/reference/) documente chaque fonction.

## Rejoignez la communauté

Nous aimerions avoir de vos nouvelles :

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) pour les rapports de bogues et les demandes de fonctionnalités
- [Discord](https://discord.com/invite/YH7CybCNCQ) pour les discussions et l'aide

Il y a de nombreuses façons de contribuer. Certaines ne prennent que quelques minutes (corriger une coquille, améliorer la documentation, signaler un problème ou demander une fonctionnalité) et d'autres demandent plus de temps (répondre aux questions, ou soumettre une PR avec des modifications de code). Toute aide est vraiment appréciée ! Les [directives de contribution](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) expliquent comment commencer.

## Pointblank pour R

Il existe aussi une version de Pointblank pour R, disponible depuis 2017 et largement utilisée dans la communauté R. Elle se trouve sur [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Code de conduite

Veuillez noter que le projet Pointblank est publié avec un [code de conduite pour les contributeurs](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). En participant à ce projet, vous acceptez d'en respecter les termes.

## Licence

Pointblank est distribué sous licence MIT.

© Posit Software, PBC.

## Gouvernance

Ce projet est principalement maintenu par [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). D'autres auteurs peuvent occasionnellement aider à certaines de ces tâches.
