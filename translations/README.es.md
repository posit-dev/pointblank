<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="El logotipo de Pointblank se eleva sobre una cuadrícula de puntos, mientras una línea de escaneo roja la recorre, vuelve verdes los puntos que pasan y deja rojos los que fallan. Debajo: «Data validation for Python, with reports everyone can read», luego 74 métodos de validación, 11 backends de datos, 40 idiomas de informe y 100 países de datos de prueba, y luego pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Versiones de Python"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Descargas"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="Licencia MIT"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Cobertura"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentación</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Guía del usuario</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">Referencia de la API</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demos</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">El libro</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** es una biblioteca de validación de datos para Python. Usted describe cómo deben ser sus datos en un plan de pasos de validación, Pointblank comprueba cada valor con respecto a ese plan, y los resultados llegan como **un informe que todo el mundo puede leer**: quienes escribieron las comprobaciones, quienes son responsables de los datos y quienes solo necesitan saber si se pueden usar.

El mismo plan funciona con Polars y Pandas, con PySpark y con tablas de DuckDB, PostgreSQL, Snowflake, BigQuery y otras bases de datos, donde las comprobaciones se ejecutan en la propia base de datos. Y desde ahí llega tan lejos como necesite: umbrales y alertas, YAML y una línea de comandos para pipelines, comparación de tablas, contratos de datos, datos de prueba para 100 países, comprobaciones de datos de entrenamiento y planes redactados por un LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Una validación de small_table en tres paneles. A la izquierda, el plan: pb.Validate(small_table, thresholds=(1, 3, 5)) con siete pasos y .interrogate(). En el centro, las 13 filas de la tabla, donde cada paso resalta su columna y marca en rojo los valores que fallan, y un contorno discontinuo señala las dos filas que no son distintas. A la derecha, el informe se llena con una fila por paso: col_vals_le en c falla en 8 de 13 y es crítico, col_vals_ge en a falla en 4 y es un error, col_vals_not_null y rows_distinct fallan en 2 cada uno y son advertencias, y los otros tres pasan.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** es un libro gratuito (en inglés) sobre la validación de datos con Pointblank, que se está escribiendo ahora. Cubre todo, desde los primeros pasos hasta patrones de validación avanzados y flujos de trabajo asistidos por IA.

## Instalación

```bash
pip install pointblank
```

o, desde conda-forge:

```bash
conda install conda-forge::pointblank
```

Pointblank necesita Python 3.10 o posterior y una biblioteca de DataFrames con la que trabajar. Los extras añaden una, o el backend de una base de datos:

```bash
pip install "pointblank[pl]"         # con Polars
pip install "pointblank[pd]"         # con Pandas
pip install "pointblank[duckdb]"     # DuckDB (y del mismo modo postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks y pyspark)
```

Otros extras activan funciones: `generate` (planes redactados por un LLM), `mcp` (el servidor MCP), `otel` (OpenTelemetry), `geo` (comprobaciones geoespaciales), `cdisc` (estándares de datos clínicos) y `hydra` (configuraciones YAML compuestas). La [guía de instalación](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) tiene la lista completa.

## Inicio rápido

Esta es la validación de la figura anterior. Cada paso comprueba una cosa de la tabla, y los umbrales indican cuántos valores que fallan producen un 'warning', un 'error' y un 'critical'. Con `lang="es"`, el informe está en español:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="es")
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

En un notebook, `validation` muestra el informe (en otros entornos, `validation.get_tabular_report().show("browser")` lo abre en un navegador):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.es.png" width="100%" alt="El informe de validación de Pointblank para el inicio rápido, en español. Una fila para cada uno de los siete pasos muestra el método y la columna del paso, los valores con los que compara, sus 13 unidades de prueba y el número y la proporción de las que pasan y fallan, círculos rellenos para los umbrales warning, error y critical que superó, y un botón CSV para descargar sus filas que fallan. Una franja de color a la izquierda de cada fila indica su estado: verde para los tres que pasan, rojo para el paso crítico col_vals_le, amarillo para el error de col_vals_ge y gris para las dos advertencias.">
</p>

Cada resultado del informe también se puede obtener en código:

```python
validation.get_step_report(i=2)                  # las filas que fallan en el paso 2, en contexto
validation.get_data_extracts(i=2, frame=True)    # las mismas filas, como DataFrame
validation.get_sundered_data(type="pass")        # las filas que pasan todos los pasos
validation.all_passed()                          # False
```

[Primeros pasos con Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Un método para cada tipo de comprobación

Pointblank tiene 74 métodos de validación, desde comparaciones y patrones hasta agregados, actualidad de los datos, valores atípicos, geometrías y la calidad de los textos para entrenar un modelo. Cada uno puede comprobar muchas columnas a la vez, ejecutarse por separado para cada grupo de filas o comprobar una copia transformada de la tabla.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Los 74 métodos de validación en nueve grupos de colores: comparaciones (8, como col_vals_gt y col_vals_between), conjuntos y patrones (6, como col_vals_in_set y col_vals_regex), valores faltantes (9), tendencias y valores atípicos (4), filas y tablas (9, como rows_distinct, col_schema_match y tbl_match), personalizados e IA (5, como col_vals_expr, col_vals_sql y prompt), agregados (15, las familias col_sum, col_avg y col_sd), texto y ML (8, como col_vals_text_quality y col_vals_no_pii) y geoespaciales (10).">
  </picture>
</p>

Este es un plan para una tabla de compras dentro de un juego. Sus umbrales son proporciones de valores que fallan (1 %, 5 % y 10 %), y una acción informa de cualquier paso que active una advertencia:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # un paso por cada columna que coincide
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # un paso por cada tipo de artículo
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # cualquier expresión de Polars
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Una acción puede ser cualquier función, y `FinalActions` ejecuta una cuando termina toda la validación: `pb.send_slack_notification()` publica los resultados en Slack, y `pb.emit_otel()` los envía a Grafana, Datadog y otras herramientas de monitorización a través de OpenTelemetry.

[Métodos de validación →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Umbrales →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Acciones →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Cualquier tabla, y todo tipo de resultados

Un plan no depende de dónde estén los datos. Pase a `Validate()` un DataFrame, un archivo o un patrón de archivos, o una tabla de una base de datos, y las comprobaciones se ejecutan donde están los datos, a través de [Narwhals](https://github.com/narwhals-dev/narwhals) e [Ibis](https://github.com/ibis-project/ibis). Después, obtenga los resultados en la forma que necesite el siguiente paso.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Trece tipos de datos que fluyen hacia un único plan pb.Validate(data): DataFrames de Polars, Pandas y PySpark, archivos CSV y Parquet, y tablas de DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery y Databricks. De él salen nueve tipos de resultados: el informe de validación, un informe por paso, las filas que fallan, los datos divididos en filas que pasan y filas que fallan, puntuaciones por dimensión de calidad, resultados en JSON, una ficha de datos, alertas en Slack u OpenTelemetry, y un aprobado o suspenso para la CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # un archivo CSV o Parquet, o un patrón de archivos
pb.Validate("duckdb:///warehouse.ddb::orders")   # una tabla de una base de datos
pb.Validate(spark.table("orders"))               # un DataFrame de PySpark
```

Los informes están disponibles en 40 idiomas (`lang="es"`, `lang="ja"`, ...), y una validación puede puntuar la tabla según dimensiones de calidad como la completitud y la validez, comparar sus resultados con ejecuciones anteriores o describir el conjunto de datos en una ficha de datos.

[Informes de validación →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Informes de pasos →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Puntuaciones de calidad →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Encontrar qué cambió entre dos tablas

`pb.compare()` alinea las filas de dos tablas por una clave y encuentra las filas que faltan, sobran o han cambiado, hasta los valores que difieren. Es la comprobación que conviene hacer tras refactorizar un pipeline, migrar una tabla o recibir un nuevo extracto.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') sobre dos tablas de pedidos. Las filas se alinean por order_id: los pedidos 1001, 1004 y 1005 coinciden, el importe del pedido 1002 cambió de 40.50 a 45.50, el pedido 1003 falta en el destino y el pedido 1006 sobra. Una tarjeta con el veredicto indica DIFFERENT, 3 de 6 filas fallan, con 3 coincidentes, 1 cambiada, 1 faltante y 1 sobrante, y «1 of the 12 compared values differs».">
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

Las comparaciones admiten tolerancias, columnas renombradas y tablas demasiado grandes para la memoria. La misma comparación es un paso de validación (`tbl_match()`, y `tbl_reconcile()` para totales que deben coincidir), y `pb compare` la ejecuta en una terminal.

[Comparar tablas →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Archivos grandes →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML y la línea de comandos

Un plan puede vivir en un archivo YAML junto al código que protege. Este es de nuevo el inicio rápido:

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

`pb.yaml_interrogate("validation.yaml")` lo ejecuta desde Python, y el comando `pb` lo ejecuta desde una terminal o un trabajo de CI, donde el código de salida hace fallar la compilación:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Una sesión de terminal con el comando pb: vista previa de una tabla, su análisis, un informe de sus valores faltantes y la ejecución de validaciones.">
</div>

El comando `pb` también muestra vistas previas de tablas (`pb preview`), crea perfiles (`pb scan`), mapea sus valores faltantes (`pb missing`), ejecuta comprobaciones puntuales (`pb validate data.csv --check rows-distinct`), compara tablas (`pb compare`) e informa sobre muchas ejecuciones (`pb report`). Las comprobaciones compartidas se pueden componer a partir de piezas con [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>Más grabaciones de terminal</summary>

<br>

**Primeros pasos con la CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Primeros pasos con el comando pb.">

**Explorar datos**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Explorar datos con pb preview, pb scan y pb missing.">

**Validar datos**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Ejecutar validaciones con pb validate.">

**Usar Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Ejecutar expresiones de Polars con pb pl.">

**Flujos de trabajo CI/CD**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Usar los códigos de salida de pb en un trabajo de CI.">

</details>

[Flujos de trabajo YAML →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [La CLI `pb` →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validación con un LLM

¿No sabe por dónde empezar con una tabla? `DraftValidation` envía a un LLM un resumen de la tabla (no la tabla en sí) y recibe un plan que puede ejecutar tal cual, o ajustar:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (y `pb edit` en una terminal) revisa un plan existente a partir de una instrucción en lenguaje corriente, y el método de validación `prompt()` comprueba cada fila con una regla difícil de escribir como código: «la puntuación de la reseña coincide con su texto», por ejemplo. Con el [servidor MCP](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html), un asistente de IA en VS Code o Positron puede validar datos por usted.

[Redactar planes →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [El editor de validaciones →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Datos para entrenar modelos

Un modelo aprende de todo lo que hay en sus datos de entrenamiento: el texto repetitivo, los duplicados y cualquier fila del conjunto de prueba que se haya colado. Las comprobaciones de Pointblank para datos de entrenamiento son pasos de validación corrientes, con los mismos informes, umbrales y acciones que cualquier otro:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # un documento por fila

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # los filtros de calidad de los modelos Gopher
    .rows_near_distinct("text")      # documentos casi iguales
    .col_vals_no_pii("text")         # direcciones de correo, números de teléfono y de tarjeta
    .interrogate()
)

# Los documentos que pasan, con una copia de cada grupo de casi duplicados
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` busca filas de un conjunto de prueba que también están en el conjunto de entrenamiento, y etiquetas y distribuciones que difieren entre particiones. `Ablation` averigua si las filas que fallan en un paso perjudican realmente al modelo, entrenándolo sin ellas, y una ficha de datos (`to_data_card()`) describe el conjunto de datos con la validación como evidencia.

[Comprobaciones de texto →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [Comprobaciones RAG →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Comprobar particiones →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Ablación de datos →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Datos de prueba realistas

`generate_dataset()` crea datos sintéticos a partir de un esquema, para pipelines sin datos de producción y para pruebas que necesitan sus propios datos. Sus 54 preajustes producen nombres, direcciones, correos electrónicos, números de teléfono y más, coherentes dentro de cada fila, para cualquiera de 100 países o una mezcla de ellos:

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

Una fixture de pytest da a cada prueba sus propios datos reproducibles, y `check_synthetic()` mide hasta qué punto unos datos sintéticos pueden sustituir a una tabla real.

[Generar datos de prueba →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [La fixture de pytest →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contratos y pipelines

Un contrato de datos reúne el esquema y las reglas de una tabla en un objeto portable, que se puede escribir en YAML, guardar en el control de versiones y aplicar allí donde la tabla cruce una frontera:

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

Los contratos se pueden importar desde JSON Schema, Frictionless, dbt y ODCS. Un `Pipeline` aplica un contrato a la entrada de una transformación y otro a su salida, y un `Standard` aplica las mismas reglas a cada tabla de un directorio o de una base de datos.

[Contratos de datos →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Estándares de datos →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## Y mucho más

| | |
| --- | --- |
| **Inspección de datos** | `preview()`, `col_summary_tbl()` y `missing_vals_tbl()` muestran una tabla antes de validarla, y `DataScan` crea su perfil y detecta desviaciones entre versiones ([guía](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segmentos** | Ejecutar un paso por separado para cada región, mes u otro grupo de filas ([guía](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Valores faltantes codificados** | Tratar códigos como `-99` o `"refused"` como faltantes, por motivo, con `MissingSpec` ([guía](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Datos anidados** | Comprobar los campos de las columnas struct y las longitudes y los elementos de las listas ([guía](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Datos geoespaciales** | Comprobar que coordenadas y geometrías son válidas, están dentro de una región y en el CRS esperado ([guía](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Historial y tendencias** | Comparar cada ejecución con las anteriores y señalar las medidas que se desvían de sus valores habituales ([guía](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Muchas validaciones** | Informar sobre un conjunto de validaciones a la vez, o sobre los archivos de resultados de trabajos programados con `pb report` ([guía](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Planes reutilizables** | Compartir pasos entre planes y escribir un plan como Python o YAML ([guía](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Importación de metadatos** | Convertir metadatos de SPSS, Stata, SAS, Frictionless y Define-XML en validaciones ([guía](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Datos clínicos** | Comprobar conjuntos de datos SDTM y ADaM con los estándares CDISC y ejecutar las reglas de conformidad para presentaciones regulatorias ([guía](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitorización** | Enviar resultados a Grafana, Datadog y otras herramientas a través de OpenTelemetry ([guía](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Ejecutar una validación como modelo en un flujo de trabajo de [ccflow](https://github.com/Point72/ccflow) ([guía](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

La [guía del usuario](https://posit-dev.github.io/pointblank/user-guide/) cubre todo esto, las [demos](https://posit-dev.github.io/pointblank/examples/) lo muestran en acción y la [referencia de la API](https://posit-dev.github.io/pointblank/reference/) documenta cada función.

## Únase a la comunidad

Nos encantaría saber de usted:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) para informes de errores y solicitudes de funciones
- [Discord](https://discord.com/invite/YH7CybCNCQ) para debates y ayuda

Hay muchas formas de contribuir. Algunas llevan unos minutos (corregir una errata, mejorar la documentación, abrir un issue sobre una función o un problema) y otras más tiempo (responder preguntas o enviar un PR con cambios de código). ¡Cualquier ayuda se agradece mucho! Las [pautas de contribución](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) explican cómo empezar.

## Pointblank para R

También existe una versión de Pointblank para R, disponible desde 2017 y muy utilizada en la comunidad de R. Está en [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Código de conducta

Tenga en cuenta que el proyecto Pointblank se publica con un [código de conducta para colaboradores](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). Al participar en este proyecto, usted acepta cumplir sus términos.

## Licencia

Pointblank tiene licencia MIT.

© Posit Software, PBC.

## Gobernanza

Este proyecto lo mantiene principalmente [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). Otros autores pueden ayudar ocasionalmente con algunas de estas tareas.
