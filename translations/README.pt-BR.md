<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="O logotipo do Pointblank surge acima de uma grade de pontos, enquanto uma linha de varredura vermelha passa por ela, deixa verdes os pontos que passam e vermelhos os que falham. Abaixo: «Data validation for Python, with reports everyone can read», depois 76 métodos de validação, 11 backends de dados, 40 idiomas de relatório e 100 países de dados de teste, e depois pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Versões do Python"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Downloads"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="Licença MIT"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Cobertura"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentação</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">Guia do usuário</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">Referência da API</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demos</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">O livro</a>
</p>

<p align="center">
  <sub>
  <a href="../README.md">English</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.hi.md">हिन्दी</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** é uma biblioteca de validação de dados para Python. Você descreve como seus dados devem ser em um plano de etapas de validação, o Pointblank verifica cada valor em relação a esse plano, e os resultados chegam como **um relatório que todos conseguem ler**: quem escreveu as verificações, quem é responsável pelos dados e quem só precisa saber se eles podem ser usados.

O mesmo plano funciona com Polars e Pandas, com PySpark e com tabelas no DuckDB, PostgreSQL, Snowflake, BigQuery e outros bancos de dados, onde as verificações são executadas no próprio banco. E a partir daí ele vai até onde você precisar: limiares e alertas, YAML e uma linha de comando para pipelines, comparação de tabelas, contratos de dados, dados de teste para 100 países, verificações de dados de treinamento e planos redigidos por um LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="Uma validação de small_table em três painéis. À esquerda, o plano: pb.Validate(small_table, thresholds=(1, 3, 5)) com sete etapas e .interrogate(). No centro, as 13 linhas da tabela, onde cada etapa destaca sua coluna e marca em vermelho os valores que falham, e um contorno tracejado indica as duas linhas que não são distintas. À direita, o relatório se preenche com uma linha por etapa: col_vals_le em c falha em 8 de 13 e é crítica, col_vals_ge em a falha em 4 e é um erro, col_vals_not_null e rows_distinct falham em 2 cada e são avisos, e as outras três passam.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** é um livro gratuito (em inglês) sobre validação de dados com o Pointblank, que está sendo escrito agora. Ele cobre tudo, dos primeiros passos a padrões de validação avançados e fluxos de trabalho assistidos por IA.

## Instalação

```bash
pip install pointblank
```

ou, pelo conda-forge:

```bash
conda install conda-forge::pointblank
```

O Pointblank precisa do Python 3.10 ou posterior e de uma biblioteca de DataFrames com a qual trabalhar. Os extras adicionam uma, ou o backend de um banco de dados:

```bash
pip install "pointblank[pl]"         # com Polars
pip install "pointblank[pd]"         # com Pandas
pip install "pointblank[duckdb]"     # DuckDB (e da mesma forma postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks e pyspark)
```

Outros extras ativam recursos: `generate` (planos redigidos por um LLM), `mcp` (o servidor MCP), `otel` (OpenTelemetry), `geo` (verificações geoespaciais), `cdisc` (padrões de dados clínicos) e `hydra` (configurações YAML compostas). O [guia de instalação](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) tem a lista completa.

## Início rápido

Esta é a validação da figura acima. Cada etapa verifica um aspecto da tabela, e os limiares definem quantos valores com falha produzem um 'warning', um 'error' e um 'critical'. Com `lang="pt"`, o relatório fica em português:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="pt")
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

Em um notebook, `validation` mostra o relatório (em outros lugares, `validation.get_tabular_report().show("browser")` o abre em um navegador):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.pt-BR.png" width="100%" alt="O relatório de validação do Pointblank para o início rápido, em português. Uma linha para cada uma das sete etapas mostra o método e a coluna da etapa, os valores com que ela compara, suas 13 unidades de teste e o número e a fração das que passam e falham, círculos preenchidos para os limiares warning, error e critical ultrapassados, e um botão CSV para baixar as linhas com falha. Uma faixa colorida à esquerda de cada linha indica seu estado: verde para as três que passam, vermelho para a etapa crítica col_vals_le, amarelo para o erro de col_vals_ge e cinza para os dois avisos.">
</p>

Todos os resultados do relatório também estão disponíveis no código:

```python
validation.get_step_report(i=2)                  # as linhas que falham na etapa 2, em contexto
validation.get_data_extracts(i=2, frame=True)    # as mesmas linhas, como DataFrame
validation.get_sundered_data(type="pass")        # as linhas que passam em todas as etapas
validation.all_passed()                          # False
```

[Começando com o Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## Um método para cada tipo de verificação

O Pointblank tem 76 métodos de validação, de comparações e padrões a agregados, atualidade dos dados, valores atípicos, geometrias e a qualidade de textos para treinar um modelo. Cada um pode verificar muitas colunas de uma vez, ser executado separadamente para cada grupo de linhas ou verificar uma cópia transformada da tabela.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="Todos os 76 métodos de validação em nove grupos coloridos: comparações (8, como col_vals_gt e col_vals_between), conjuntos e padrões (6, como col_vals_in_set e col_vals_regex), valores ausentes (9), tendências e valores atípicos (4), linhas e tabelas (9, como rows_distinct, col_schema_match e tbl_match), personalizados e IA (5, como col_vals_expr, col_vals_sql e prompt), agregados (15, as famílias col_sum, col_avg e col_sd), texto e ML (8, como col_vals_text_quality e col_vals_no_pii) e geoespaciais (12).">
  </picture>
</p>

Aqui está um plano para uma tabela de compras dentro de um jogo. Seus limiares são frações de valores com falha (1%, 5% e 10%), e uma ação informa qualquer etapa que dispare um aviso:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # uma etapa para cada coluna correspondente
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # uma etapa para cada tipo de item
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # qualquer expressão do Polars
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

Uma ação pode ser qualquer função, e `FinalActions` executa uma quando a validação inteira termina: `pb.send_slack_notification()` publica os resultados no Slack, e `pb.emit_otel()` os envia para Grafana, Datadog e outras ferramentas de monitoramento via OpenTelemetry.

[Métodos de validação →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Limiares →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Ações →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Qualquer tabela, e todo tipo de resultado

Um plano não depende de onde os dados estão. Passe para `Validate()` um DataFrame, um arquivo ou um padrão de arquivos, ou uma tabela em um banco de dados, e as verificações são executadas onde os dados estão, por meio do [Narwhals](https://github.com/narwhals-dev/narwhals) e do [Ibis](https://github.com/ibis-project/ibis). Depois, obtenha os resultados na forma de que a próxima etapa precisa.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Treze tipos de dados fluindo para um único plano pb.Validate(data): DataFrames do Polars, Pandas e PySpark, arquivos CSV e Parquet, e tabelas no DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery e Databricks. Dele saem nove tipos de resultado: o relatório de validação, um relatório por etapa, as linhas com falha, os dados divididos em linhas que passam e que falham, pontuações por dimensão de qualidade, resultados em JSON, um cartão de dados, alertas no Slack ou OpenTelemetry, e uma aprovação ou reprovação para a CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # um arquivo CSV ou Parquet, ou um padrão de arquivos
pb.Validate("duckdb:///warehouse.ddb::orders")   # uma tabela em um banco de dados
pb.Validate(spark.table("orders"))               # um DataFrame do PySpark
```

Os relatórios estão disponíveis em 40 idiomas (`lang="pt"`, `lang="ja"`, ...), e uma validação pode pontuar a tabela em dimensões de qualidade como completude e validade, comparar seus resultados com execuções anteriores ou descrever o conjunto de dados em um cartão de dados.

[Relatórios de validação →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Relatórios de etapas →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Pontuações de qualidade →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Descobrir o que mudou entre duas tabelas

`pb.compare()` alinha as linhas de duas tabelas por uma chave e encontra as linhas ausentes, extras ou alteradas, até os valores que diferem. É a verificação a fazer depois de refatorar um pipeline, migrar uma tabela ou receber uma nova extração.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') em duas tabelas de pedidos. As linhas são alinhadas por order_id: os pedidos 1001, 1004 e 1005 coincidem, o valor do pedido 1002 mudou de 40.50 para 45.50, o pedido 1003 está ausente no destino e o pedido 1006 é extra. Um cartão com o veredito indica DIFFERENT, 3 de 6 linhas falham, com 3 correspondentes, 1 alterada, 1 ausente e 1 extra, e «1 of the 12 compared values differs».">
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

As comparações lidam com tolerâncias, colunas renomeadas e tabelas grandes demais para a memória. A mesma comparação é uma etapa de validação (`tbl_match()`, e `tbl_reconcile()` para totais que devem bater), e `pb compare` a executa em um terminal.

[Comparar tabelas →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Arquivos grandes →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML e a linha de comando

Um plano pode ficar em um arquivo YAML ao lado do código que ele protege. Aqui está novamente o início rápido:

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

`pb.yaml_interrogate("validation.yaml")` o executa a partir do Python, e o comando `pb` o executa a partir de um terminal ou de um job de CI, onde o código de saída faz o build falhar:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="Uma sessão de terminal com o comando pb: pré-visualização de uma tabela, sua varredura, um relatório dos seus valores ausentes e a execução de validações.">
</div>

O comando `pb` também pré-visualiza tabelas (`pb preview`), cria perfis (`pb scan`), mapeia seus valores ausentes (`pb missing`), executa verificações avulsas (`pb validate data.csv --check rows-distinct`), compara tabelas (`pb compare`) e gera relatórios sobre muitas execuções (`pb report`). Verificações compartilhadas podem ser compostas a partir de partes com o [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>Mais gravações de terminal</summary>

<br>

**Primeiros passos com a CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Primeiros passos com o comando pb.">

**Explorar dados**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Explorar dados com pb preview, pb scan e pb missing.">

**Validar dados**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Executar validações com pb validate.">

**Usar o Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Executar expressões do Polars com pb pl.">

**Fluxos de trabalho de CI/CD**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Usar os códigos de saída do pb em um job de CI.">

</details>

[Fluxos de trabalho com YAML →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [A CLI `pb` →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validação com um LLM

Não sabe por onde começar com uma tabela? `DraftValidation` envia a um LLM um resumo da tabela (não a tabela em si) e recebe de volta um plano que você pode executar como está, ou ajustar:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (e `pb edit` em um terminal) revisa um plano existente a partir de uma instrução em linguagem comum, e o método de validação `prompt()` verifica cada linha em relação a uma regra difícil de escrever como código: «a nota da avaliação corresponde ao seu texto», por exemplo. Com o [servidor MCP](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html), um assistente de IA no VS Code ou no Positron pode validar dados por você.

[Redigir planos →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [O editor de validações →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Dados para treinar modelos

Um modelo aprende com tudo o que está em seus dados de treinamento: o texto padronizado, as duplicatas e qualquer linha do conjunto de teste que tenha escapado para dentro dele. As verificações de dados de treinamento do Pointblank são etapas de validação comuns, com os mesmos relatórios, limiares e ações de qualquer outra:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # um documento por linha

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # os filtros de qualidade dos modelos Gopher
    .rows_near_distinct("text")      # documentos quase iguais
    .col_vals_no_pii("text")         # endereços de e-mail, números de telefone e de cartão
    .interrogate()
)

# Os documentos que passam, com uma cópia de cada grupo de quase duplicatas
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` procura linhas de um conjunto de teste que também estão no conjunto de treinamento, e rótulos e distribuições que diferem entre as divisões. `Ablation` descobre se as linhas que falham em uma etapa realmente prejudicam o modelo, treinando-o sem elas, e um cartão de dados (`to_data_card()`) descreve o conjunto de dados com a validação como evidência.

[Verificações de texto →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [Verificações de RAG →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Verificar divisões →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Ablação de dados →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Dados de teste realistas

`generate_dataset()` cria dados sintéticos a partir de um esquema, para pipelines sem dados de produção e para testes que precisam de dados próprios. Seus 54 presets geram nomes, endereços, e-mails, números de telefone e mais, coerentes dentro de cada linha, para qualquer um de 100 países ou uma mistura deles:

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

Uma fixture do pytest dá a cada teste seus próprios dados reproduzíveis, e `check_synthetic()` mede o quanto dados sintéticos conseguem substituir uma tabela real.

[Gerar dados de teste →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [A fixture do pytest →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contratos e pipelines

Um contrato de dados reúne o esquema e as regras de uma tabela em um objeto portátil, que pode ser escrito em YAML, mantido no controle de versão e aplicado sempre que a tabela cruzar uma fronteira:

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

Os contratos podem ser importados de JSON Schema, Frictionless, dbt e ODCS. Um `Pipeline` aplica um contrato à entrada de uma transformação e outro à sua saída, e um `Standard` aplica as mesmas regras a todas as tabelas de um diretório ou banco de dados.

[Contratos de dados →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Padrões de dados →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## E muito mais

| | |
| --- | --- |
| **Inspeção de dados** | `preview()`, `col_summary_tbl()` e `missing_vals_tbl()` mostram uma tabela antes de validá-la, e `DataScan` cria seu perfil e detecta desvios entre versões ([guia](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segmentos** | Executar uma etapa separadamente para cada região, mês ou outro grupo de linhas ([guia](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Valores ausentes codificados** | Tratar códigos como `-99` ou `"refused"` como ausentes, por motivo, com `MissingSpec` ([guia](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Dados aninhados** | Verificar os campos de colunas struct e os comprimentos e elementos de listas ([guia](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Dados geoespaciais** | Verificar se coordenadas e geometrias são válidas, estão dentro de uma região e no CRS esperado ([guia](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **Histórico e tendências** | Comparar cada execução com as anteriores e sinalizar medidas que se afastam de seus valores habituais ([guia](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Muitas validações** | Gerar um relatório sobre um conjunto de validações, ou sobre os arquivos de resultados de jobs agendados com `pb report` ([guia](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Planos reutilizáveis** | Compartilhar etapas entre planos e escrever um plano como Python ou YAML ([guia](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Importação de metadados** | Transformar metadados do SPSS, Stata, SAS, Frictionless e Define-XML em validações ([guia](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Dados clínicos** | Verificar conjuntos de dados SDTM e ADaM em relação aos padrões CDISC e executar as regras de conformidade para submissões regulatórias ([guia](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitoramento** | Enviar resultados para Grafana, Datadog e outras ferramentas via OpenTelemetry ([guia](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Executar uma validação como modelo em um fluxo de trabalho do [ccflow](https://github.com/Point72/ccflow) ([guia](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

O [guia do usuário](https://posit-dev.github.io/pointblank/user-guide/) cobre tudo isso, as [demos](https://posit-dev.github.io/pointblank/examples/) mostram tudo em ação e a [referência da API](https://posit-dev.github.io/pointblank/reference/) documenta cada função.

## Participe da comunidade

Adoraríamos ouvir você:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) para relatos de bugs e pedidos de recursos
- [Discord](https://discord.com/invite/YH7CybCNCQ) para discussões e ajuda

Há muitas formas de contribuir. Algumas levam alguns minutos (corrigir um erro de digitação, melhorar a documentação, abrir uma issue sobre um recurso ou problema) e outras levam mais tempo (responder perguntas ou enviar um PR com mudanças no código). Qualquer ajuda é muito bem-vinda! As [diretrizes de contribuição](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) explicam como começar.

## Pointblank para R

Também existe uma versão do Pointblank para R, disponível desde 2017 e muito usada na comunidade R. Ela está em [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Código de conduta

Observe que o projeto Pointblank é publicado com um [código de conduta para colaboradores](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). Ao participar deste projeto, você concorda em cumprir seus termos.

## Licença

O Pointblank é licenciado sob a licença MIT.

© Posit Software, PBC.

## Governança

Este projeto é mantido principalmente por [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). Outros autores podem ocasionalmente ajudar com algumas dessas tarefas.
