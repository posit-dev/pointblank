# Glossary

This page explains the terms used throughout the Pointblank documentation, in alphabetical order.
Where a term matches something in Pointblank's API, the name of the class, function, or method is
shown in `code`. Terms in **bold** have their own entry on this page.

::: {.definition-list}

* Ablation
  - An experiment that measures whether the rows failing a **validation step** actually matter to a
    model trained on the data. The [Ablation](../../reference/Ablation.md#pointblank.Ablation) class takes an interrogated validation and an
     `evaluate=` function that you write, which trains and scores your model on a version of the
    table. Methods such as [Ablation.drop\_each()](../../reference/Ablation.drop_each.md#pointblank.Ablation.drop_each) add *variants* (versions of the table with some
    failing rows removed), and [Ablation.run()](../../reference/Ablation.run.md#pointblank.Ablation.run) evaluates them. Each variant is compared with a
     *control* that removes the same number of rows at random, and gets a verdict: it *helps*, *hurts*,
    or is *inconclusive*. A step whose rows help on their own but add nothing once the other steps\'
    rows are removed is *redundant*. An ablation can also be written in a **YAML workflow** and
    loaded with [yaml\_ablation()](../../reference/yaml_ablation.md#pointblank.yaml_ablation). See also **sweep**, **defect injection**, **Shapley value**, and
     **holdout data**. [Learn more](../post-interrogation/data-ablation.md).
* Action
  - Something Pointblank does when a step's failures reach a **threshold** level, such as printing a
    message or running a function you supply. You set actions with the [Actions](../../reference/Actions.md#pointblank.Actions) class, either for
    the whole validation (`Validate(actions=...)`) or for a single step. Messages can include
    placeholders like `{step}`, `{col}`, and `{level}`, which are filled in when the action runs. By
    default, only the action for the most serious level reached is run. Inside a function used as an
    action, [get\_action\_metadata()](../../reference/get_action_metadata.md#pointblank.get_action_metadata) gives details such as the step number, the column, and the level
    reached. See also **final action**. [Learn more](../validation-plan/actions.md).
* Active / inactive step
  - Whether a **validation step** runs. A step with `active=False` is skipped, but it still appears in
    the **validation report** so that step numbers don't shift. You can also give `active=` a
    function that decides at run time. The helpers [has\_columns()](../../reference/has_columns.md#pointblank.has_columns) and [has\_rows()](../../reference/has_rows.md#pointblank.has_rows) make this easy:
    for example, `active=pb.has_columns("email")` runs the step only if the table has an `email`
    column.
* ADaM (Analysis Data Model)
  - A **CDISC** standard for the analysis-ready datasets used in clinical trials, which are built from
     **SDTM** data. Common examples are ADSL (one row per trial subject) and ADAE (adverse events).
    Pointblank can check that an ADaM dataset has the columns the standard requires, using
     [validate\_adam\_structure()](../../reference/validate_adam_structure.md#pointblank.validate_adam_structure) or [validate\_adam()](../../reference/validate_adam.md#pointblank.validate_adam). [Learn
    more](../metadata-import/cdisc-validation.md).
* Aggregate check
  - A check on a summary of a whole column, such as its sum, average, or standard deviation, instead
    of on each value. Examples include [col\_sum\_gt()](../../reference/Validate.col_sum_gt.md#pointblank.Validate.col_sum_gt), [col\_avg\_eq()](../../reference/Validate.col_avg_eq.md#pointblank.Validate.col_avg_eq), and [col\_sd\_lt()](../../reference/Validate.col_sd_lt.md#pointblank.Validate.col_sd_lt). Because
    the whole column is summarized into one number, an aggregate check has a single **test unit**.
    Use `tol=` to allow some leeway (see **tolerance**), and set **reference data** to compare with
    the same summary of another table. [Learn more](../validation-plan/validation-methods.md).
* AI check
  - A **validation step** where a large language model (LLM) reads each row and judges whether it
    follows a rule you describe in plain words. This helps with rules that are hard to write as code,
    like "the description should mention the product's color". Added with [prompt()](../../reference/Validate.prompt.md#pointblank.Validate.prompt). With a list
    of models in `model=`, each model judges every row and their verdicts are combined by a vote
    (`aggregate=`). To see how far to trust the step, label some rows yourself and compare them with
    its results using [calibrate\_prompt()](../../reference/Validate.calibrate_prompt.md#pointblank.Validate.calibrate_prompt). [Learn more](../validation-plan/validation-methods.md).
* AI Validation Editor
  - A tool that changes an existing **validation plan** based on a plain-English instruction, such as
    "also check that the email column has no missing values". It uses an LLM to write the revised
    plan. With the [EditValidation](../../reference/EditValidation.md#pointblank.EditValidation) class you can see what changed ([diff()](../../reference/pointblank.EditValidation.diff.md) or [review()](../../reference/pointblank.EditValidation.review.md)) and then
    get the new plan with [accept()](../../reference/pointblank.EditValidation.accept.md). It's also available from the **CLI** as `pb edit`. See also
     **DraftValidation**. [Learn more](../advanced-validation/ai-validation-editor.md).
* Antimeridian
  - The meridian at 180° of longitude, opposite the prime meridian, where -180 and 180 meet. A line
    between two points is drawn straight in longitude and latitude, so a line or a polygon that's
    meant to cross the antimeridian (e.g., a flight from Vancouver to Tokyo) must be split there, or
    it goes the long way around the world. [col\_vals\_geo\_valid()](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) fails a jump
    of more than 180° from one point to the next unless `allow_antimeridian_jump=True`. See also
     **geospatial check**. [Learn
    more](../advanced-validation/geospatial-data.md#the-antimeridian-winding-and-areas-of-use).
* Area of use
  - The part of the world that a projected **CRS** is made for, such as California's third zone for
     `EPSG:2227`. Outside it, the projection distorts distances and shapes more than it should. A
    layer labelled with the wrong CRS (e.g., metres labelled as US feet, or degrees labelled as a
    projected CRS) keeps valid geometries, but their coordinates fall outside the area of use of the
    label. With `crs_area=True`, [col\_vals\_geo\_valid()](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) fails them (this needs
    pyproj). It can't catch a label of the wrong UTM zone, since neighbouring zones have the same
    range of values. See also **geospatial check**. [Learn
    more](../advanced-validation/geospatial-data.md#the-antimeridian-winding-and-areas-of-use).
* Assertion
  - A way to stop your code when data doesn't pass validation. After building a plan, call
     `assert_passing()` to raise an error if any **test unit** failed, or `assert_below_threshold()`
    to raise an error if a **threshold** level was reached. Both run **interrogation** first if it
    hasn't happened yet. This is handy in data pipelines and tests. There's also
     [assert\_dimension\_scores()](../../reference/Validate.assert_dimension_scores.md#pointblank.Validate.assert_dimension_scores), which raises an error if the score for any **quality dimension** is
    below a minimum you set (in every **segment**, with `by=`). If you'd rather get `True` or
     `False` than an error, use a **status check**. [Learn
    more](../advanced-validation/assertions.md).
* Assistant
  - A chat window where you can ask an LLM questions about your data and about Pointblank. You start
    it with `assistant()`, and it opens in your web browser or in the terminal. If you give it a
    table, a summary of that table is shared with the model so its answers fit your data.
* Backend
  - The library or database that holds your table. Pointblank works with Polars, Pandas, and PySpark
    tables, and (through the Ibis library) with databases such as DuckDB, PostgreSQL, MySQL, SQLite,
    SQL Server, Snowflake, Databricks, and BigQuery. It can also read CSV and Parquet files directly,
    and database tables given as a **connection string**. You don't need to tell Pointblank which
    backend you're using, since it works this out from the data you pass in. See also **Narwhals**.
    [Learn more](../getting-started/installation.md).
* Bad fix
  - A point of a GPS track that's far from where the device was, from a reflection off a building or
    a receiver that's lost its satellites. It's valid, in range, and often in the right region, so
    only the speed it implies gives it away. [col\_vals\_geo\_speed()](../../reference/Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed) fails the
    rows of a track (the rows with the same `by=` values, in the order of `order_by=`) that are
    faster than `max_speed=` from the row before them. A single bad fix makes a *spike*: it fails,
    and so does the row after it, which jumps back. See also **geospatial check**. [Learn
    more](../advanced-validation/geospatial-data.md#speeds-along-a-track).
* Blank value
  - A string that's empty (`""`) or holds only whitespace (spaces, tabs, line breaks, and the other
    Unicode whitespace characters), such as a form field left empty. It isn't a null, so
     [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) lets it through. [col\_vals\_not\_blank()](../../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)
    and [col\_vals\_blank()](../../reference/Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank) check for blank values, with the same answer on
    every **backend**. A [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) with `blank_is_missing=True` counts them as missing (see
     **coded missing value**), and `rows_complete(blank_is_null=True)` counts them as nulls. [Learn
    more](../validation-plan/validation-methods.md#checking-for-blank-strings).
* Boundary enforcement
  - See **pipeline**.
* Brief
  - A short description of what a **validation step** checks, shown in the STEP column of the
     **validation report**. You can write your own (`brief="..."`) or let Pointblank write one for you
    (`brief=True`). Briefs can include placeholders such as `{col}` (the column name), `{step}` (the
    step number), and `{auto}` (Pointblank's generated description). Generated briefs use the
     **report language**. [Learn more](../validation-plan/briefs.md).
* ccflow integration
  - ccflow is a framework for configuring and running workflows, made up of models that are called
    and return results. The [ValidationModel](../../reference/integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel) of `pointblank.integrations.ccflow` is such a model: it
    runs a **composed configuration** and returns the interrogated validation, so a validation can be
    one step of a ccflow workflow. [Learn more](../integrations/ccflow-integration.md).
* CDISC (Clinical Data Interchange Standards Consortium)
  - The organization that sets data standards for clinical trials, including **SDTM**, **ADaM**, and
     **Define-XML**. Pointblank can read CDISC metadata, check that datasets have the expected
    structure, and check a set of trial datasets against CDISC's rules. It can do that last part with
    its own built-in rules ([validate\_sdtmig()](../../reference/validate_sdtmig.md#pointblank.validate_sdtmig)) or by running the **CORE** engine. [Learn
    more](../metadata-import/cdisc-validation.md).
* Chat format check
  - A check that each row holds a well-formed conversation for training a chat model: a list of
    messages (or JSON text), each with a known role and some content, with the roles in a sensible
    order. Added with [col\_vals\_chat\_format()](../../reference/Validate.col_vals_chat_format.md#pointblank.Validate.col_vals_chat_format). The **step report** gives the
    problem with each failing row. [Learn
    more](../advanced-validation/text-checks.md#chat-conversations).
* Check collection
  - A named set of **validation steps** in a YAML file, kept in a `pointblank/checks/` directory so
    that any **composed configuration** can select it by name. The steps can have placeholders that
    each config fills in with its own column names or values. Collections can also be shared in a
    Python package, and used in a **contract** or with [hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps). [Learn
    more](../yaml/hydra-composition.md).
* CLI (command-line interface)
  - The `pb` command, which you run in a terminal to use Pointblank without writing Python. `pb   preview`, `pb scan`, `pb missing`, and `pb info` let you look at a table. `pb validate` runs quick
    one-off checks, and `pb run` runs a full validation written in Python or YAML. `pb compare` runs
    a **table comparison**, `pb make-template` creates a starter file, and `pb edit` opens the **AI
    Validation Editor**. See also **exit code**. [Learn
    more](../../reference/cli/index.md).
* Closing
  - Growing a shape by a distance and shrinking it back by the same distance, which fills the gaps
    and notches narrower than twice that distance while leaving the rest of the shape as it was.
     [col\_vals\_geo\_coverage()](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage) with `match_vertices=False` closes the union of
    the column's polygons by half of `gap_width=`, and what the closing fills is a gap between them,
    so a gap is found whether or not polygons enclose it, and a larger `gap_width=` never finds fewer
    gaps. See also **coverage**. [Learn
    more](../advanced-validation/geospatial-data.md#gaps-between-parcels).
* Coded missing value
  - A stand-in value, such as `-99` or `"UNK"`, that means a value is missing for a known reason (for
    example, the person refused to answer or wasn't asked). The [MissingSpec](../../reference/MissingSpec.md#pointblank.MissingSpec) class lists which codes
    a column uses and what each one means. Validation methods like
     [col\_missing\_coded()](../../reference/Validate.col_missing_coded.md#pointblank.Validate.col_missing_coded) and the **missing values table** can then treat these
    codes as missing data. See also **null flavor**. [Learn
    more](../data-inspection/missing-vals-tbl.md).
* Codelist
  - A named list of allowed values, often with a label for each (for example, `"M"` means Male and
     `"F"` means Female). Codelists usually come from a **metadata import**, such as CDISC **controlled
    terminology** or SPSS value labels. Pointblank represents them with the [Codelist](../../reference/Codelist.md#pointblank.Codelist) class. [Learn
    more](../metadata-import/metadata-import.md).
* Column comparison
  - Checking each value in a column against the value of another column in the same row, rather than
    against a fixed value. Wrap the other column's name in [col()](../../reference/col.md#pointblank.col): for example,
     `col_vals_lt(columns="a", value=pb.col("c"))` checks that each value of `a` is less than the value
    of `c` in the same row. [Learn more](../validation-plan/validation-methods.md).
* Column selection
  - How you tell a **validation step** which columns to check. You can give a single column name, a
    list of names, or a helper that picks columns for you: [starts\_with()](../../reference/starts_with.md#pointblank.starts_with), [ends\_with()](../../reference/ends_with.md#pointblank.ends_with),
     [contains()](../../reference/contains.md#pointblank.contains), [`matches()`](../../reference/matches.md#pointblank.matches), [everything()](../../reference/everything.md#pointblank.everything), [first\_n()](../../reference/first_n.md#pointblank.first_n), or [last\_n()](../../reference/last_n.md#pointblank.last_n).
    Helpers can be combined inside [col()](../../reference/col.md#pointblank.col) using `&` (and), `|` (or), and `-` (but not). Each column
    that's picked gets its own step. [Learn more](../validation-plan/column-selection-patterns.md).
* Column summary table
  - A table that describes each column of your data: its type, how many values are missing, how many
    are distinct, and statistics like the mean and quartiles. You make one with [col\_summary\_tbl()](../../reference/col_summary_tbl.md#pointblank.col_summary_tbl).
    See also **DataScan**, **preview**, and **missing values table**. [Learn
    more](../data-inspection/col-summary-tbl.md).
* Comparison
  - See **table comparison**.
* Composable steps
  - A reusable set of **validation steps** that isn't tied to any particular table. You build the set
    with the [Steps](../../reference/Steps.md#pointblank.Steps) class, using the same method names as [Validate](../../reference/Validate.md#pointblank.Validate), and add it to any validation
    with [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps). This lets you write common checks once and reuse them for many
    tables. Some Pointblank functions make a set of steps for you (see **step bundle**). [Learn
    more](../advanced-validation/composable-steps.md).
* Composed configuration
  - A **YAML workflow** built from parts with Hydra. Its `defaults:` list selects options, such as a
    table, a set of **thresholds**, or **check collections**, from directories of YAML files, and
    any of these can be changed for one run with an override (for example,
     `pointblank/thresholds=strict`). You run one with [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate) or `pb run`, and see
    the full configuration it makes with [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) or `pb compose`. [Learn
    more](../yaml/hydra-composition.md).
* Conformance report
  - The results of checking a set of clinical trial datasets against **CDISC** rules, given by
     [validate\_sdtmig()](../../reference/validate_sdtmig.md#pointblank.validate_sdtmig) and [validate\_cdisc\_submission()](../../reference/validate_cdisc_submission.md#pointblank.validate_cdisc_submission) as a [ConformanceReport](../../reference/ConformanceReport.md#pointblank.ConformanceReport). Its table shows
    one row per rule, with a status of pass, fail, error, not applicable, or not supported. The
     *findings* (one for each record that broke a rule, with the column and value at fault) are
    available as a table with [get\_findings\_table()](../../reference/pointblank.ConformanceReport.get_findings_table.md) or as a DataFrame with [findings\_df()](../../reference/pointblank.ConformanceReport.findings_df.md). [Learn
    more](../metadata-import/cdisc-submission-conformance.md).
* Conjointly
  - A single **validation step** that checks several conditions on each row at once. A row passes
    only if every condition is true for that row. This is different from adding one step per
    condition, where each condition is judged on its own. Added with
     [conjointly()](../../reference/Validate.conjointly.md#pointblank.Validate.conjointly). [Learn more](../validation-plan/validation-methods.md).
* Connection string
  - A piece of text that points to a database table, such as
     `"duckdb:///path/to/db.ddb::table_name"`. The part before `::` says how to reach the database, and
    the part after it names the table. You can pass a connection string as the data for [Validate](../../reference/Validate.md#pointblank.Validate)
    or for **CLI** commands, instead of a table you've already loaded. [Learn
    more](../the-pointblank-cli/cli-data-inspection.md).
* Contamination check
  - A check that the text of each row doesn't overlap with a reference, such as the questions of a
    benchmark that a model will be scored on. If the training data contains those questions, the
    model's score on the benchmark looks better than it should. Added with
     [rows\_not\_contaminated()](../../reference/Validate.rows_not_contaminated.md#pointblank.Validate.rows_not_contaminated). By default, a row overlaps with a reference text
    if they share a run of 13 words (set with `ngram=`), and `method=` can look for texts that are
    the same or nearly the same instead. To check a dataset's own splits against each other, see
     **split check**. [Learn more](../advanced-validation/text-checks.md#benchmark-contamination).
* Contract
  - A written-down agreement about what a table should look like. It combines a **schema** (the
    expected columns and their types), a list of rules, and details like the owner and version. You
    create one with the [Contract](../../reference/Contract.md#pointblank.Contract) class and check a table against it with `.validate(data)`.
    Contracts can be saved as YAML, imported from other formats (such as JSON Schema, Frictionless,
    dbt, and ODCS) with [`import_contract()`](../../reference/import_contract.md#pointblank.import_contract), and exported with
    [`export_contract()`](../../reference/export_contract.md#pointblank.export_contract). See also **pipeline**, **contract import**,
    and **violation handling**. [Learn more](../contracts-and-pipelines/contracts.md).
* Contract adapter
  - The part of Pointblank that translates between a **contract** and one outside format. There are
    built-in adapters for JSON Schema, Frictionless, dbt, and ODCS, and [list\_adapters()](../../reference/list_adapters.md#pointblank.list_adapters) shows which
    ones are available. For another format, you can write your own adapter by making a subclass of
     [ContractAdapter](../../reference/ContractAdapter.md#pointblank.ContractAdapter) and registering it with `@register_adapter`.
    [`import_contract()`](../../reference/import_contract.md#pointblank.import_contract) and
    [`export_contract()`](../../reference/export_contract.md#pointblank.export_contract) can then use it like any other. [Learn
    more](../contracts-and-pipelines/custom-adapters.md).
* Contract import
  - What you get back from [`import_contract()`](../../reference/import_contract.md#pointblank.import_contract): a [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport)
    object holding the checks that were translated from an outside format. Nothing is checked yet. Its
     `coverage` is the share of the outside rules that could be translated, and `warnings` lists any
    that couldn't. From there, `to_validate(data)` gives a **validation plan**, [to\_contract()](../../reference/ContractImport.md#pointblank.ContractImport.to_contract) gives
    a **contract**, and [to\_python()](../../reference/ContractImport.md#pointblank.ContractImport.to_python) or [`to_yaml()`](../../reference/ContractImport.md#pointblank.ContractImport.to_yaml) give code. [Learn
    more](../contracts-and-pipelines/importing-contracts.md).
* Control
  - See **ablation**.
* Controlled terminology (CT)
  - CDISC's published lists of the allowed values for clinical trial data, such as the codes for sex,
    race, or units of measure. They're released as dated packages a few times a year, so it's good
    practice to use the same version your study was set up with. `import_metadata(...,   format="cdisc_ct")` reads a package as a set of **codelists**, and [validate\_sdtmig()](../../reference/validate_sdtmig.md#pointblank.validate_sdtmig) checks
    values against a package that comes with Pointblank (or one you pick with `ct_packages=`). Some
    codelists are *extensible*, meaning a study may add its own values. [Learn
    more](../metadata-import/cdisc-validation.md).
* Coordinate reference system (CRS)
  - What the coordinates of a geometry mean: for example, longitude and latitude in degrees in WGS 84
    (`EPSG:4326`), or metres in Web Mercator (`EPSG:3857`). A geometry in another CRS than expected
    still has valid numbers, so it's in the wrong place without anything looking wrong.
     [col\_geo\_crs\_match()](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) checks the CRS of a geometry column, and a
     **schema** can give it in a type such as `"geometry[EPSG:4326]"`. See also **geospatial check**.
    [Learn more](../advanced-validation/geospatial-data.md#checking-the-crs).
* CORE (CDISC Conformance Rules Engine)
  - CDISC's official, open-source program for checking clinical trial data against CDISC's rules.
    You install it separately, and [validate\_cdisc\_submission()](../../reference/validate_cdisc_submission.md#pointblank.validate_cdisc_submission) runs it for you and turns its output
    into a [ConformanceReport](../../reference/ConformanceReport.md#pointblank.ConformanceReport). Pointblank also has built-in rules that don't need CORE (see
     **CDISC**). [Learn more](../metadata-import/cdisc-submission-conformance.md).
* Coverage
  - A set of polygons that meet only along shared edges, with the same vertices on both sides of each
    edge, and that don't overlap, such as parcels or districts that tile an area. GEOS's coverage
    operations (simplifying the polygons together, or merging them) need a valid coverage.
     [col\_vals\_geo\_coverage()](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage) fails the rows whose polygon has invalid edges
    in the coverage of the column's polygons, and, with `gap_width=`, those that border a gap
    narrower than it. With `match_vertices=False`, the vertices don't have to match: a row fails
    only when its polygon overlaps another or runs along a gap narrower than `gap_width=`. Use the
    default for polygons that GEOS's coverage operations will use, and `match_vertices=False` for
    polygons digitized apart (such as parcels from different surveys), whose vertices rarely
    match (see [Gaps Between
    Parcels](../advanced-validation/geospatial-data.md#gaps-between-parcels)). See also **closing**,
     **geospatial check**, **overlap**, and **sliver**. [Learn
    more](../advanced-validation/geospatial-data.md#polygons-that-tile-an-area).
* Critical
  - See **warning, error, and critical**.
* CRS
  - See **coordinate reference system**.
* Custom check
  - A **validation step** that uses a function you write, for rules that none of the built-in
    validation methods cover. Your function receives the table and returns `True` or `False` values
    showing what passed. Added with [specially()](../../reference/Validate.specially.md#pointblank.Validate.specially). [Learn
    more](../validation-plan/validation-methods.md).
* Dangle
  - An end of a line that stops just short of another line (an *undershoot*) or runs just past it
    (an *overshoot*), where the two should meet, such as a road digitized to end 30 cm from the road
    it joins. The lines look connected on a map, but a route along the network can't pass through
    the gap. [col\_vals\_geo\_not\_dangling()](../../reference/Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling) fails the rows whose line has an end
    that touches no other line but is within `tolerance=` of one (a distance, in the units of the
     **CRS**); an end that's further from every line is a dead end, and passes. See also **geospatial
    check** and **node**. [Learn
    more](../advanced-validation/geospatial-data.md#lines-that-should-meet).
* Data card
  - A Markdown document that describes a dataset for the people who use it, written from a
    validation with [Validate.to\_data\_card()](../../reference/Validate.to_data_card.md#pointblank.Validate.to_data_card). By default it's a Hugging Face dataset card, which can
    be saved as the `README.md` of a dataset on the Hub, and `format="datasheet"` gives a datasheet
    (from *Datasheets for Datasets*) instead. The results of the validation, including the **health
    score**, are the evidence of the data's quality, and with `ablation=` the card also gives the
    measured effect of each check (see **ablation**). Details the validation can't know, like the
    license, are given as arguments. [Learn more](../post-interrogation/data-cards.md).
* Data coherence
  - In **test data generation**, the way related columns are made to fit together within each row.
    For example, an email address is made from the person's name, and the address, city, postcode,
    phone number, and coordinates all belong to the same place. This happens on its own when related
     **presets** are used together, and it still holds when rows from several countries are mixed.
    [Learn more](../test-data-generation/country-specific-data.md#data-coherence).
* Data extract
  - The rows that failed a **validation step**, saved during **interrogation** so you can look at
    them afterwards. You get them with [Validate.get\_data\_extracts()](../../reference/Validate.get_data_extracts.md#pointblank.Validate.get_data_extracts). Only steps that check values
    row by row produce extracts. Options on [interrogate()](../../reference/Validate.interrogate.md#pointblank.Validate.interrogate), such as `extract_limit=`, control how
    many rows are kept. See also **sundering**. [Learn more](../post-interrogation/extracts.md).
* Data freshness
  - Whether a table has recent data. [data\_freshness()](../../reference/Validate.data_freshness.md#pointblank.Validate.data_freshness) checks that the latest
    date or time in a column is no older than `max_age=`, given as text like `"6h"`, `"2d"`, or `"1d   12h"`. The **validation report** shows how old the data was, which helps tell a small delay from a
    pipeline that has stopped. [Learn more](../validation-plan/validation-methods.md).
* DataScan
  - An object that holds a column-by-column profile of a table, with statistics like counts, missing
    values, and averages. It's what the **column summary table** is built from. You can save a
     [DataScan](../../reference/DataScan.md#pointblank.DataScan) to a JSON file, load it again later, and compare two scans to spot **drift**. [Learn
    more](../data-inspection/col-summary-tbl.md).
* Datasheet
  - See **data card**.
* Defect injection
  - Adding a problem to clean rows on purpose, to see how much it would hurt a model, with
     [Ablation.inject()](../../reference/Ablation.inject.md#pointblank.Ablation.inject). The defect can be missing values (`"null"`), values moved to the wrong rows
    (`"shuffle"`), text cut short (`"truncate"`), copied rows (`"duplicate"`), or a function you
    write, and it's added to a growing share of the rows (`rates=`). [Ablation.suggest\_thresholds()](../../reference/Ablation.suggest_thresholds.md#pointblank.Ablation.suggest_thresholds)
    then works out the share of failing rows at which the harm becomes too much, as **thresholds**
    for the step that checks for the defect. See also **ablation**. [Learn
    more](../post-interrogation/data-ablation.md#injecting-defects).
* Define-XML
  - A **CDISC** file format (written in XML) that describes a clinical trial dataset: its column
    names, labels, types, and allowed values. Pointblank can read Define-XML files with
     [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata) and can pass them to **CORE**. [Learn
    more](../metadata-import/cdisc-validation.md).
* Direction
  - See **source and target**.
* Domain
  - See **SDTM**.
* DraftValidation
  - A tool that uses an LLM to write a first draft of a **validation plan** for your table. It sends
    the model a summary of your table (column types, counts, and basic statistics) rather than the
    full data, and gives back Python code for you to review and adjust. Available through the
     [DraftValidation](../../reference/DraftValidation.md#pointblank.DraftValidation) class. See also **AI Validation Editor**. [Learn
    more](../advanced-validation/draft-validation.md).
* Drift
  - A change in a table between two points in time, like a column being added or removed, or the
    typical values in a column shifting. You can look for drift by comparing two **DataScan** objects
    with [DataScan.compare()](../../reference/DataScan.compare.md#pointblank.DataScan.compare). It returns a [DataScanDiff](../../reference/DataScanDiff.md#pointblank.DataScanDiff), which lists the columns that were added,
    removed, or changed, along with **drift scores**. [Learn
    more](../data-inspection/col-summary-tbl.md).
* Drift score
  - A number that measures how far a column's values have shifted between two **DataScan** objects.
     [DataScan.compare()](../../reference/DataScan.compare.md#pointblank.DataScan.compare) gives two kinds. The PSI (Population Stability Index) works for numeric and
    categorical columns: under 0.1 means little change, and over 0.25 means a large shift. The KS
    (Kolmogorov-Smirnov) test works for numeric columns, and a small p-value (say, under 0.05) means
    the two sets of values differ. Drift scores need the original data, so they can't be worked out
    for a scan loaded from a JSON file. The same two measures are used by a **split check** and a
     **synthetic data check**. [Learn more](../data-inspection/col-summary-tbl.md).
* Error
  - See **warning, error, and critical**.
* Exit code
  - The number a command gives back when it finishes, which scripts and CI systems use to tell
    whether it succeeded (`0` means success). `pb validate --exit-code` gives a non-zero code if any
    check fails, and `pb run --fail-on` does so when a chosen **threshold** level is reached. `pb   compare` gives `0` if the tables match, `1` if they differ, and `2` if there was an error. [Learn
    more](../the-pointblank-cli/cli-data-validation.md).
* Expression check
  - A **validation step** that checks each row against a condition written in your table library's
    own syntax. For example, with Polars you might check `pl.col("end") > pl.col("start")`. Added
    with [col\_vals\_expr()](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr). See also **SQL check**. [Learn
    more](../advanced-validation/expressions.md).
* Field
  - A description of one column for **test data generation**, made with a helper such as
     [int\_field()](../../reference/int_field.md#pointblank.int_field), [float\_field()](../../reference/float_field.md#pointblank.float_field), [string\_field()](../../reference/string_field.md#pointblank.string_field), [bool\_field()](../../reference/bool_field.md#pointblank.bool_field), or [date\_field()](../../reference/date_field.md#pointblank.date_field). The options
    say what values are allowed, for example `min_val=`, `max_val=`, `allowed=`, `pattern=`,
     `preset=`, or `unique=True`, depending on the type. You put fields together in a [Schema](../../reference/Schema.md#pointblank.Schema) and
    pass it to [generate\_dataset()](../../reference/generate_dataset.md#pointblank.generate_dataset). [Learn
    more](../test-data-generation/generating-test-data.md#field-types).
* Field path
  - The name of a field in a struct column (a column with a few named fields in each row), written
    as the column's name, a dot, and the field's name, such as `"address.country"`. A field path can
    be used anywhere a column name can, for example in `columns=` or `pb.col()`. A column whose own
    name is exactly the text given is used first. See also **nested data**. [Learn
    more](../advanced-validation/nested-data.md#fields-of-struct-columns).
* Final action
  - An **action** that runs once, after all the **validation steps** are finished, whatever the
    results were. Final actions are useful for sending a summary, such as a message to a chat
    channel ([send\_slack\_notification()](../../reference/send_slack_notification.md#pointblank.send_slack_notification) makes one for Slack). You set them with the [FinalActions](../../reference/FinalActions.md#pointblank.FinalActions)
    class. Inside a final action, [get\_validation\_summary()](../../reference/get_validation_summary.md#pointblank.get_validation_summary) gives you the results. [Learn
    more](../validation-plan/actions.md).
* GeoParquet
  - A Parquet file with geometry columns, stored as **WKB**, and metadata that gives the **CRS** of
    each one (and can declare the **orientation** of its polygons). GeoPandas writes one with
     `to_parquet()`. Given the path of a GeoParquet file, Pointblank reads the geometries and their
    CRS, so that **geospatial checks** work on it. [Learn more](../advanced-validation/geospatial-data.md#checking-the-crs).
* Geospatial check
  - A **validation step** on the locations in a table: points made from a longitude and a latitude
    column (with [geo.point()](../../reference/geo.point.md#pointblank.geo.point)), or a column of geometries. [col\_vals\_geo\_valid()](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid)
    checks that each is valid, [col\_vals\_geo\_in\_region()](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region) that it's inside a
    region (such as a country, land, a table of polygons, or a region given in each row, like the
    country of a customer's address), [col\_vals\_geo\_type()](../../reference/Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type)
    that it's of the expected type (and, with `dims=`, has the expected dimensions),
     [col\_geo\_crs\_match()](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) that the column has the expected **CRS**,
     [col\_vals\_geo\_precision()](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision) that it has a coordinate with enough decimals,
     [col\_vals\_geo\_not\_stacked()](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked) that it isn't at a **stacked location** (or
    one of its **near copies**),
     [col\_vals\_geo\_speed()](../../reference/Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed) that a track's points move no faster than they can
    (which finds a **bad fix**), [col\_vals\_geo\_not\_overlapping()](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) that no
    two polygons share an area (an **overlap**), [col\_vals\_geo\_coverage()](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage)
    that the polygons form a valid **coverage**, [col\_vals\_geo\_not\_dangling()](../../reference/Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling)
    that the lines of a network have no **dangle**, [col\_vals\_geo\_noded()](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded)
    that they're **noded** (or, with `at="ends"`, meet only at their ends), and
     [col\_vals\_geo\_not\_isolated()](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) that a geometry isn't an **isolated point**
    (or an isolated line or polygon). Measures such as [geo.area()](../../reference/geo.area.md#pointblank.geo.area) are checked with the comparison
    methods. The **step report** of a check of rows has a map of the failing rows. See also
     **antimeridian**, **area of use**, **closing**, **Null Island**, **orientation**, **sliver**, and
     **WKT and WKB**. [Learn more](../advanced-validation/geospatial-data.md).
* Global settings
  - Default settings that apply to every validation in your Python session, changed with
     `pb.config()`. They control what the **validation report** includes (for example, the header,
    footer, and timings) and how the **health score** is calculated. Each call to `pb.config()` sets
    every option, so any option you leave out goes back to its default.
* Governance metadata
  - Details about who looks after a validation and who relies on it, given with `owner=`,
     `consumers=`, and `version=` in [Validate](../../reference/Validate.md#pointblank.Validate) (the same fields can be set in a **YAML workflow** or
    a **contract**). They're shown in the footer of the **validation report** and don't change how
    the checks run. [Learn more](../post-interrogation/validation-reports.md).
* Great Tables
  - The Python library Pointblank uses to make its tables, such as the **validation report**, the
     **step report**, and the **column summary table**. These come back as Great Tables `GT` objects,
    so you can show them, turn them into HTML with [as\_raw\_html()](../../reference/MultiValidateReport.as_raw_html.md#pointblank.MultiValidateReport.as_raw_html), or save them as an image with
     `gtsave()`.
* Health score
  - A single number from 0 to 100 that sums up data quality: the share of all **test units** that
    passed. Pointblank also works out a score for each **quality dimension**. Get the scores with
     `get_health_score()` and `get_dimension_scores()`, or show them with `get_scorecard()`. They
    appear in the **validation report** when you use `incl_dimensions=True`. When steps are split
    into **segments**, `by=` gives the scores of each segment, so that one bad region or source
    isn't hidden by the rest. [Learn more](../post-interrogation/quality-dimensions-and-scoring.md).
* Heuristic quality filter
  - A simple rule about a text document that's used to clean the data for training a language model,
    such as how many words it has, how long its words are, or how many of its lines repeat.
     [col\_vals\_text\_quality()](../../reference/Validate.col_vals_text_quality.md#pointblank.Validate.col_vals_text_quality) adds a **validation step** for each of the
    filters used for the Gopher models, with their limits as the defaults. Each one is a **scored
    check**. [Learn more](../advanced-validation/text-checks.md#heuristic-quality-filters).
* Holdout data
  - Data kept aside for scoring a model, so that every version of the training table in an
     **ablation** is judged against the same yardstick. Your `evaluate=` function uses it, and it's
    never ablated itself. With `Ablation(holdout=...)`, Pointblank also checks it with the same steps
    as the training table, since a problem in the holdout data affects every comparison. The results
    are in the ablation's `holdout_validation`. [Learn
    more](../post-interrogation/data-ablation.md#checking-the-held-out-data).
* Interrogation
  - Running the checks in a **validation plan**, which happens when you call `.interrogate()`.
    Nothing is checked until then. Interrogation runs every step, counts what passed and failed,
    compares the counts to the **thresholds**, runs any **actions**, and saves **data extracts**.
    [Learn more](../validation-plan/validation-overview.md).
* Isolated point
  - A row's point with no other row's point near it, while the rows of the table are near one
    another, such as a customer geocoded to a town of the same name in another country. It's often a
    valid point in a valid country, so no check of the row alone finds it.
     [col\_vals\_geo\_not\_isolated()](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) fails each row with fewer than `min_rows=`
    other rows within `max_distance=` of its point (rows at the same location count as each other's
    neighbours). A line or a polygon can be isolated too, such as a parcel in the wrong **CRS**:
    two geometries are near when their closest parts are. See also **stacked location**. [Learn
    more](../advanced-validation/geospatial-data.md#isolated-points).
* JSON report
  - The validation results as JSON text, which other programs can read. You get it with
     [Validate.get\_json\_report()](../../reference/Validate.get_json_report.md#pointblank.Validate.get_json_report), and you can choose which details to include with `use_fields=` or
    leave some out with `exclude_fields=`. See also **validation report**.
* Leakage
  - See **split check**.
* List check
  - A **validation step** on a list column (a column with a list of values in each row). Give
    [`list_len()`](../../reference/list_len.md#pointblank.list_len) to `columns=` to check the length of each row's list, or
    [`elements()`](../../reference/elements.md#pointblank.elements) to check its elements, where a row passes when all of its
    elements pass (or at least one, with `how="any"`). Each row is one **test unit**. See also
     **nested data**. [Learn more](../advanced-validation/nested-data.md#lengths-of-lists).
* MCP server
  - A way for AI assistants (such as the AI chat in VS Code or Positron) to use Pointblank for
    you. MCP (Model Context Protocol) is a standard way for AI tools to connect to
    other programs. Through it, an assistant can load data, build and run validations, and show
    previews and summaries. [Learn more](../integrations/mcp-quick-start.md).
* Metadata import
  - Reading a description of a dataset from a file made by another tool, and turning it into
    Pointblank checks. [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata) reads files from SPSS, SAS, and Stata, Frictionless Data
    Packages, CSV on the Web (CSVW), and **CDISC** standards like **Define-XML**. You can turn the
    result into a validation plan with `to_validate(data)` or into a **schema** with [to\_schema()](../../reference/pointblank.MetadataImport.to_schema.md).
    [Learn more](../metadata-import/metadata-import.md).
* Missing values table
  - A table showing where the missing values are in your data, made with [missing\_vals\_tbl()](../../reference/missing_vals_tbl.md#pointblank.missing_vals_tbl). By
    default it splits the rows into chunks and shades each chunk by how much of each column is
    missing. If you describe your **coded missing values** with `missing=`, it can also break them
    down by reason. [Learn more](../data-inspection/missing-vals-tbl.md).
* `na_pass`
  - An option on many validation methods that decides whether missing values (nulls) count as
    passing. The default, `na_pass=False`, counts them as failures. Set `na_pass=True` when missing
    values are acceptable. [Learn more](../validation-plan/validation-methods.md).
* Narwhals
  - The library Pointblank uses to work with tables from different **backends** in the same way. It's
    why a validation you write once works whether your table is in Polars, Pandas, or a database.
    Pointblank installs it for you, so you won't usually need to use it directly.
* Near copy
  - A location that's a few metres from another row's location, where both should be the same point,
    such as a geocoder's fallback point that's moved a little each time. Rounding the coordinates can
    put two near copies at different locations, so [col\_vals\_geo\_not\_stacked()](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked)
    with `within=` counts the rows within that distance of each row's location instead (two geometries
    are near each other when every point of each is within it of the other). The counts aren't
    transitive, since two rows near a third needn't be near each other. See also **stacked
    location**. [Learn more](../advanced-validation/geospatial-data.md#precision-and-stacked-locations).
* Near duplicate
  - A row that's almost the same as another, such as two copies of a web page that differ only in a
    date or a footer. [rows\_near\_distinct()](../../reference/Validate.rows_near_distinct.md#pointblank.Validate.rows_near_distinct) finds them by comparing the text in
    lower case and without punctuation, with `threshold=` setting how alike two rows must be. As with
     [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct), every row of a group of near duplicates fails, and the
     **step report** shows each group together. **Row flags** keep the first row of each group by
    default, and so does **sundering** with `duplicates="keep_first"`. [Learn
    more](../advanced-validation/text-checks.md#near-duplicates).
* Nested data
  - Columns whose values have parts, such as structs (with named fields) and lists, which are common
    in tables read from JSON and Parquet files. Pointblank checks them with a **field path** or a
     **list check**, using the usual **validation methods**. [Learn
    more](../advanced-validation/nested-data.md).
* Node (noded)
  - A point where lines of a network are joined, such as a road junction. Lines are *noded* when
    every point where one meets another is a vertex of each (a node), so that a route along the
    network can turn there. Two roads digitized one at a time can cross with no vertex where they
    cross, or a road can end on another that has no vertex there.
     [col\_vals\_geo\_noded()](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded) fails the rows whose line meets another away from
    its own vertices, or, with `at="ends"` (for a routing graph, whose edges join only at their
    ends), away from its ends. A line that crosses or runs back over itself where it has no vertex
    fails too, though it's a valid geometry. See also **dangle** and **geospatial check**. [Learn
    more](../advanced-validation/geospatial-data.md#unnoded-crossings).
* Null flavor
  - A standard code from the HL7 and **CDISC** standards that says why a value is missing. For
    example, `"NI"` means no information, `"UNK"` means unknown, and `"ASKU"` means asked but
    unknown. [MissingSpec.from\_cdisc\_null\_flavors()](../../reference/pointblank.MissingSpec.from_cdisc_null_flavors.md) sets up all 14 codes for you. See also **coded
    missing value**. [Learn more](../metadata-import/cdisc-validation.md).
* Null Island
  - The point at latitude 0 and longitude 0, in the Gulf of Guinea. A location there is almost
    always a missing one that was filled in with zeros, so [col\_vals\_geo\_valid()](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid)
    fails a geometry at exactly (0, 0) unless `allow_null_island=True`. See also **geospatial
    check**. [Learn more](../advanced-validation/geospatial-data.md#checking-coordinates).
* OpenTelemetry integration
  - OpenTelemetry is a widely used standard for sending measurements from programs to monitoring
    tools such as Grafana or Datadog. Adding [emit\_otel()](../../reference/emit_otel.md#pointblank.emit_otel) as a **final action** sends numbers like
    pass rates and **threshold** breaches after each validation. This lets you track data quality
    on the same dashboards as the rest of your systems. [Learn
    more](../integrations/otel-integration.md).
* Orientation (winding order)
  - The direction that a ring of a polygon goes in: counterclockwise or clockwise. GeoJSON has the
    outer ring of a polygon go counterclockwise and its holes clockwise, a shapefile has it the other
    way around, and a **GeoParquet** file can declare it. With `orientation="ccw"` (or `"cw"`),
     [col\_vals\_geo\_valid()](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) fails a polygon wound the other way. See also
     **geospatial check**. [Learn
    more](../advanced-validation/geospatial-data.md#the-antimeridian-winding-and-areas-of-use).
* Outlier
  - A value far from the rest of its column, such as a spike in the gradient norm of a training run
    or an amount typed with too many zeros. [col\_vals\_not\_outlier()](../../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier) fails the
    values outside the column's normal range, found from the values themselves (by default, the
    median plus or minus 3 scaled median absolute deviations, as in `pb.anomaly()`). With `window=`,
    each value is compared with the values just before it, for a column that trends. [Learn
    more](../validation-plan/validation-methods.md#checking-for-outliers).
* Overlap
  - An area that two polygons of a table share, where they should only meet, such as parcels or
    districts that should tile an area. It comes from a polygon drawn over its neighbour, a boundary
    digitized twice, or a polygon loaded twice. Polygons that only touch (along an edge, or at a
    corner) don't overlap. [col\_vals\_geo\_not\_overlapping()](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) fails the rows
    whose polygon overlaps that of another row by more than `max_overlap=` (an area, in the units of
    the **CRS**, squared). See also **coverage**, **geospatial check**, and **sliver**. [Learn
    more](../advanced-validation/geospatial-data.md#overlapping-polygons).
* Partitions
  - A way to compare tables that are too large to fit in memory. With `partitions=N`,
    [`compare()`](../../reference/compare.md#pointblank.compare) (and [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) and
     [tbl\_reconcile()](../../reference/Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile)) works through the tables in N passes, each covering a
    share of the keys from both tables. The results are the same as in a single pass, but less memory
    is needed at once. More partitions use less memory but take longer. See also **table comparison**.
    [Learn more](../table-comparison/comparing-large-files.md).
* Personal information check
  - A check that text has no email addresses, phone numbers, credit card numbers, or other personal
    information, made with [col\_vals\_no\_pii()](../../reference/Validate.col_vals_no_pii.md#pointblank.Validate.col_vals_no_pii). Its checks are patterns
    ([col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex) steps), so they work on any **backend**, but they find
    likely matches rather than certain ones. [Learn
    more](../advanced-validation/text-checks.md#language-length-and-personal-information).
* PII (personally identifiable information)
  - See **personal information check**.
* Pipeline
  - A data-processing step with **contracts** on both sides. A [Pipeline](../../reference/Pipeline.md#pointblank.Pipeline) checks the incoming data
    (the source), runs your transformation function, then checks the result (the target), all in
    one call to `run(data, transform)`. By default, if the incoming data fails, the transformation is
    skipped. The [PipelineResult](../../reference/PipelineResult.md#pointblank.PipelineResult) that comes back holds both validations and the transformed data,
    and its `passed` is `True` only if both checks passed. Checking data at these two points is
    sometimes called *boundary enforcement*. See also **source and target** and **violation
    handling**. [Learn more](../contracts-and-pipelines/pipelines.md).
* Plan serialization
  - Turning a **validation plan** into text so it can be saved, shared, reviewed, or rebuilt later.
     [Validate.to\_code()](../../reference/Validate.to_code.md#pointblank.Validate.to_code) gives Python code, [Validate.to\_yaml()](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml) gives a **YAML workflow**, and
     [Validate.to\_json\_schema()](../../reference/Validate.to_json_schema.md#pointblank.Validate.to_json_schema) gives a JSON Schema document. See also **round trip**. [Learn
    more](../advanced-validation/plan-serialization.md).
* Preprocessing
  - Changing the table for just one step before it's checked, using the `pre=` option. You give
     `pre=` a function that takes the table and returns a changed version, for example with some rows
    filtered out or a new column added. The original data and other steps are not affected. The
    number of **test units** is counted after the change. Since the rows such a step checked can't
    be matched to the table's rows, steps with `pre=` are left out of **sundering**, **row flags**,
    and **ablations**. If your function only filters rows or changes their values, wrap it in
     [row\_preserving()](../../reference/row_preserving.md#pointblank.row_preserving) so that its step is used there too. To check only the rows where a SQL
    condition is true, use `pre=where("...")`, which is always used there. [Learn
    more](../validation-plan/preprocessing.md).
* Preset
  - A ready-made kind of realistic text for **test data generation**, chosen with
     `string_field(preset=...)`. There are presets for names, email addresses, street addresses,
    cities, phone numbers, company names, URLs, credit card numbers, and more. [profile\_fields()](../../reference/profile_fields.md#pointblank.profile_fields)
    gives a whole set of person-related presets at once. Presets follow the `country=` given to
     [generate\_dataset()](../../reference/generate_dataset.md#pointblank.generate_dataset), and related presets fit together within a row (see **data coherence**).
    [Learn more](../test-data-generation/generating-test-data.md#available-presets).
* Preview
  - A quick look at a table showing the first and last few rows along with each column's type, made
    with [preview()](../../reference/preview.md#pointblank.preview). See also **column summary table**. [Learn
    more](../data-inspection/preview.md).
* `python:` block
  - A way to write Python code inside a **YAML workflow**, for settings that need it, such as `tbl`,
     `pre`, `expr`, and `actions`. The code isn't sandboxed, so it only runs if you allow it with
     `allow_python=True` (or `pb run --allow-python`). A few simple calls, such as `pb.col()` and
     `pb.load_dataset()`, work without it. The `_target_` mappings of a **composed configuration**,
    which make Python objects, need it too. [Learn more](../yaml/yaml-reference.md).
* Quality dimension
  - A category describing what kind of data quality a step measures. The categories are
     *completeness*, *validity*, *uniqueness*, *consistency*, *timeliness*, and *volume*. Each
    validation method has a default category (for example, [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)
    measures completeness), and you can change it with `dimension=`. Each dimension gets its own
    score, and together they make up the **health score**. [Learn
    more](../post-interrogation/quality-dimensions-and-scoring.md).
* RAG checks
  - Checks for the data behind a retrieval-augmented generation (RAG) system, which answers a
    question by finding chunks of text like it in a corpus and giving them to an LLM.
    [`pb.rag.corpus_checks()`](../../reference/rag.corpus_checks.md#pointblank.rag.corpus_checks) checks that every chunk has text, a
    unique id, the metadata the system needs (such as its source), a useful length, no **near
    duplicates**, and a recent update. [`pb.rag.eval_checks()`](../../reference/rag.eval_checks.md#pointblank.rag.eval_checks) checks
    the evaluation set: that its questions aren't repeated, that each one's *gold* document (the one
    that answers it) is in the corpus, and, with a **scorer**, that each gold passage is relevant to
    its question. See also **step bundle**. [Learn more](../advanced-validation/rag-checks.md).
* Reconciliation
  - Checking that two tables add up to the same numbers even though their rows differ, for example
    that a summary table agrees with the detailed records it was built from.
     [tbl\_reconcile()](../../reference/Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) groups both tables by the `keys=` columns, totals the
     `measures=` columns (with `agg="sum"` by default, or `"count"`, `"mean"`, `"min"`, or `"max"`),
    and compares the results group by group. Each group is one **test unit**. See also **table
    comparison**. [Learn more](../table-comparison/comparing-tables.md).
* Reference data
  - A second table, such as last month's data, that **aggregate checks** can compare with. You set it
    with `Validate(reference=...)`. When an aggregate check is given no `value=`, it compares with
    the same column in the reference data, so `col_sum_eq(columns="revenue", tol=50)` checks that the
    total revenue is within 50 of the reference table's total. To compare with a different column of
    the reference data, use `value=pb.ref("column_name")`. [Learn
    more](../validation-plan/validation-methods.md).
* Reference run
  - An earlier run of the same job (for example, a training run of the code before a change) that a
    new run is compared with. Two runs don't give the same numbers, so
     [col\_vals\_within\_runs()](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs) takes several reference runs and checks each value
    of the new run against the spread of their values at the same key, such as the same training
    step. A key that too few runs have has no band, and fails. [Learn
    more](../table-comparison/checking-training-runs.md).
* Referential check
  - A check that every value in a column also appears in a column of another table, for example that
    every `customer_id` in an orders table exists in the customers table. Added with
     [col\_vals\_in\_table()](../../reference/Validate.col_vals_in_table.md#pointblank.Validate.col_vals_in_table). [Learn
    more](../validation-plan/validation-methods.md).
* Report language
  - The language used for the text in reports and in generated **briefs**, set with
     `Validate(lang=...)`. Forty languages are available. A separate option, `locale=`, controls how
    numbers are formatted (for example, whether a comma or a period is used as the decimal mark).
    What's made from a validation, such as an **ablation**\'s report or a **data card**, uses the same
    language, and these (along with the reports of a **split check** or a **synthetic data check**)
    also take `lang=` and `locale=` of their own. [Learn
    more](../post-interrogation/validation-reports.md#reports-in-other-languages).
* Round trip
  - Turning something into another form and back again, ending up with the same thing. For example, a
     **validation plan** saved with [`to_yaml()`](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml) and loaded again with
     [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate), or a **contract** imported from JSON Schema and exported back. Anything that
    both forms can express survives the round trip. Things that only one form can express, such as a
     `pre=` function, are replaced with a placeholder or left out. [Learn
    more](../advanced-validation/plan-serialization.md).
* Row-based check
  - A check on whole rows rather than on single values. [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)
    checks that no row appears more than once, and [rows\_complete()](../../reference/Validate.rows_complete.md#pointblank.Validate.rows_complete) checks
    that no row has missing values. Both can look at just some of the columns with `columns_subset=`.
    See also **near duplicate**. [Learn more](../validation-plan/validation-methods.md).
* Row flags
  - A copy of the table with a `True`/`False` column for each row-level **validation step**
    (`pb_failed_1_`, `pb_failed_2_`, and so on) saying whether the row failed it, made with
     [Validate.get\_row\_flags()](../../reference/Validate.get_row_flags.md#pointblank.Validate.get_row_flags). It also has the number of steps each row failed (`pb_n_failed_`), the
    share of its checks that it passed (`pb_row_score_`), and the scores of any **scored checks**.
    Where **sundering** only splits the rows into passing and failing, the flags let you decide later
    which checks matter for each use of the data. [Learn
    more](../post-interrogation/sundering.md#flagging-rows-instead-of-splitting-them).
* Row-preserving preprocessing
  - See **preprocessing**.
* Row status
  - The result for one row in a **table comparison**: `match` (in both tables, with equal values),
     `changed` (in both tables, but at least one value differs), `missing` (only in the source table),
     `extra` (only in the target table), or `dup_key` (its key appears more than once, so it can't be
    matched up). The counts are in the [status\_counts](../../reference/Comparison.status_counts.md#pointblank.Comparison.status_counts) of a [Comparison](../../reference/Comparison.md#pointblank.Comparison). See also **source and
    target**. [Learn more](../table-comparison/comparing-tables.md).
* Schema
  - A description of the columns a table should have: their names and, optionally, their types. You
    write one with the [Schema](../../reference/Schema.md#pointblank.Schema) class and check a table against it with
     [col\_schema\_match()](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match), with options for how strict to be about column order,
    capital letters, and types. [schema\_from\_tbl()](../../reference/schema_from_tbl.md#pointblank.schema_from_tbl) builds a schema from an existing table. [Learn
    more](../advanced-validation/schema-validation.md).
* Scorecard
  - A compact table showing the **health score** and the score for each **quality dimension**, made
    with [Validate.get\_scorecard()](../../reference/Validate.get_scorecard.md#pointblank.Validate.get_scorecard). [Learn
    more](../post-interrogation/quality-dimensions-and-scoring.md).
* Scored check
  - A **validation step** that gives each row a score with a **scorer** and checks that the score is
    within bounds (`min_val=` and `max_val=`). This is for checks about the meaning of text, such as
    whether a document is in the expected language, whether a passage answers its query, or whether
    text is of good quality. Added with [col\_vals\_scored()](../../reference/Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored). Rows without a
    score fail unless `na_pass=True`. The scores are kept with the results, so they show in the
     **step report** and the **row flags**. [Learn more](../advanced-validation/scored-validation.md).
* Scorer
  - A function that takes a batch of rows (as a list of dictionaries) and returns a score for each,
    used by a **scored check**. You can write your own, or use one of the adapters in `pb.scorers`
    for common kinds of models, such as [`reranker()`](../../reference/scorers.reranker.md#pointblank.scorers.reranker),
    [`classifier()`](../../reference/scorers.classifier.md#pointblank.scorers.classifier), [`langid()`](../../reference/scorers.langid.md#pointblank.scorers.langid),
    and [`token_count()`](../../reference/scorers.token_count.md#pointblank.scorers.token_count). The adapters use models you already
    have, since Pointblank never trains one. Scores are cached by the scorer's name and version and
    the row's values, so no row is scored twice, and with a directory as `cache=`, the cache is kept
    on disk for later sessions. [Learn
    more](../advanced-validation/scored-validation.md#writing-a-scorer).
* SDTM (Study Data Tabulation Model)
  - A **CDISC** standard for organizing the data collected in a clinical trial into tables called
     *domains*, such as DM (demographics), AE (adverse events), and LB (lab results). Pointblank can
    check that a domain has the columns the standard requires ([validate\_sdtm\_structure()](../../reference/validate_sdtm_structure.md#pointblank.validate_sdtm_structure)), and it
    can check datasets against the SDTM rules ([validate\_sdtmig()](../../reference/validate_sdtmig.md#pointblank.validate_sdtmig)). [Learn
    more](../metadata-import/cdisc-validation.md).
* SDTMIG (SDTM Implementation Guide)
  - CDISC's detailed rules for how data should be laid out in **SDTM** domains: which columns each
    domain needs, what values they can hold, and how the domains relate to each other.
     [validate\_sdtmig()](../../reference/validate_sdtmig.md#pointblank.validate_sdtmig) checks a set of domains against the SDTMIG 3.4 rules, without needing
     **CORE**, and gives back a **conformance report**. [Learn
    more](../metadata-import/cdisc-submission-conformance.md).
* Seed
  - A number that makes randomly generated data repeatable: `generate_dataset(schema, seed=23)` gives
    the same rows each time with the same version of Pointblank. The [generate\_dataset](../../reference/generate_dataset.md#pointblank.generate_dataset) pytest
    fixture picks a seed from each test's name, so every test gets its own data, which stays the
    same from one run to the next. In a **synthetic data check**, the *seed* is something else: the
    real data that the synthetic data was made from. [Learn
    more](../test-data-generation/pytest-fixture.md).
* Segment
  - A group of rows that gets checked and reported on its own. Using `segments=` splits one step
    into several, one per group. For example, `segments="region"` makes one step for each region in
    the table, and `segments=("region", ["East", "West"])` makes steps for just those two regions. To
    treat several values as one group, use [seg\_group()](../../reference/seg_group.md#pointblank.seg_group). [Learn
    more](../validation-plan/segmentation.md).
* Severity level
  - See **warning, error, and critical**.
* Shapley value
  - A step's fair share of the effect of removing the failing rows of every step in an
     **ablation**. The steps\' failing rows overlap, so their effects on their own don't add up to the
    effect of removing them all. A step's Shapley value is its average effect when it's added to
    every combination of the other steps, and the values of all the steps add up to the total.
     [Ablation.shapley()](../../reference/Ablation.shapley.md#pointblank.Ablation.shapley) adds the variants that are needed, and [Ablation.get\_shapley()](../../reference/Ablation.get_shapley.md#pointblank.Ablation.get_shapley) gives the
    values as a table. [Learn
    more](../post-interrogation/data-ablation.md#sharing-the-effect-among-the-steps).
* Sliver
  - A thin polygon left where two shapes should have met but don't quite, such as a gap between two
    parcels. A sliver is valid, and a long one can have the area of a small parcel, but its inscribed
    radius (the radius of the largest circle inside it) is half its width, so
     [geo.inscribed\_radius()](../../reference/geo.inscribed_radius.md#pointblank.geo.inscribed_radius) in a comparison method finds it. A spike (a vertex far out on a thin
    wedge) is valid too, but has a small minimum clearance, which [geo.clearance()](../../reference/geo.clearance.md#pointblank.geo.clearance) measures. A gap
    between polygons that should tile an area is found with `gap_width=` in
     [col\_vals\_geo\_coverage()](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage). See also **coverage** and **geospatial check**.
    [Learn
    more](../advanced-validation/geospatial-data.md#dimensions-slivers-and-spikes).
* Source and target
  - The two sides of a **table comparison** or a **pipeline**. In a table comparison, the source is
    the table you start from and the target is the one checked against it. With
     [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match), the table being validated is the target, and `tbl_compare=`
    is the source. In a pipeline, the source is the data going into your transformation and the target
    is what comes out, and each can have its own **contract**. A contract's `direction=` (`"source"`
    or `"target"`) records which side it's meant for. [Learn
    more](../contracts-and-pipelines/pipelines.md).
* Specification check
  - A check that text values follow a well-known format, such as email addresses, URLs, postal
    codes, credit card numbers, ISBNs, VINs, or IBANs. Added with
     [col\_vals\_within\_spec()](../../reference/Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec), for example with `spec="email"` or
     `spec="postal_code[USA]"`. [Learn more](../validation-plan/validation-methods.md).
* Split check
  - A check that the splits of a dataset (for example, the training, validation, and test splits
    used for a model) are independent and alike. [check\_splits()](../../reference/check_splits.md#pointblank.check_splits) finds rows of one split that are
    also in another (*leakage*), exactly or, with `near=True`, nearly; labels that a split is missing
    or has on its own (with `label=`); and columns whose values are distributed differently (with
     **drift scores**). It returns a [SplitCheck](../../reference/SplitCheck.md#pointblank.SplitCheck), whose `ok` is `True` if no problems were found and
    whose [issues](../../reference/pointblank.ConformanceReport.issues.md) lists them. [Learn more](../table-comparison/checking-splits.md).
* SQL check
  - A **validation step** that checks each row against a condition written in SQL, such as
     `end_date >= start_date`. The condition is run in the table's own SQL (Polars SQL, the
    database's SQL, or Spark SQL), and it can be kept in a YAML configuration without Python code.
    Added with [col\_vals\_sql()](../../reference/Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql). See also **expression check**. [Learn
    more](../advanced-validation/expressions.md#checks-written-in-sql).
* Stacked location
  - A location that many rows of a table share, such as the point a geocoder gives for a town or a
    country when it can't match an address, or a default location that was filled in. Such points are
    valid and often in the right region, but they usually have fewer decimals than the others.
     [col\_vals\_geo\_not\_stacked()](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked) fails the rows at a location with more than
     `max_rows=` rows (after rounding the coordinates, with `decimals=`, or counting the rows within a
    distance of each row's location, with `within=`), and
     [col\_vals\_geo\_precision()](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision) fails the points with too few decimals. See also
     **geospatial check** and **near copy**. [Learn
    more](../advanced-validation/geospatial-data.md#precision-and-stacked-locations).
* Status check
  - A method that tells you how a validation went, as `True` or `False`, without stopping your code.
    [`all_passed()`](../../reference/Validate.all_passed.md#pointblank.Validate.all_passed) tells you whether every **test unit** passed, and
     `above_threshold()`, [warning()](../../reference/Validate.warning.md#pointblank.Validate.warning), [error()](../../reference/Validate.error.md#pointblank.Validate.error), and [critical()](../../reference/Validate.critical.md#pointblank.Validate.critical) tell you whether **threshold**
    levels were reached. See also **assertion**. [Learn more](../advanced-validation/assertions.md).
* Step
  - Usually short for **validation step**. In a **contract**, the [Step](../../reference/Step.md#pointblank.Step) class describes one
    validation method call by its name and arguments (for example, `Step("col_vals_not_null",   columns="id")`), so that it can be saved as YAML or JSON. [Learn
    more](../contracts-and-pipelines/contracts.md).
* Step bundle
  - A ready-made set of **validation steps** for a common task, given as a [Steps](../../reference/Steps.md#pointblank.Steps) collection that you
    add to a validation with [Validate.add\_steps()](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps). For RAG data, there are
    [`pb.rag.corpus_checks()`](../../reference/rag.corpus_checks.md#pointblank.rag.corpus_checks) and
    [`pb.rag.eval_checks()`](../../reference/rag.eval_checks.md#pointblank.rag.eval_checks). Each step of a bundle is an ordinary
    step, so you can change it or turn it off. In a **YAML workflow**, a bundle is a step entry named
    for its function (`rag.corpus_checks:` or `rag.eval_checks:`) that expands into the same steps.
    See also **composable steps**. [Learn more](../advanced-validation/rag-checks.md).
* Step report
  - A detailed view of a single **validation step**, showing what it checked and, where it makes
    sense, the rows that failed. You get one with [Validate.get\_step\_report()](../../reference/Validate.get_step_report.md#pointblank.Validate.get_step_report). The step report of a
     **geospatial check** has a map of the failing rows too. See also **validation report**. [Learn
    more](../post-interrogation/step-reports.md).
* Structured missingness
  - See **coded missing value**.
* Sundering
  - Splitting a table in two after validation: the rows that passed every row-by-row check, and the
    rows that failed at least one. You get either part with [Validate.get\_sundered\_data()](../../reference/Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data), using
     `type="pass"` or `type="fail"`. Steps with `pre=` are left out unless the function is marked
    with [row\_preserving()](../../reference/row_preserving.md#pointblank.row_preserving) or is a [where()](../../reference/where.md#pointblank.where) filter (see **preprocessing**), and checks for duplicate rows are left out
    unless you say which copy to keep with `duplicates=` (such as `"keep_first"`). To see which steps
    each row failed, use **row flags**. See also **data extract**. [Learn
    more](../post-interrogation/sundering.md).
* Sweep
  - A set of **ablation** variants that try one setting at several values, to find where a limit
    should be. [Ablation.sweep\_step()](../../reference/Ablation.sweep_step.md#pointblank.Ablation.sweep_step) makes a variant for each of a list of values of one of a step's
    parameters (for example, `value=` at 1,500, 2,000, and 2,500), removing the rows that fail the
    step with that value. [Ablation.sweep\_score()](../../reference/Ablation.sweep_score.md#pointblank.Ablation.sweep_score) removes a growing share of the highest- or
    lowest-scoring rows of a **scored check**. The report shows the effect at each value as a curve.
    [Learn more](../post-interrogation/data-ablation.md#sweeping-a-threshold).
* Synthetic data check
  - A comparison of synthetic data with the real data it was made from (its *seed*), made with
     [check\_synthetic()](../../reference/check_synthetic.md#pointblank.check_synthetic). It checks *fidelity* (whether each column's values and share of missing
    values are like the seed's, using **drift scores**), *diversity* (whether rows or text repeat
    more than in the seed, a sign of a generator stuck on a few kinds of rows), and *copies*
    (synthetic rows that are the same as a seed row, or whose text nearly is, which can give private
    data away). It returns a [SyntheticCheck](../../reference/SyntheticCheck.md#pointblank.SyntheticCheck), whose `ok` is `True` if no problems were found and
    whose [issues](../../reference/pointblank.ConformanceReport.issues.md) lists them. [Learn more](../table-comparison/checking-synthetic-data.md).
* Table comparison
  - Finding the differences between two tables. [`compare()`](../../reference/compare.md#pointblank.compare) matches up the
    rows of a source table and a target table, gives each row a **row status** (such as `changed` or
     `missing`), and reports any differences in their columns. It returns a [Comparison](../../reference/Comparison.md#pointblank.Comparison) object, which
    counts as `True` only if the tables match. Rows can be matched by key columns (`keys="id"`), by
    position (the default), or regardless of order (`keys="*"`), and small differences can be allowed
    with `tolerance=` or ignored with `normalize=` (for example, letter case). As a **validation
    step**, [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) runs the same comparison with each row as a **test
    unit**, and [tbl\_reconcile()](../../reference/Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) compares totals instead (see
     **reconciliation**). From the **CLI**, use `pb compare`. To check only the number of rows or
    columns, use [row\_count\_match()](../../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match) or
     [col\_count\_match()](../../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match). See also **source and target** and **partitions**.
    [Learn more](../table-comparison/comparing-tables.md).
* Test data generation
  - Making realistic fake tables for testing and demos. You describe each column in a [Schema](../../reference/Schema.md#pointblank.Schema) with
     **fields**, such as `int_field(min_val=1)` or `string_field(preset="email")`, and then create
    rows with [generate\_dataset()](../../reference/generate_dataset.md#pointblank.generate_dataset). Use `country=` for data that fits one or more countries, and
     `seed=` to get the same rows every time. When Pointblank is installed, a [generate\_dataset](../../reference/generate_dataset.md#pointblank.generate_dataset)
    fixture is also available in pytest. Not to be confused with **test datasets**. See also
     **preset**, **data coherence**, and **seed**. [Learn
    more](../test-data-generation/generating-test-data.md).
* Test dataset
  - One of the sample tables that comes with Pointblank, loaded with [load\_dataset()](../../reference/load_dataset.md#pointblank.load_dataset). The choices
    are `small_table`, `game_revenue`, `nycflights`, `global_sales`, and `training_runs`, and twelve
    geospatial datasets of points, lines, or polygons (such as `depots` and `service_zones`), and
     `tbl_type=` sets which **backend** you get (for example, `"polars"`, `"pandas"`, `"duckdb"`, or,
    for a geospatial dataset, `"geopandas"`). They're used in examples throughout the documentation.
    [Learn more](../getting-started/datasets.md).
* Test unit
  - A single thing that passes or fails in a **validation step**. When a step checks the values in a
    column, each value is one test unit, so checking a column in a 100-row table gives 100 test units.
    When a step checks the table or column as a whole (like [col\_exists()](../../reference/Validate.col_exists.md#pointblank.Validate.col_exists) or
     [col\_sum\_gt()](../../reference/Validate.col_sum_gt.md#pointblank.Validate.col_sum_gt)), there is just one test unit. The pass and fail counts in the **validation
    report** are counts of test units. [Learn more](../getting-started/quickstart.md).
* Threshold
  - A limit on how many failing **test units** a step can have before it's flagged. A threshold can
    be a fraction (`0.1` means 10% of test units) or a count (`5` means five test units); any value
    of 1 or more is treated as a count. There are three levels: **warning, error, and critical**. A
    level is reached when the failures meet or go past its threshold. You set thresholds for the
    whole validation (`Validate(thresholds=...)`) or for a single step, either with the
     [Thresholds](../../reference/Thresholds.md#pointblank.Thresholds) class or with a shortcut like `(0.1, 0.2, 0.3)`. [Learn
    more](../validation-plan/thresholds.md).
* Tolerance
  - How far a result can be from the expected one and still pass. **Aggregate checks** and
     [col\_pct\_null()](../../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null) take `tol=`: for example,
     `col_avg_eq(columns="x", value=10, tol=0.5)` passes for any average from 9.5 to 10.5. In a **table
    comparison**, `tolerance=` sets how much two values may differ, as an absolute amount (`atol`), as
    a share of the source value (`rtol`), or, for dates and times, as a length of time like `"1s"`.
    [Learn more](../validation-plan/validation-methods.md).
* Trend check
  - A check that a column's values go up ([col\_vals\_increasing()](../../reference/Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing)) or down
    ([col\_vals\_decreasing()](../../reference/Validate.col_vals_decreasing.md#pointblank.Validate.col_vals_decreasing)) from one row to the next, as in a time series.
    Repeated values fail unless `allow_stationary=True`. Rows are compared in the table's own order,
    or in the order given by `order_by=`, which database tables need since their rows have no fixed
    order. [Learn more](../validation-plan/validation-methods.md).
* Validate
  - The main class in Pointblank. A [Validate](../../reference/Validate.md#pointblank.Validate) object holds your table, settings like
     **thresholds** and **actions**, and the **validation plan**. You add checks by calling
    validation methods on it, one after another, and run them with `.interrogate()`. Afterwards, the
    same object gives you reports, **data extracts**, and results. [Learn
    more](../validation-plan/validation-overview.md).
* Validation method
  - A method of [Validate](../../reference/Validate.md#pointblank.Validate) that adds a check to the **validation plan**, such as
     [col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) (values are greater than some number) or
     [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) (no duplicate rows). Each call adds one or more
     **validation steps**. [Learn more](../validation-plan/validation-methods.md).
* Validation plan
  - The list of checks you've added to a [Validate](../../reference/Validate.md#pointblank.Validate) object. Building the plan doesn't check anything
    yet: it only records what should be checked. The checks happen during **interrogation**. Plans
    can also be written in YAML (see **YAML workflow**). [Learn
    more](../validation-plan/validation-overview.md).
* Validation report
  - The table that summarizes the results of every **validation step** after **interrogation**. It
    shows each step's description, which columns it checked, how many **test units** passed and
    failed, and which **threshold** levels were reached. You get it with
     [Validate.get\_tabular\_report()](../../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). See also **step report**, **JSON report**, and **report
    language**. [Learn more](../post-interrogation/validation-reports.md).
* Validation step
  - One check in a **validation plan**. Each call to a **validation method** creates at least one
    step: one for each column it checks and one for each **segment**. Steps are numbered from 1.
    After **interrogation**, each step records how many **test units** passed and failed and which
     **threshold** levels were reached. [Learn more](../validation-plan/validation-methods.md).
* Validation template
  - A **YAML workflow** written to be used with many tables. Leave the data out with `tbl: null`,
    then give a table each time it runs with `yaml_interrogate(..., set_tbl=...)`. This way, a set of
    checks written once can be run on, say, each quarter's data. [Learn
    more](../yaml/yaml-validation-workflows.md).
* Variant
  - See **ablation**.
* Verdict
  - See **ablation**.
* Violation handling
  - What happens when data fails a **contract** inside a **pipeline**, set with the contract's
     `on_violation=`. With `"warn"` (the default), Python shows a warning; with `"raise"`, an error
    stops the run; and with `"log"`, a message is written to the `pointblank.contract` logger. [Learn
    more](../contracts-and-pipelines/contracts.md).
* Warning, error, and critical
  - The three **threshold** levels, from least to most serious. The names are only labels, so what
    each one means is up to you. For example, you might send a note to your team at the warning
    level and stop a data pipeline at the critical level. The **validation report** shows which
    levels each step reached in its W, E, and C columns. [Learn
    more](../validation-plan/thresholds.md).
* WKT and WKB
  - The two standard ways of writing a geometry: WKT (well-known text) as text, such as
     `POINT (-79.38 43.65)`, and WKB (well-known binary) as bytes. A **geospatial check** reads a
    binary column as WKB, and a text column as WKT with `format="wkt"`. Previews, reports, and
    extracts show geometries as WKT. [Learn more](../advanced-validation/geospatial-data.md#checking-geometries).
* YAML workflow
  - A validation written in a YAML file instead of Python code. The file lists the data to use, the
     **validation steps**, the **thresholds**, and other settings. This makes validations easy to
    store in version control and share with people who don't write Python. You run one with
     [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate) or with `pb run` on the command line, and you can convert one to Python
    with [yaml\_to\_python()](../../reference/yaml_to_python.md#pointblank.yaml_to_python). See also **validation template**, **`python:` block**, and **composed
    configuration**. [Learn
    more](../yaml/yaml-validation-workflows.md).

:::
