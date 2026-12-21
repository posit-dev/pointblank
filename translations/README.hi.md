<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="बिंदुओं की एक ग्रिड के ऊपर Pointblank का लोगो उभरता है, और एक लाल स्कैन रेखा ग्रिड पर से गुज़रती है, पास होने वाले बिंदुओं को हरा कर देती है और फ़ेल होने वालों को लाल छोड़ देती है। नीचे: «Data validation for Python, with reports everyone can read», फिर 75 वैलिडेशन मेथड, 11 डेटा बैकएंड, 40 रिपोर्ट भाषाएँ और 100 देशों का टेस्ट डेटा, और फिर pip install pointblank।">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python संस्करण"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="डाउनलोड"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT लाइसेंस"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="कवरेज"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>दस्तावेज़</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">उपयोगकर्ता गाइड</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API संदर्भ</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">डेमो</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">पुस्तक</a>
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
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** Python के लिए एक डेटा वैलिडेशन लाइब्रेरी है। आप वैलिडेशन चरणों की एक योजना में बताते हैं कि आपका डेटा कैसा होना चाहिए, Pointblank हर मान को उस योजना के अनुसार जाँचता है, और नतीजे **एक ऐसी रिपोर्ट के रूप में आते हैं जिसे हर कोई पढ़ सकता है**: जिन्होंने जाँचें लिखीं, जो डेटा के ज़िम्मेदार हैं, और जिन्हें बस यह जानना है कि डेटा इस्तेमाल करने लायक है या नहीं।

यही योजना Polars और Pandas, PySpark, और DuckDB, PostgreSQL, Snowflake, BigQuery तथा अन्य डेटाबेस की टेबलों के साथ काम करती है, जहाँ जाँचें डेटाबेस के अंदर ही चलती हैं। और वहाँ से यह जितनी दूर आपको चाहिए उतनी दूर तक जाती है: थ्रेशोल्ड और अलर्ट, पाइपलाइनों के लिए YAML और कमांड लाइन, टेबल तुलना, डेटा कॉन्ट्रैक्ट, 100 देशों का टेस्ट डेटा, ट्रेनिंग डेटा की जाँचें, और LLM द्वारा तैयार की गई योजनाएँ।

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="small_table का तीन पैनलों में वैलिडेशन। बाईं ओर योजना: pb.Validate(small_table, thresholds=(1, 3, 5)) सात चरणों और .interrogate() के साथ। बीच में टेबल की 13 पंक्तियाँ, जहाँ हर चरण अपने कॉलम को हाइलाइट करता है और फ़ेल होने वाले मानों को लाल रंग से चिह्नित करता है, और एक डैश वाली रूपरेखा उन दो पंक्तियों को दिखाती है जो अलग नहीं हैं। दाईं ओर रिपोर्ट हर चरण के लिए एक पंक्ति से भरती जाती है: c पर col_vals_le 13 में से 8 के लिए फ़ेल होता है और critical है, a पर col_vals_ge 4 के लिए फ़ेल होता है और error है, col_vals_not_null और rows_distinct हर एक 2 के लिए फ़ेल होते हैं और warning हैं, और बाकी तीन पास होते हैं।">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** Pointblank के साथ डेटा वैलिडेशन पर एक मुफ़्त पुस्तक (अंग्रेज़ी में) है, जो अभी लिखी जा रही है। इसमें शुरुआती कदमों से लेकर उन्नत वैलिडेशन पैटर्न और AI की मदद वाले वर्कफ़्लो तक सब कुछ शामिल है।

## इंस्टॉलेशन

```bash
pip install pointblank
```

या, conda-forge से:

```bash
conda install conda-forge::pointblank
```

Pointblank को Python 3.10 या उसके बाद का संस्करण और साथ काम करने के लिए एक DataFrame लाइब्रेरी चाहिए। extras एक DataFrame लाइब्रेरी, या किसी डेटाबेस का बैकएंड जोड़ते हैं:

```bash
pip install "pointblank[pl]"         # Polars के साथ
pip install "pointblank[pd]"         # Pandas के साथ
pip install "pointblank[duckdb]"     # DuckDB (और इसी तरह postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks और pyspark)
```

अन्य extras सुविधाएँ चालू करते हैं: `generate` (LLM द्वारा तैयार योजनाएँ), `mcp` (MCP सर्वर), `otel` (OpenTelemetry), `geo` (भू-स्थानिक जाँचें), `cdisc` (क्लिनिकल डेटा मानक) और `hydra` (संयोजित YAML कॉन्फ़िगरेशन)। पूरी सूची [इंस्टॉलेशन गाइड](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) में है।

## त्वरित शुरुआत

यह ऊपर के चित्र वाला वैलिडेशन है। हर चरण टेबल की एक बात जाँचता है, और थ्रेशोल्ड तय करते हैं कि कितने फ़ेल होने वाले मानों से 'warning', 'error' और 'critical' बनते हैं। `lang="hi"` के साथ रिपोर्ट हिन्दी में आती है:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="hi")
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

नोटबुक में `validation` रिपोर्ट दिखाता है (अन्य जगहों पर, `validation.get_tabular_report().show("browser")` उसे ब्राउज़र में खोलता है):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.hi.png" width="100%" alt="त्वरित शुरुआत के लिए Pointblank की वैलिडेशन रिपोर्ट, हिन्दी में। सात चरणों में से हर एक की पंक्ति में चरण का मेथड और कॉलम, जिन मानों से तुलना होती है, उसकी 13 टेस्ट इकाइयाँ, और पास तथा फ़ेल होने वालों की संख्या और अनुपात, पार किए गए warning, error और critical थ्रेशोल्ड के लिए भरे हुए गोले, और फ़ेल होने वाली पंक्तियाँ डाउनलोड करने के लिए एक CSV बटन दिखता है। हर पंक्ति के बाईं ओर एक रंगीन पट्टी उसकी स्थिति बताती है: पास होने वाले तीन के लिए हरी, critical col_vals_le चरण के लिए लाल, col_vals_ge की error के लिए पीली और दो warning के लिए धूसर।">
</p>

रिपोर्ट का हर नतीजा कोड में भी उपलब्ध है:

```python
validation.get_step_report(i=2)                  # चरण 2 में फ़ेल होने वाली पंक्तियाँ, संदर्भ सहित
validation.get_data_extracts(i=2, frame=True)    # वही पंक्तियाँ, DataFrame के रूप में
validation.get_sundered_data(type="pass")        # हर चरण में पास होने वाली पंक्तियाँ
validation.all_passed()                          # False
```

[Pointblank के साथ शुरुआत करें →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## हर तरह की जाँच के लिए एक मेथड

Pointblank में 75 वैलिडेशन मेथड हैं, तुलनाओं और पैटर्न से लेकर एग्रीगेट, डेटा की ताज़गी, आउटलायर, ज्यामिति, और मॉडल को ट्रेन करने वाले टेक्स्ट की गुणवत्ता तक। हर मेथड एक साथ कई कॉलम जाँच सकता है, पंक्तियों के हर समूह के लिए अलग से चल सकता है, या टेबल की रूपांतरित प्रति को जाँच सकता है।

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="सभी 75 वैलिडेशन मेथड नौ रंगीन समूहों में: तुलनाएँ (8, जैसे col_vals_gt और col_vals_between), सेट और पैटर्न (6, जैसे col_vals_in_set और col_vals_regex), लुप्त मान (9), रुझान और आउटलायर (4), पंक्तियाँ और टेबल (9, जैसे rows_distinct, col_schema_match और tbl_match), कस्टम और AI (5, जैसे col_vals_expr, col_vals_sql और prompt), एग्रीगेट (15, col_sum, col_avg और col_sd परिवार), टेक्स्ट और ML (8, जैसे col_vals_text_quality और col_vals_no_pii) और भू-स्थानिक (11)।">
  </picture>
</p>

यह एक गेम के अंदर की खरीदारी वाली टेबल के लिए योजना है। इसके थ्रेशोल्ड फ़ेल होने वाले मानों के अनुपात हैं (1%, 5% और 10%), और एक एक्शन हर उस चरण की सूचना देता है जो warning ट्रिगर करता है:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # हर मेल खाते कॉलम के लिए एक चरण
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # हर आइटम प्रकार के लिए एक चरण
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # कोई भी Polars एक्सप्रेशन
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

एक्शन कोई भी फ़ंक्शन हो सकता है, और `FinalActions` पूरे वैलिडेशन के ख़त्म होने पर एक चलाता है: `pb.send_slack_notification()` नतीजों को Slack पर पोस्ट करता है, और `pb.emit_otel()` उन्हें OpenTelemetry के ज़रिए Grafana, Datadog और अन्य मॉनिटरिंग टूल को भेजता है।

[वैलिडेशन मेथड →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [थ्रेशोल्ड →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [एक्शन →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## कोई भी टेबल, और हर तरह का नतीजा

योजना इस बात पर निर्भर नहीं करती कि डेटा कहाँ है। `Validate()` को एक DataFrame, एक फ़ाइल या फ़ाइल पैटर्न, या किसी डेटाबेस की टेबल दें, और जाँचें [Narwhals](https://github.com/narwhals-dev/narwhals) और [Ibis](https://github.com/ibis-project/ibis) के ज़रिए वहीं चलती हैं जहाँ डेटा है। फिर नतीजे उस रूप में पाएँ जिसकी अगले चरण को ज़रूरत है।

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="तेरह तरह का डेटा एक ही योजना pb.Validate(data) में आता है: Polars, Pandas और PySpark DataFrame, CSV और Parquet फ़ाइलें, और DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery और Databricks की टेबलें। उससे नौ तरह के नतीजे निकलते हैं: वैलिडेशन रिपोर्ट, हर चरण की रिपोर्ट, फ़ेल होने वाली पंक्तियाँ, पास और फ़ेल पंक्तियों में बँटा डेटा, गुणवत्ता के हर आयाम के स्कोर, JSON नतीजे, एक डेटा कार्ड, Slack या OpenTelemetry अलर्ट, और CI के लिए पास या फ़ेल।">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # एक CSV या Parquet फ़ाइल, या फ़ाइल पैटर्न
pb.Validate("duckdb:///warehouse.ddb::orders")   # किसी डेटाबेस की टेबल
pb.Validate(spark.table("orders"))               # एक PySpark DataFrame
```

रिपोर्टें 40 भाषाओं में उपलब्ध हैं (`lang="hi"`, `lang="ja"`, ...), और एक वैलिडेशन टेबल को पूर्णता और वैधता जैसे गुणवत्ता आयामों पर स्कोर कर सकता है, अपने नतीजों की तुलना पिछले रनों से कर सकता है, या डेटासेट का वर्णन एक डेटा कार्ड में कर सकता है।

[वैलिडेशन रिपोर्ट →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [चरण रिपोर्ट →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [गुणवत्ता स्कोर →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## दो टेबलों के बीच क्या बदला, यह पता करें

`pb.compare()` एक की (key) के आधार पर दो टेबलों की पंक्तियों का मिलान करता है और गायब, अतिरिक्त और बदली हुई पंक्तियाँ ढूँढता है, अलग मानों तक। यह वह जाँच है जो पाइपलाइन को रीफ़ैक्टर करने, टेबल को माइग्रेट करने या नया एक्सट्रैक्ट मिलने के बाद चलानी चाहिए।

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="ऑर्डर की दो टेबलों पर pb.compare(source, target, keys='order_id')। पंक्तियाँ order_id से मिलाई गई हैं: ऑर्डर 1001, 1004 और 1005 मेल खाते हैं, ऑर्डर 1002 की राशि 40.50 से 45.50 हो गई, ऑर्डर 1003 टार्गेट में गायब है और ऑर्डर 1006 अतिरिक्त है। फ़ैसले वाला कार्ड DIFFERENT दिखाता है, 6 में से 3 पंक्तियाँ फ़ेल, 3 मेल खाती, 1 बदली, 1 गायब और 1 अतिरिक्त, और «1 of the 12 compared values differs»।">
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

तुलनाएँ टॉलरेंस, नाम बदले कॉलम, और मेमोरी से बड़ी टेबलों को संभालती हैं। यही तुलना एक वैलिडेशन चरण भी है (`tbl_match()`, और मेल खाने चाहिए ऐसे योग के लिए `tbl_reconcile()`), और `pb compare` इसे शेल में चलाता है।

[टेबलों की तुलना →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [बड़ी फ़ाइलें →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML और कमांड लाइन

एक योजना उस कोड के बगल में एक YAML फ़ाइल में रह सकती है जिसकी वह रक्षा करती है। यह फिर से त्वरित शुरुआत की योजना है:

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

`pb.yaml_interrogate("validation.yaml")` इसे Python से चलाता है, और `pb` कमांड इसे शेल या CI जॉब से चलाता है, जहाँ एग्ज़िट कोड बिल्ड को फ़ेल कर देता है:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="pb कमांड के साथ एक टर्मिनल सत्र: एक टेबल का पूर्वावलोकन, उसका स्कैन, उसके लुप्त मानों की रिपोर्ट, और वैलिडेशन चलाना।">
</div>

`pb` कमांड टेबलों का पूर्वावलोकन (`pb preview`) भी करता है, उनकी प्रोफ़ाइल बनाता है (`pb scan`), उनके लुप्त मानों का नक्शा बनाता है (`pb missing`), एक बार की जाँचें चलाता है (`pb validate data.csv --check rows-distinct`), टेबलों की तुलना करता है (`pb compare`) और कई रनों पर रिपोर्ट देता है (`pb report`)। साझा जाँचों को [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html) से हिस्सों को जोड़कर बनाया जा सकता है।

<details>
<summary>और टर्मिनल रिकॉर्डिंग</summary>

<br>

**CLI के साथ शुरुआत**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="pb कमांड के साथ शुरुआत।">

**डेटा की खोज**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="pb preview, pb scan और pb missing से डेटा की खोज।">

**डेटा का वैलिडेशन**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="pb validate से वैलिडेशन चलाना।">

**Polars का उपयोग**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="pb pl से Polars एक्सप्रेशन चलाना।">

**CI/CD वर्कफ़्लो**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="CI जॉब में pb के एग्ज़िट कोड का उपयोग।">

</details>

[YAML वर्कफ़्लो →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [`pb` CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## LLM के साथ वैलिडेशन

पता नहीं किसी टेबल के साथ कहाँ से शुरू करें? `DraftValidation` टेबल का सारांश (टेबल ख़ुद नहीं) एक LLM को भेजता है और एक योजना वापस पाता है जिसे आप जैसी है वैसी चला सकते हैं, या बदल सकते हैं:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (और शेल में `pb edit`) सामान्य भाषा में दिए गए निर्देश से मौजूदा योजना को संशोधित करता है, और वैलिडेशन मेथड `prompt()` हर पंक्ति को ऐसे नियम के अनुसार जाँचता है जिसे कोड में लिखना कठिन है: उदाहरण के लिए, «समीक्षा की रेटिंग उसके टेक्स्ट से मेल खाती है»। [MCP सर्वर](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html) के साथ, VS Code या Positron में एक AI सहायक आपके लिए डेटा का वैलिडेशन कर सकता है।

[योजनाएँ तैयार करना →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [वैलिडेशन एडिटर →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## मॉडल ट्रेन करने के लिए डेटा

एक मॉडल अपने ट्रेनिंग डेटा की हर चीज़ से सीखता है: घिसा-पिटा टेक्स्ट, डुप्लिकेट, और टेस्ट सेट की कोई भी पंक्ति जो उसमें आ गई हो। Pointblank की ट्रेनिंग डेटा जाँचें सामान्य वैलिडेशन चरण हैं, जिनकी रिपोर्ट, थ्रेशोल्ड और एक्शन बाकी चरणों जैसे ही हैं:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # हर पंक्ति में एक दस्तावेज़

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # Gopher मॉडलों के गुणवत्ता फ़िल्टर
    .rows_near_distinct("text")      # लगभग एक जैसे दस्तावेज़
    .col_vals_no_pii("text")         # ईमेल पते, फ़ोन और कार्ड नंबर
    .interrogate()
)

# पास होने वाले दस्तावेज़, लगभग-डुप्लिकेट के हर समूह की एक प्रति के साथ
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` टेस्ट सेट की उन पंक्तियों को ढूँढता है जो ट्रेनिंग सेट में भी हैं, और उन लेबल और वितरणों को जो स्प्लिट के बीच अलग हैं। `Ablation` मॉडल को उन पंक्तियों के बिना ट्रेन करके पता लगाता है कि किसी चरण में फ़ेल होने वाली पंक्तियाँ सच में मॉडल को नुकसान पहुँचाती हैं या नहीं, और एक डेटा कार्ड (`to_data_card()`) वैलिडेशन को सबूत के रूप में लेकर डेटासेट का वर्णन करता है।

[टेक्स्ट जाँचें →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG जाँचें →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [स्प्लिट की जाँच →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [डेटा एब्लेशन →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## यथार्थवादी टेस्ट डेटा

`generate_dataset()` एक स्कीमा से सिंथेटिक डेटा बनाता है, प्रोडक्शन डेटा के बिना पाइपलाइनों के लिए और उन टेस्ट के लिए जिन्हें अपना डेटा चाहिए। इसके 54 प्रीसेट नाम, पते, ईमेल, फ़ोन नंबर और बहुत कुछ देते हैं, जो एक पंक्ति के भीतर आपस में संगत होते हैं, 100 देशों में से किसी के लिए भी या उनके मिश्रण के लिए:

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

एक pytest फ़िक्स्चर हर टेस्ट को अपना दोहराने योग्य डेटा देता है, और `check_synthetic()` मापता है कि सिंथेटिक डेटा असली टेबल की जगह कितनी अच्छी तरह ले सकता है।

[टेस्ट डेटा बनाना →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [pytest फ़िक्स्चर →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## कॉन्ट्रैक्ट और पाइपलाइन

एक डेटा कॉन्ट्रैक्ट किसी टेबल के स्कीमा और नियमों को एक पोर्टेबल ऑब्जेक्ट में इकट्ठा करता है, जिसे YAML में लिखा जा सकता है, वर्शन कंट्रोल में रखा जा सकता है, और जहाँ भी टेबल कोई सीमा पार करे वहाँ लागू किया जा सकता है:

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

कॉन्ट्रैक्ट JSON Schema, Frictionless, dbt और ODCS से इंपोर्ट किए जा सकते हैं। एक `Pipeline` किसी ट्रांसफ़ॉर्मेशन के इनपुट पर एक कॉन्ट्रैक्ट और उसके आउटपुट पर दूसरा लागू करती है, और एक `Standard` किसी डायरेक्टरी या डेटाबेस की हर टेबल पर वही नियम लागू करता है।

[डेटा कॉन्ट्रैक्ट →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [पाइपलाइन →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [डेटा मानक →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## और भी बहुत कुछ

| | |
| --- | --- |
| **डेटा निरीक्षण** | `preview()`, `col_summary_tbl()` और `missing_vals_tbl()` वैलिडेशन से पहले टेबल दिखाते हैं, और `DataScan` उसकी प्रोफ़ाइल बनाता है और संस्करणों के बीच ड्रिफ़्ट पकड़ता है ([गाइड](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **सेगमेंट** | हर क्षेत्र, महीने या पंक्तियों के किसी अन्य समूह के लिए चरण को अलग से चलाना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **कोड किए गए लुप्त मान** | `MissingSpec` के साथ `-99` या `"refused"` जैसे कोड को कारण के अनुसार लुप्त मानना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **नेस्टेड डेटा** | struct कॉलम के फ़ील्ड और लिस्ट की लंबाई और तत्वों की जाँच ([गाइड](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **भू-स्थानिक डेटा** | जाँचना कि निर्देशांक और ज्यामितियाँ वैध हैं, किसी क्षेत्र के भीतर हैं, और अपेक्षित CRS में हैं ([गाइड](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **इतिहास और रुझान** | हर रन की तुलना पिछले रनों से करना और अपने सामान्य मानों से हटने वाले मापों को चिह्नित करना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **कई वैलिडेशन** | वैलिडेशनों के एक समूह पर एक साथ, या `pb report` से निर्धारित जॉब की परिणाम फ़ाइलों पर रिपोर्ट देना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **दोबारा उपयोग योग्य योजनाएँ** | योजनाओं के बीच चरण साझा करना, और योजना को Python या YAML में लिखना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **मेटाडेटा इंपोर्ट** | SPSS, Stata, SAS, Frictionless और Define-XML मेटाडेटा को वैलिडेशन में बदलना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **क्लिनिकल डेटा** | SDTM और ADaM डेटासेट को CDISC मानकों के अनुसार जाँचना और सबमिशन के लिए अनुरूपता नियम चलाना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **मॉनिटरिंग** | OpenTelemetry के ज़रिए नतीजे Grafana, Datadog और अन्य टूल को भेजना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | [ccflow](https://github.com/Point72/ccflow) वर्कफ़्लो में वैलिडेशन को मॉडल के रूप में चलाना ([गाइड](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

[उपयोगकर्ता गाइड](https://posit-dev.github.io/pointblank/user-guide/) इन सब को कवर करती है, [डेमो](https://posit-dev.github.io/pointblank/examples/) इन्हें काम करते हुए दिखाते हैं, और [API संदर्भ](https://posit-dev.github.io/pointblank/reference/) हर फ़ंक्शन का दस्तावेज़ है।

## समुदाय से जुड़ें

हम आपसे सुनना चाहेंगे:

- बग रिपोर्ट और फ़ीचर अनुरोधों के लिए [GitHub Issues](https://github.com/posit-dev/pointblank/issues)
- चर्चा और मदद के लिए [Discord](https://discord.com/invite/YH7CybCNCQ)

योगदान करने के कई तरीके हैं। कुछ में कुछ मिनट लगते हैं (टाइपो ठीक करना, दस्तावेज़ सुधारना, किसी फ़ीचर या समस्या के लिए issue खोलना) और कुछ में ज़्यादा समय (सवालों के जवाब देना, या कोड बदलावों वाला PR भेजना)। हर मदद की बहुत सराहना की जाती है! [योगदान दिशानिर्देश](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) बताते हैं कि शुरुआत कैसे करें।

## R के लिए Pointblank

Pointblank का एक R संस्करण भी है, जो 2017 से उपलब्ध है और R समुदाय में व्यापक रूप से उपयोग होता है। यह [rstudio/pointblank](https://github.com/rstudio/pointblank) पर है।

## आचार संहिता

कृपया ध्यान दें कि Pointblank परियोजना एक [योगदानकर्ता आचार संहिता](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) के साथ जारी की गई है। इस परियोजना में भाग लेकर आप इसकी शर्तों का पालन करने के लिए सहमत होते हैं।

## लाइसेंस

Pointblank MIT लाइसेंस के अंतर्गत लाइसेंस प्राप्त है।

© Posit Software, PBC.

## शासन

इस परियोजना का रखरखाव मुख्य रूप से [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social) द्वारा किया जाता है। अन्य लेखक कभी-कभी इनमें से कुछ कार्यों में मदद कर सकते हैं।
