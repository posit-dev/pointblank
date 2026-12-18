<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="يظهر شعار Pointblank فوق شبكة من النقاط، بينما يمر خط مسح أحمر عبرها، فيحوّل النقاط الناجحة إلى اللون الأخضر ويترك النقاط الفاشلة حمراء. وتحته: «Data validation for Python, with reports everyone can read»، ثم 68 طريقة تحقق، و11 واجهة خلفية للبيانات، و40 لغة للتقارير، وبيانات اختبار لـ 100 دولة، ثم pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="إصدارات Python"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="التنزيلات"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="ترخيص MIT"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="التغطية"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>التوثيق</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">دليل المستخدم</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">مرجع API</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">العروض التوضيحية</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">الكتاب</a>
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
  <a href="README.hi.md">हिन्दी</a>
  </sub>
</p>

**Pointblank** مكتبة للتحقق من البيانات في Python. تصف كيف يجب أن تبدو بياناتك في خطة من خطوات التحقق، فيفحص Pointblank كل قيمة وفقًا لتلك الخطة، وتصل النتائج على شكل **تقرير يستطيع الجميع قراءته**: من كتب الفحوصات، ومن هو مسؤول عن البيانات، ومن يحتاج فقط إلى معرفة ما إذا كانت البيانات صالحة للاستخدام.

تعمل الخطة نفسها مع Polars وPandas، ومع PySpark، ومع الجداول في DuckDB وPostgreSQL وSnowflake وBigQuery وقواعد بيانات أخرى، حيث تُنفَّذ الفحوصات داخل قاعدة البيانات نفسها. ومن هناك تمتد إلى أبعد ما تحتاج: العتبات والتنبيهات، وYAML وسطر أوامر لخطوط المعالجة، ومقارنة الجداول، وعقود البيانات، وبيانات اختبار لـ 100 دولة، وفحوصات بيانات التدريب، وخطط يصوغها نموذج لغوي كبير (LLM).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="عملية تحقق من small_table في ثلاث لوحات. على اليسار الخطة: pb.Validate(small_table, thresholds=(1, 3, 5)) مع سبع خطوات و.interrogate(). في الوسط صفوف الجدول الثلاثة عشر، حيث تبرز كل خطوة عمودها وتُعلّم القيم الفاشلة باللون الأحمر، ويشير إطار متقطع إلى الصفين غير المتمايزين. على اليمين يمتلئ التقرير بصف لكل خطوة: col_vals_le على c تفشل في 8 من 13 وهي critical، وcol_vals_ge على a تفشل في 4 وهي error، وcol_vals_not_null وrows_distinct تفشل كل منهما في 2 وهما warning، وتنجح الخطوات الثلاث الأخرى.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** كتاب مجاني (باللغة الإنجليزية) عن التحقق من البيانات باستخدام Pointblank، وهو قيد الكتابة الآن. يغطي كل شيء، من الخطوات الأولى إلى أنماط التحقق المتقدمة وسير العمل بمساعدة الذكاء الاصطناعي.

## التثبيت

```bash
pip install pointblank
```

أو من conda-forge:

```bash
conda install conda-forge::pointblank
```

يحتاج Pointblank إلى Python 3.10 أو أحدث، وإلى مكتبة DataFrame للعمل معها. تضيف الإضافات (extras) واحدة منها، أو الواجهة الخلفية لقاعدة بيانات:

```bash
pip install "pointblank[pl]"         # مع Polars
pip install "pointblank[pd]"         # مع Pandas
pip install "pointblank[duckdb]"     # DuckDB (وبالمثل postgres وmysql وsqlite وmssql
                                     # وsnowflake وbigquery وdatabricks وpyspark)
```

وتُفعّل إضافات أخرى ميزات: `generate` (خطط يصوغها نموذج لغوي كبير)، و`mcp` (خادم MCP)، و`otel` (OpenTelemetry)، و`geo` (الفحوصات الجغرافية المكانية)، و`cdisc` (معايير البيانات السريرية)، و`hydra` (إعدادات YAML المُركّبة). تحتوي [إرشادات التثبيت](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) على القائمة الكاملة.

## البدء السريع

هذا هو التحقق الظاهر في الشكل أعلاه. تفحص كل خطوة جانبًا واحدًا من الجدول، وتحدد العتبات عدد القيم الفاشلة التي تُنتج 'warning' و'error' و'critical'. ومع `lang="ar"` يكون التقرير باللغة العربية:

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5), lang="ar")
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

في دفتر الملاحظات (notebook) يعرض `validation` التقرير (وفي غيره يفتحه `validation.get_tabular_report().show("browser")` في المتصفح):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.ar.png" width="100%" alt="تقرير التحقق من Pointblank للبدء السريع، باللغة العربية ومن اليمين إلى اليسار. يعرض صف لكل خطوة من الخطوات السبع طريقة الخطوة وعمودها، والقيم التي تقارن بها، ووحدات الاختبار الثلاث عشرة، وعدد ونسبة الناجحة والفاشلة منها، ودوائر ممتلئة لعتبات warning وerror وcritical التي تجاوزتها، وزر CSV لتنزيل الصفوف الفاشلة. ويشير شريط ملون بجانب كل صف إلى حالته: أخضر للخطوات الثلاث الناجحة، وأحمر لخطوة col_vals_le الحرجة، وأصفر لخطأ col_vals_ge، ورمادي للتحذيرين.">
</p>

كل نتيجة في التقرير متاحة أيضًا في الشيفرة:

```python
validation.get_step_report(i=2)                  # الصفوف التي تفشل في الخطوة 2، في سياقها
validation.get_data_extracts(i=2, frame=True)    # الصفوف نفسها، على شكل DataFrame
validation.get_sundered_data(type="pass")        # الصفوف التي تنجح في كل الخطوات
validation.all_passed()                          # False
```

[البدء مع Pointblank ←](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## طريقة لكل نوع من الفحوصات

يضم Pointblank ‏68 طريقة تحقق، من المقارنات والأنماط إلى التجميعات، وحداثة البيانات، والقيم الشاذة، والأشكال الهندسية، وجودة النصوص المستخدمة في تدريب نموذج. يمكن لكل طريقة أن تفحص أعمدة كثيرة دفعة واحدة، أو أن تُنفَّذ بشكل منفصل لكل مجموعة من الصفوف، أو أن تفحص نسخة محوّلة من الجدول.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="طرق التحقق الثمانية والستون كلها في تسع مجموعات ملونة: المقارنات (8، مثل col_vals_gt وcol_vals_between)، والمجموعات والأنماط (6، مثل col_vals_in_set وcol_vals_regex)، والقيم المفقودة (9)، والاتجاهات والقيم الشاذة (4)، والصفوف والجداول (9، مثل rows_distinct وcol_schema_match وtbl_match)، والمخصصة والذكاء الاصطناعي (5، مثل col_vals_expr وcol_vals_sql وprompt)، والتجميعات (15، عائلات col_sum وcol_avg وcol_sd)، والنصوص والتعلم الآلي (8، مثل col_vals_text_quality وcol_vals_no_pii)، والجغرافية المكانية (4).">
  </picture>
</p>

إليك خطة لجدول مشتريات داخل لعبة. عتباتها نسب من القيم الفاشلة (1٪ و5٪ و10٪)، ويُبلغ إجراءٌ عن أي خطوة تُطلق تحذيرًا:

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
    .col_vals_not_null(pb.ends_with("_id"))                    # خطوة لكل عمود مطابق
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # خطوة لكل نوع من العناصر
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # أي تعبير من Polars
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

يمكن أن يكون الإجراء أي دالة، وتُنفّذ `FinalActions` إجراءً عند انتهاء التحقق بأكمله: تنشر `pb.send_slack_notification()` النتائج على Slack، وترسلها `pb.emit_otel()` إلى Grafana وDatadog وأدوات مراقبة أخرى عبر OpenTelemetry.

[طرق التحقق ←](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [العتبات ←](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [الإجراءات ←](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## أي جدول، وكل نوع من النتائج

لا تعتمد الخطة على مكان وجود البيانات. مرّر إلى `Validate()` إطار بيانات DataFrame، أو ملفًا أو نمط ملفات، أو جدولًا في قاعدة بيانات، فتُنفَّذ الفحوصات حيث توجد البيانات، عبر [Narwhals](https://github.com/narwhals-dev/narwhals) و[Ibis](https://github.com/ibis-project/ibis). ثم احصل على النتائج بالشكل الذي تحتاجه الخطوة التالية.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="ثلاثة عشر نوعًا من البيانات تتدفق إلى خطة واحدة pb.Validate(data): أُطر بيانات Polars وPandas وPySpark، وملفات CSV وParquet، وجداول في DuckDB وPostgreSQL وMySQL وSQLite وSQL Server وSnowflake وBigQuery وDatabricks. وتخرج منها تسعة أنواع من النتائج: تقرير التحقق، وتقرير لكل خطوة، والصفوف الفاشلة، والبيانات مقسّمة إلى صفوف ناجحة وفاشلة، ودرجات لكل بُعد من أبعاد الجودة، ونتائج JSON، وبطاقة بيانات، وتنبيهات عبر Slack أو OpenTelemetry، ونجاح أو فشل لعملية CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # ملف CSV أو Parquet، أو نمط ملفات
pb.Validate("duckdb:///warehouse.ddb::orders")   # جدول في قاعدة بيانات
pb.Validate(spark.table("orders"))               # إطار بيانات PySpark
```

تتوفر التقارير بـ 40 لغة (`lang="ar"`، `lang="ja"`، ...)، ويمكن للتحقق أن يمنح الجدول درجات على أبعاد الجودة مثل الاكتمال والصلاحية، أو أن يقارن نتائجه بالتشغيلات السابقة، أو أن يصف مجموعة البيانات في بطاقة بيانات.

[تقارير التحقق ←](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [تقارير الخطوات ←](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [درجات الجودة ←](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## اكتشاف ما تغيّر بين جدولين

تُحاذي `pb.compare()` صفوف جدولين وفق مفتاح، وتجد الصفوف المفقودة والزائدة والمتغيّرة، وصولًا إلى القيم المختلفة. إنه الفحص الذي يُجرى بعد إعادة هيكلة خط معالجة، أو ترحيل جدول، أو استلام مستخرج جديد.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') على جدولين للطلبات. الصفوف محاذاة وفق order_id: الطلبات 1001 و1004 و1005 متطابقة، وتغيّر مبلغ الطلب 1002 من 40.50 إلى 45.50، والطلب 1003 مفقود من الهدف، والطلب 1006 زائد. وتعرض بطاقة الحكم DIFFERENT، مع فشل 3 من 6 صفوف، منها 3 متطابقة و1 متغيّر و1 مفقود و1 زائد، و«1 of the 12 compared values differs».">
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

تتعامل المقارنات مع هوامش التسامح، والأعمدة المُعاد تسميتها، والجداول الأكبر من الذاكرة. والمقارنة نفسها خطوة تحقق أيضًا (`tbl_match()`، و`tbl_reconcile()` للمجاميع التي يجب أن تتطابق)، وتُنفّذها `pb compare` في الطرفية.

[مقارنة الجداول ←](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [الملفات الكبيرة ←](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML وسطر الأوامر

يمكن أن تعيش الخطة في ملف YAML بجوار الشيفرة التي تحرسها. إليك البدء السريع مرة أخرى:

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

تُنفّذها `pb.yaml_interrogate("validation.yaml")` من Python، ويُنفّذها الأمر `pb` من الطرفية أو من مهمة CI، حيث يُفشل رمز الخروج عملية البناء:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="جلسة طرفية مع الأمر pb: معاينة جدول، ومسحه، وتقرير عن قيمه المفقودة، وتنفيذ عمليات التحقق.">
</div>

يقوم الأمر `pb` أيضًا بمعاينة الجداول (`pb preview`)، وإنشاء ملفات تعريفها (`pb scan`)، ورسم خريطة قيمها المفقودة (`pb missing`)، وتنفيذ فحوصات منفردة (`pb validate data.csv --check rows-distinct`)، ومقارنة الجداول (`pb compare`)، وإعداد التقارير عن تشغيلات كثيرة (`pb report`). ويمكن تركيب الفحوصات المشتركة من أجزاء باستخدام [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>مزيد من تسجيلات الطرفية</summary>

<br>

**البدء مع CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="البدء مع الأمر pb.">

**استكشاف البيانات**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="استكشاف البيانات باستخدام pb preview وpb scan وpb missing.">

**التحقق من البيانات**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="تنفيذ عمليات التحقق باستخدام pb validate.">

**استخدام Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="تنفيذ تعبيرات Polars باستخدام pb pl.">

**سير عمل CI/CD**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="استخدام رموز الخروج من pb في مهمة CI.">

</details>

[سير عمل YAML ←](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [واجهة `pb` لسطر الأوامر ←](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## التحقق باستخدام نموذج لغوي كبير

لا تعرف من أين تبدأ مع جدول ما؟ ترسل `DraftValidation` ملخصًا للجدول (وليس الجدول نفسه) إلى نموذج لغوي كبير، وتستلم خطة يمكنك تنفيذها كما هي، أو تعديلها:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

تُراجع `EditValidation` (و`pb edit` في الطرفية) خطة قائمة بناءً على تعليمات بلغة عادية، وتفحص طريقة التحقق `prompt()` كل صف وفق قاعدة يصعب كتابتها كشيفرة: «تقييم المراجعة يتوافق مع نصها»، على سبيل المثال. ومع [خادم MCP](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html) يستطيع مساعد ذكاء اصطناعي في VS Code أو Positron التحقق من البيانات نيابةً عنك.

[صياغة الخطط ←](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [محرر التحقق ←](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## بيانات لتدريب النماذج

يتعلم النموذج من كل ما في بيانات تدريبه: النصوص النمطية، والتكرارات، وأي صفوف من مجموعة الاختبار تسللت إليها. فحوصات Pointblank لبيانات التدريب خطوات تحقق عادية، لها التقارير والعتبات والإجراءات نفسها التي لأي خطوة أخرى:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # مستند واحد في كل صف

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # مرشحات الجودة الخاصة بنماذج Gopher
    .rows_near_distinct("text")      # مستندات شبه متطابقة
    .col_vals_no_pii("text")         # عناوين البريد الإلكتروني وأرقام الهواتف والبطاقات
    .interrogate()
)

# المستندات الناجحة، مع نسخة واحدة من كل مجموعة من المستندات شبه المكررة
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

تبحث `check_splits()` عن صفوف في مجموعة الاختبار موجودة أيضًا في مجموعة التدريب، وعن التسميات والتوزيعات التي تختلف بين التقسيمات. وتكتشف `Ablation` ما إذا كانت الصفوف الفاشلة في خطوة ما تضر النموذج فعلًا، بتدريبه من دونها، وتصف بطاقة البيانات (`to_data_card()`) مجموعة البيانات مع التحقق دليلًا.

[فحوصات النصوص ←](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [فحوصات RAG ←](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [فحص التقسيمات ←](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [استئصال البيانات ←](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## بيانات اختبار واقعية

تُنشئ `generate_dataset()` بيانات اصطناعية من مخطط، لخطوط المعالجة التي لا تتوفر لها بيانات إنتاج، وللاختبارات التي تحتاج إلى بياناتها الخاصة. توفر إعداداتها المسبقة الأربعة والخمسون أسماءً وعناوين ورسائل بريد إلكتروني وأرقام هواتف وغيرها، متسقةً داخل الصف الواحد، لأي دولة من 100 دولة أو لمزيج منها:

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

تمنح أداة pytest المساعدة (fixture) كل اختبار بياناته الخاصة القابلة لإعادة الإنتاج، وتقيس `check_synthetic()` مدى قدرة البيانات الاصطناعية على أن تحل محل جدول حقيقي.

[توليد بيانات الاختبار ←](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [أداة pytest المساعدة ←](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## العقود وخطوط المعالجة

يجمع عقد البيانات مخطط الجدول وقواعده في كائن واحد قابل للنقل، يمكن كتابته بصيغة YAML، وحفظه في نظام التحكم بالإصدارات، وفرضه أينما عبر الجدول حدًا ما:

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

يمكن استيراد العقود من JSON Schema وFrictionless وdbt وODCS. ويطبّق `Pipeline` عقدًا على مُدخلات عملية تحويل وعقدًا آخر على مُخرجاتها، ويطبّق `Standard` القواعد نفسها على كل جدول في مجلد أو قاعدة بيانات.

[عقود البيانات ←](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [خطوط المعالجة ←](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [معايير البيانات ←](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## والمزيد

| | |
| --- | --- |
| **فحص البيانات** | تعرض `preview()` و`col_summary_tbl()` و`missing_vals_tbl()` الجدول قبل التحقق منه، وتُنشئ `DataScan` ملف تعريفه وتكتشف الانحراف بين الإصدارات ([الدليل](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **الشرائح** | تنفيذ خطوة بشكل منفصل لكل منطقة أو شهر أو مجموعة أخرى من الصفوف ([الدليل](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **القيم المفقودة المرمّزة** | معاملة رموز مثل `-99` أو `"refused"` كقيم مفقودة، حسب السبب، باستخدام `MissingSpec` ([الدليل](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **البيانات المتداخلة** | فحص حقول أعمدة struct وأطوال القوائم وعناصرها ([الدليل](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **البيانات الجغرافية المكانية** | التحقق من أن الإحداثيات والأشكال الهندسية صالحة، وتقع داخل منطقة، وبنظام الإحداثيات (CRS) المتوقع ([الدليل](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **السجل والاتجاهات** | مقارنة كل تشغيل بالتشغيلات السابقة، والتنبيه إلى المقاييس التي تبتعد عن قيمها المعتادة ([الدليل](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **عمليات تحقق كثيرة** | إعداد تقرير عن مجموعة من عمليات التحقق دفعة واحدة، أو عن ملفات نتائج المهام المجدولة باستخدام `pb report` ([الدليل](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **خطط قابلة لإعادة الاستخدام** | مشاركة الخطوات بين الخطط، وكتابة الخطة بلغة Python أو YAML ([الدليل](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **استيراد البيانات الوصفية** | تحويل البيانات الوصفية من SPSS وStata وSAS وFrictionless وDefine-XML إلى عمليات تحقق ([الدليل](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **البيانات السريرية** | فحص مجموعات بيانات SDTM وADaM وفق معايير CDISC، وتنفيذ قواعد المطابقة الخاصة بالتقديمات التنظيمية ([الدليل](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **المراقبة** | إرسال النتائج إلى Grafana وDatadog وأدوات أخرى عبر OpenTelemetry ([الدليل](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | تنفيذ التحقق كنموذج في سير عمل [ccflow](https://github.com/Point72/ccflow) ([الدليل](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

يغطي [دليل المستخدم](https://posit-dev.github.io/pointblank/user-guide/) كل هذا، وتعرضه [العروض التوضيحية](https://posit-dev.github.io/pointblank/examples/) أثناء العمل، ويوثّق [مرجع API](https://posit-dev.github.io/pointblank/reference/) كل دالة.

## انضم إلى المجتمع

يسعدنا أن نسمع منك:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) للإبلاغ عن الأخطاء وطلب الميزات
- [Discord](https://discord.com/invite/YH7CybCNCQ) للنقاش والمساعدة

هناك طرق كثيرة للمساهمة. بعضها يستغرق بضع دقائق (تصحيح خطأ مطبعي، أو تحسين التوثيق، أو فتح issue لميزة أو مشكلة)، وبعضها يستغرق وقتًا أطول (الإجابة عن الأسئلة، أو إرسال PR بتغييرات في الشيفرة). كل مساعدة موضع تقدير كبير! تشرح [إرشادات المساهمة](https://github.com/posit-dev/pointblank/blob/main/CONTRIBUTING.md) كيفية البدء.

## Pointblank للغة R

توجد أيضًا نسخة من Pointblank للغة R، متاحة منذ عام 2017 ومستخدمة على نطاق واسع في مجتمع R. وهي موجودة في [rstudio/pointblank](https://github.com/rstudio/pointblank).

## مدونة السلوك

يُرجى ملاحظة أن مشروع Pointblank يُنشر مع [مدونة سلوك للمساهمين](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). بالمشاركة في هذا المشروع، فإنك توافق على الالتزام بشروطها.

## الترخيص

يخضع Pointblank لترخيص MIT.

© Posit Software, PBC.

## الحوكمة

تتم صيانة هذا المشروع بشكل أساسي من قِبل [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). وقد يساعد مؤلفون آخرون أحيانًا في بعض هذه المهام.
