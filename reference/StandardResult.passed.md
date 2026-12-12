# StandardResult.passed

Whether every table passed.

`StandardResult.passed: bool`

This is `True` when every test unit of every applicable step passed in every table's
validation (the test of [`Validate.all_passed()`](Validate.all_passed.md#pointblank.Validate.all_passed)), and
every table could be read. Thresholds don't affect it. Steps that don't apply to a table
don't count, so a table that the standard doesn't apply to at all passes.
