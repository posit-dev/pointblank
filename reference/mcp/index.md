# MCP Reference

`<span class="mcp-tile mcp-tile-tools">`{=html}`<span class="mcp-tile-label">`{=html}Tools`</span>`{=html}`<span class="mcp-tile-count">`{=html}19`</span>`{=html}`</span>`{=html}
`<span class="mcp-tile mcp-tile-resources">`{=html}`<span class="mcp-tile-label">`{=html}Resources`</span>`{=html}`<span class="mcp-tile-count">`{=html}0`</span>`{=html}`</span>`{=html}
`<span class="mcp-tile mcp-tile-templates">`{=html}`<span class="mcp-tile-label">`{=html}Templates`</span>`{=html}`<span class="mcp-tile-count">`{=html}0`</span>`{=html}`</span>`{=html}
`<span class="mcp-tile mcp-tile-prompts">`{=html}`<span class="mcp-tile-label">`{=html}Prompts`</span>`{=html}`<span class="mcp-tile-count">`{=html}5`</span>`{=html}`</span>`{=html}
`<span class="mcp-tile mcp-tile-instructions">`{=html}`<span class="mcp-tile-label">`{=html}Instructions`</span>`{=html}`<span class="mcp-tile-count">`{=html}✗`</span>`{=html}`</span>`{=html}
`<span class="mcp-tile mcp-tile-completions">`{=html}`<span class="mcp-tile-label">`{=html}Completions`</span>`{=html}`<span class="mcp-tile-count">`{=html}✗`</span>`{=html}`</span>`{=html}

## Data Management

::: {.definition-list}

* [load\_dataframe](load_dataframe.md)
  - Load a DataFrame from a CSV, Excel or Parquet file into the server's context.
* [list\_available\_backends](list_available_backends.md)
  - List available DataFrame backends (pandas, polars) installed in the environment.
* [list\_loaded\_dataframes](list_loaded_dataframes.md)
  - List all DataFrames currently loaded in the server context.
* [delete\_dataframe](delete_dataframe.md)
  - Remove a DataFrame from the server context to free up memory.

:::

## Data Analysis

::: {.definition-list}

* [profile\_dataframe](profile_dataframe.md)
  - Profile a loaded DataFrame using Pointblank's DataScan, returning column-level statistics.

:::

## Validation

::: {.definition-list}

* [list\_active\_validators](list_active_validators.md)
  - List all validators currently active in the server context.
* [delete\_validator](delete_validator.md)
  - Remove a validator from the server context.
* [create\_validator](create_validator.md)
  - Create a Pointblank Validator for a previously loaded DataFrame.
* [add\_validation\_step](add_validation_step.md)
  - Add a validation step to an existing Pointblank Validator.
* [apply\_validation\_template](apply_validation_template.md)
  - Apply a pre-built validation template to a validator.
* [get\_validation\_step\_output](get_validation_step_output.md)
  - Retrieve output for a validation step and save it to a CSV file.
* [interrogate\_validator](interrogate_validator.md)
  - Run validations and return a JSON summary with Python code equivalent.

:::

## Table Visualization

::: {.definition-list}

* [preview\_table](preview_table.md)
  - Display a preview of the DataFrame showing rows from top and bottom.
* [missing\_values\_table](missing_values_table.md)
  - Generate a table showing missing values analysis for the DataFrame.
* [column\_summary\_table](column_summary_table.md)
  - Generate a comprehensive column-level summary of the DataFrame.

:::

## AI & Assistant

::: {.definition-list}

* [draft\_validation\_plan](draft_validation_plan.md)
  - Generate an AI-powered validation plan using Pointblank's DraftValidation class.
* [validation\_assistant](validation_assistant.md)
  - Generate data-aware validation suggestions based on actual column types and statistics.

:::

## Reference & Management

::: {.definition-list}

* [server\_health\_check](server_health_check.md)
  - Get comprehensive server health and status information.
* [get\_pointblank\_api\_reference](get_pointblank_api_reference.md)
  - Get API reference for Pointblank validation methods and common patterns.

:::

## Prompts

::: {.definition-list}

* [prompt\_load\_dataframe](prompt_prompt_load_dataframe.md)
  - Prompt to load a DataFrame from a file into the server's context for validation.
* [prompt\_create\_validator](prompt_prompt_create_validator.md)
  - Prompt to create a Pointblank Validator for a loaded DataFrame.
* [prompt\_add\_validation\_step\_example](prompt_prompt_add_validation_step_example.md)
  - Prompt to add a validation step to a Pointblank Validator.
* [prompt\_get\_validation\_step\_output](prompt_prompt_get_validation_step_output.md)
  - Prompt to get validation output by specifying either a step index or a sundered type.
* [prompt\_interrogate\_validator](prompt_prompt_interrogate_validator.md)
  - Prompt to run validations and generate reports with Python code.

:::
