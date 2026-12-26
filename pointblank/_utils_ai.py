from __future__ import annotations

import hashlib
import importlib
import json
import logging
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import narwhals as nw

from pointblank._constants import MODEL_PROVIDERS

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
_PDF_EXTS = frozenset({".pdf"})
_SUPPORTED_ATTACHMENT_EXTS = _IMAGE_EXTS | _PDF_EXTS

logger = logging.getLogger(__name__)


# ============================================================================
# LLM Configuration and Chat Interface
# ============================================================================

# All of the AI features' dependencies are in the `generate` extra
_AI_INSTALL_HINT = '`pip install "pointblank[generate]"`'

# The packages each provider needs, besides chatlas (Bedrock goes through `anthropic[bedrock]`)
_PROVIDER_PACKAGES = {
    "anthropic": ["anthropic"],
    "openai": ["openai"],
    "ollama": ["openai"],
    "bedrock": ["anthropic", "boto3"],
    "azure-openai": ["openai"],
    "cohere": ["openai"],
    "databricks": ["openai", "databricks.sdk"],
}

# Provider packages that aren't in the `generate` extra, with the names they're installed by
_PROVIDER_PACKAGES_OUTSIDE_EXTRA = {"databricks.sdk": "databricks-sdk"}

# Cohere's OpenAI-compatible API (its Chat Completions endpoint), used for the `cohere` provider
_COHERE_BASE_URL = "https://api.cohere.ai/compatibility/v1"


# The reply-length limit for the Anthropic and Bedrock providers. chatlas's default is 4096, but on
# current Claude models thinking tokens count toward it, so a plan for a wide table could be cut
# off. The `anthropic` SDK refuses non-streaming requests above about 21,000 tokens.
_ANTHROPIC_MAX_TOKENS = 16000

# Finish reasons that mean the reply was cut off at the output-token limit (chatlas passes on the
# provider's reason, or in recent versions a normalized one)
_TRUNCATED_FINISH_REASONS = frozenset({"max_tokens", "length", "max_output_tokens"})


def _check_ai_package(package: str, needed_for: str) -> None:
    """Raise an `ImportError` with an install hint if a package needed for an AI feature is missing."""
    try:
        importlib.import_module(package)
    except ImportError as e:
        raise ImportError(
            f"The `{package}` package is required {needed_for}. Install Pointblank's AI "
            f"dependencies with {_AI_INSTALL_HINT}."
        ) from e


def _check_provider_packages(provider: str) -> None:
    """Check that the packages a model provider needs are installed."""
    for package in _PROVIDER_PACKAGES.get(provider, []):
        if package not in _PROVIDER_PACKAGES_OUTSIDE_EXTRA:
            _check_ai_package(package, f"to use the `{provider}` provider")
            continue

        name = _PROVIDER_PACKAGES_OUTSIDE_EXTRA[package]
        try:
            importlib.import_module(package)
        except ImportError as e:
            raise ImportError(
                f"The `{name}` package is required to use the `{provider}` provider. Install it "
                f"with `pip install {name}`."
            ) from e


def _http_library(sdk: str) -> str:
    """
    Get the HTTP library a provider SDK is built on: `httpx2` or `httpx`.

    `anthropic` (from 1.0) and `openai` (from 3.0) moved from `httpx` to `httpx2`, and they
    reject (or fail later with) a client from the other library. Their package metadata says
    which one they need.
    """
    from importlib.metadata import PackageNotFoundError, requires

    try:
        requirements = requires(sdk) or []
    except PackageNotFoundError:  # pragma: no cover
        requirements = []

    names = {re.split(r"[\s;<>=!~\[]", r, maxsplit=1)[0].lower() for r in requirements}
    return "httpx2" if "httpx2" in names else "httpx"


def _async_http_client(sdk: str, verify_ssl: bool) -> Any:
    """Create an async HTTP client (with the SSL setting) of the kind that a provider SDK accepts."""
    library = _http_library(sdk)
    _check_ai_package(library, "for SSL configuration")
    return importlib.import_module(library).AsyncClient(verify=verify_ssl)


@dataclass
class _LLMConfig:
    """Configuration for LLM provider.

    Parameters
    ----------
    provider
        LLM provider name (e.g., 'anthropic', 'openai', 'ollama', 'bedrock').
    model
        Model name (e.g., 'claude-opus-4-6', 'gpt-5.6-sol').
    api_key
        API key for the provider. If None, will be read from environment.
    verify_ssl
        Whether to verify SSL certificates when making requests. Defaults to True.
    """

    provider: str
    model: str
    api_key: Optional[str] = None
    verify_ssl: bool = True


_ROW_VALIDATION_SYSTEM_PROMPT = """You are a data validation assistant. Your task is to analyze rows of data and determine if they meet the specified validation criteria.

INSTRUCTIONS:
- Analyze each row in the provided data
- For each row, determine if it meets the validation criteria (True) or not (False)
- Return ONLY a JSON array with validation results
- Each result should have: {"index": <row_index>, "result": <true_or_false>}
- Do not include any explanatory text, only the JSON array
- The row_index should match the "_pb_row_index" field from the input data

EXAMPLE OUTPUT FORMAT:
[
  {"index": 0, "result": true},
  {"index": 1, "result": false},
  {"index": 2, "result": true}
]

If reference attachments (images or PDFs) are provided alongside the data, use them as context when evaluating each row."""


def _create_chat_instance(
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    verify_ssl: bool = True,
    system_prompt: Optional[str] = None,
):
    """
    Create a chatlas chat instance for the specified provider.

    Parameters
    ----------
    provider
        The provider name (e.g., 'anthropic', 'openai', 'ollama', 'bedrock', 'cohere').
    model_name
        The model name for the provider.
    api_key
        Optional API key. If None, will be read from environment.
    verify_ssl
        Whether to verify SSL certificates when making requests. Defaults to True.
    system_prompt
        Optional system prompt to steer the model. If None, a row-validation system prompt is
        used (the default for the AI validation flow). Other flows (e.g., drafting/editing
        validation plans) supply their own prompt.

    Returns
    -------
    Chat instance from chatlas.
    """
    _check_ai_package("chatlas", "for AI validation")

    # Validate provider
    if provider not in MODEL_PROVIDERS:
        raise ValueError(
            f"Provider '{provider}' is not supported. "
            f"Supported providers: {', '.join(MODEL_PROVIDERS)}"
        )

    _check_provider_packages(provider)

    # Use the row-validation system prompt unless a caller supplies its own
    if system_prompt is None:
        system_prompt = _ROW_VALIDATION_SYSTEM_PROMPT

    # Create provider-specific chat instance
    if provider == "anthropic":
        from chatlas import ChatAnthropic

        chat = ChatAnthropic(
            model=model_name,
            api_key=api_key,
            system_prompt=system_prompt,
            max_tokens=_ANTHROPIC_MAX_TOKENS,
            kwargs={"http_client": _async_http_client("anthropic", verify_ssl)},
        )

    elif provider == "openai":
        import os

        import chatlas

        # chatlas always gives the OpenAI client a `base_url`, so the client never reads
        # `OPENAI_BASE_URL` itself. That variable points to an OpenAI-compatible server or gateway,
        # and those have the Chat Completions endpoint but often not the Responses one (which
        # `ChatOpenAI` uses in newer versions of chatlas).
        base_url = os.getenv("OPENAI_BASE_URL")
        base_url_arg: dict[str, Any]
        if base_url:
            chat_class = getattr(chatlas, "ChatOpenAICompletions", chatlas.ChatOpenAI)
            base_url_arg = {"base_url": base_url}
        else:
            chat_class = chatlas.ChatOpenAI
            base_url_arg = {}

        chat = chat_class(
            model=model_name,
            api_key=api_key,
            system_prompt=system_prompt,
            **base_url_arg,
            kwargs={"http_client": _async_http_client("openai", verify_ssl)},
        )

    elif provider == "ollama":  # pragma: no cover
        from chatlas import ChatOllama

        chat = ChatOllama(
            model=model_name,
            system_prompt=system_prompt,
            kwargs={"http_client": _async_http_client("openai", verify_ssl)},
        )

    elif provider == "bedrock":
        from chatlas import ChatBedrockAnthropic

        # ChatBedrockAnthropic creates both a sync and async client internally,
        # so we cannot pass a single http_client instance. Omit it and let
        # the Bedrock client manage its own HTTP stack.
        chat = ChatBedrockAnthropic(
            model=model_name,
            system_prompt=system_prompt,
            max_tokens=_ANTHROPIC_MAX_TOKENS,
        )

    elif provider == "azure-openai":  # pragma: no cover
        import os

        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("OPENAI_API_VERSION")
        if not endpoint:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT environment variable must be set to use "
                "the 'azure-openai' provider."
            )
        if not api_version:
            raise ValueError(
                "OPENAI_API_VERSION environment variable must be set to use "
                "the 'azure-openai' provider (e.g. '2024-06-01')."
            )

        from chatlas import ChatAzureOpenAI

        chat = ChatAzureOpenAI(
            endpoint=endpoint,
            deployment_id=model_name,
            api_version=api_version,
            api_key=api_key,
            system_prompt=system_prompt,
            kwargs={"http_client": _async_http_client("openai", verify_ssl)},
        )

    elif provider == "cohere":
        import os

        import chatlas

        api_key = api_key or os.getenv("CO_API_KEY") or os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError(
                "The CO_API_KEY (or COHERE_API_KEY) environment variable must be set to use the "
                "'cohere' provider."
            )

        # Cohere's compatible API has the Chat Completions endpoint, not the Responses one (which
        # `ChatOpenAI` uses in newer versions of chatlas)
        chat_class = getattr(chatlas, "ChatOpenAICompletions", chatlas.ChatOpenAI)
        chat = chat_class(
            model=model_name,
            api_key=api_key,
            base_url=_COHERE_BASE_URL,
            system_prompt=system_prompt,
            kwargs={"http_client": _async_http_client("openai", verify_ssl)},
        )

    elif provider == "databricks":
        import chatlas

        # pyrefly: ignore[missing-import]  # optional dependency
        from databricks.sdk import WorkspaceClient

        # `ChatDatabricks` makes its own HTTP clients, so certificate checks can't be turned off
        if not verify_ssl:
            raise ValueError(
                "`verify_ssl=False` isn't supported for the 'databricks' provider. To trust a "
                "custom certificate authority, set the `SSL_CERT_FILE` environment variable to "
                "the path of a certificate bundle that includes it."
            )

        # Before chatlas 0.13.2, `ChatDatabricks` fails without an `OPENAI_API_KEY` (unused)
        chatlas_version = tuple(int(part) for part in re.findall(r"\d+", chatlas.__version__)[:3])
        if chatlas_version < (0, 13, 2):
            raise ImportError(
                "The 'databricks' provider needs chatlas 0.13.2 or later (chatlas "
                f"{chatlas.__version__} is installed). Upgrade it with `pip install -U chatlas`."
            )

        # The `databricks-sdk` handles sign-in (`DATABRICKS_HOST` and `DATABRICKS_TOKEN`, a
        # profile in `~/.databrickscfg`, or a notebook's own credentials); an `api_key=` is used
        # as a personal access token
        workspace_client = WorkspaceClient(token=api_key) if api_key else WorkspaceClient()

        chat = chatlas.ChatDatabricks(
            model=model_name,
            system_prompt=system_prompt,
            workspace_client=workspace_client,
        )

    else:
        raise ValueError(f"Unsupported provider: {provider}")

    return chat


def _chat_reply(chat: Any, *content: Any) -> str:
    """
    Send a message to a chatlas chat and return the reply's text.

    Raises a `RuntimeError` if the reply was cut off at the model's output-token limit, since a
    partial plan or a partial JSON array can't be used.
    """
    response = str(chat.chat(*content, stream=False, echo="none"))

    try:
        finish_reason = getattr(chat.get_last_turn(), "finish_reason", None)
    except Exception:
        finish_reason = None

    if finish_reason in _TRUNCATED_FINISH_REASONS:
        raise RuntimeError(
            "The model's reply was cut off at its output-token limit, so it's incomplete and "
            "can't be used. Try again with fewer columns (or a smaller `batch_size=` for "
            "`prompt()`), or with another model."
        )

    return response


def _prepare_attachments(attachments: Optional[List[Any]]) -> List[Any]:
    """
    Coerce a heterogeneous list of attachment specs into chatlas Content objects.

    Accepts:
    - ``str`` or ``pathlib.Path``: auto-converted to ``content_image_*`` or ``content_pdf_*``
      based on extension. URLs (``http://``/``https://``) use the URL variants.
    - Pre-built chatlas ``Content`` objects: passed through untouched.

    Raises ``ValueError`` for unsupported extensions and ``ImportError`` if chatlas
    is not installed.
    """
    if not attachments:
        return []

    if not isinstance(attachments, (list, tuple)):
        raise TypeError(f"attachments must be a list or tuple, got {type(attachments).__name__}")

    _check_ai_package("chatlas", "for attachments support")
    from chatlas import (
        content_image_file,
        content_image_url,
        content_pdf_file,
        content_pdf_url,
    )

    prepared: List[Any] = []
    for item in attachments:
        # If it's a string or path-like, coerce based on extension. Otherwise
        # assume it's an already-built chatlas Content object and pass through.
        if isinstance(item, (str, pathlib.PurePath)):
            path_str = str(item)
            # Strip query string before checking extension for URLs.
            ext = pathlib.PurePosixPath(path_str.split("?", 1)[0]).suffix.lower()
            if ext not in _SUPPORTED_ATTACHMENT_EXTS:
                raise ValueError(
                    f"Unsupported attachment extension {ext!r} for {path_str!r}. "
                    f"Supported extensions: {sorted(_SUPPORTED_ATTACHMENT_EXTS)}"
                )
            is_url = path_str.startswith(("http://", "https://"))
            if ext in _IMAGE_EXTS:
                # content_image_file emits MissingResizeWarning when no resize
                # is given; pass "low" explicitly (its implicit default) to
                # suppress it. content_image_url has no resize parameter.
                # Users wanting higher fidelity should pre-build the Content
                # with their preferred resize and pass it in directly (the
                # pass-through branch below handles that).
                prepared.append(
                    content_image_url(path_str)
                    if is_url
                    else content_image_file(path_str, resize="low")
                )
            else:
                prepared.append(content_pdf_url(path_str) if is_url else content_pdf_file(path_str))
        else:
            prepared.append(item)

    return prepared


# ============================================================================
# Data Batching and Optimization
# ============================================================================


@dataclass
class _BatchConfig:
    """Configuration for AI validation batching.

    Parameters
    ----------
    size
        Batch size for processing rows.
    max_concurrent
        Maximum number of concurrent LLM requests.
    """

    size: int = 1000
    max_concurrent: int = 3


class _DataBatcher:
    """Optimized batching of data for AI validation with row signature memoization."""

    def __init__(
        self,
        data: Any,
        columns: Optional[List[str]] = None,
        config: Optional[_BatchConfig] = None,
    ):
        """
        Initialize the optimized data batcher.

        Parameters
        ----------
        data
            The data frame to batch.
        columns
            Optional list of columns to include in batches. If None, all columns are included.
        config
            Optional batch configuration. If None, default configuration is used.
        """
        self.data = data
        self.columns = columns
        self.config = config or _BatchConfig()
        self._validate_data()

        # Memoization structures
        self.unique_rows_table = None
        self.signature_to_original_indices = {}
        self.reduction_stats = {}

    def _validate_data(self) -> None:
        """Validate that the data is supported."""
        if not hasattr(self.data, "shape"):
            raise ValueError("Data must have a 'shape' attribute")

        # Get data with narwhals for compatibility
        self._nw_data = nw.from_native(self.data)

        if self.columns:
            # Validate that specified columns exist
            available_columns = self._nw_data.columns
            missing_columns = set(self.columns) - set(available_columns)
            if missing_columns:
                raise ValueError(f"Columns not found in data: {missing_columns}")

    def _create_row_signature(self, row_dict: Dict[str, Any]) -> str:
        """
        Create a unique signature for a row based on selected columns.

        Parameters
        ----------
        row_dict
            Dictionary representing a row.

        Returns
        -------
        str
            Unique signature for the row.
        """
        # Create deterministic signature from sorted column values
        signature_data = {k: v for k, v in row_dict.items() if k != "_pb_row_index"}
        signature_str = json.dumps(signature_data, sort_keys=True, default=str)
        return hashlib.md5(signature_str.encode()).hexdigest()

    def _build_unique_rows_table(self) -> Tuple[Any, Dict[str, List[int]]]:
        """
        Build unique rows table and mapping back to original indices.

        Returns
        -------
        Tuple[Any, Dict[str, List[int]]]
            Unique rows table and signature-to-indices mapping.
        """
        nw_data = self._nw_data

        # Select columns if specified
        if self.columns:
            nw_data = nw_data.select(self.columns)

        # Convert to native for easier manipulation
        native_data = nw.to_native(nw_data)

        # Get all rows as dictionaries
        if hasattr(native_data, "to_dicts"):
            # Polars DataFrame
            all_rows = native_data.to_dicts()
        elif hasattr(native_data, "to_dict"):
            # Pandas DataFrame
            all_rows = native_data.to_dict("records")
        else:  # pragma: no cover
            # Fallback: manual conversion
            all_rows = []
            columns = nw_data.columns
            for i in range(len(native_data)):
                row_dict = {}
                for col in columns:
                    row_dict[col] = (
                        native_data[col].iloc[i]
                        if hasattr(native_data[col], "iloc")
                        else native_data[col][i]
                    )
                all_rows.append(row_dict)

        # Build signature mapping
        signature_to_indices = {}
        unique_rows = []
        unique_signatures = set()

        for original_idx, row_dict in enumerate(all_rows):
            signature = self._create_row_signature(row_dict)

            if signature not in signature_to_indices:
                signature_to_indices[signature] = []

            signature_to_indices[signature].append(original_idx)

            # Add to unique rows if not seen before
            if signature not in unique_signatures:
                unique_signatures.add(signature)
                # Add signature tracking for later joining
                row_dict["_pb_signature"] = signature
                unique_rows.append(row_dict)

        # Convert unique rows back to dataframe
        if unique_rows:
            if hasattr(native_data, "with_columns"):  # Polars
                import polars as pl

                # Scan every row for the schema: a column that is null in the first rows
                # would otherwise be typed as null and reject a later value
                unique_df = pl.DataFrame(unique_rows, infer_schema_length=None)
            elif hasattr(native_data, "assign"):  # Pandas
                import pandas as pd

                unique_df = pd.DataFrame(unique_rows)
            else:  # pragma: no cover
                # This is tricky for generic case, but let's try
                unique_df = unique_rows  # Fallback to list of dicts
        else:  # pragma: no cover
            unique_df = native_data.head(0)  # Empty dataframe with same structure

        # Store reduction stats
        original_count = len(all_rows)
        unique_count = len(unique_rows)
        reduction_pct = (1 - unique_count / original_count) * 100 if original_count > 0 else 0

        self.reduction_stats = {
            "original_rows": original_count,
            "unique_rows": unique_count,
            "reduction_percentage": reduction_pct,
        }

        logger.info(
            f"Row signature optimization: {original_count} → {unique_count} rows ({reduction_pct:.1f}% reduction)"
        )

        return unique_df, signature_to_indices

    def create_batches(self) -> Tuple[List[Dict[str, Any]], Dict[str, List[int]]]:
        """
        Create optimized batches using unique row signatures.

        Returns
        -------
        Tuple[List[Dict[str, Any]], Dict[str, List[int]]]
            Batches for unique rows and signature-to-indices mapping.
        """
        # Build unique rows table and signature mapping
        unique_rows_table, signature_to_indices = self._build_unique_rows_table()
        self.unique_rows_table = unique_rows_table
        self.signature_to_original_indices = signature_to_indices

        # Create batches from unique rows table
        if hasattr(unique_rows_table, "shape"):
            total_rows = unique_rows_table.shape[0]
        else:  # pragma: no cover
            total_rows = len(unique_rows_table)

        batches = []
        batch_id = 0

        # Convert to narwhals if needed
        if not hasattr(unique_rows_table, "columns"):  # pragma: no cover
            nw_unique = nw.from_native(unique_rows_table)
        else:
            nw_unique = unique_rows_table

        for start_row in range(0, total_rows, self.config.size):
            end_row = min(start_row + self.config.size, total_rows)

            # Get the batch data
            if hasattr(nw_unique, "__getitem__"):
                batch_data = nw_unique[start_row:end_row]
            else:  # pragma: no cover
                # Fallback for list of dicts
                batch_data = unique_rows_table[start_row:end_row]

            # Convert to JSON-serializable format
            batch_json = self._convert_batch_to_json(batch_data, start_row)

            batches.append(
                {
                    "batch_id": batch_id,
                    "start_row": start_row,
                    "end_row": end_row,
                    "data": batch_json,
                }
            )

            batch_id += 1

        logger.info(f"Created {len(batches)} batches for {total_rows} unique rows")
        return batches, signature_to_indices

    def _convert_batch_to_json(self, batch_data, start_row: int) -> Dict[str, Any]:
        """
        Convert a batch of unique data to JSON format for LLM consumption.
        """
        # Handle different input types
        if isinstance(batch_data, list):
            # List of dictionaries
            rows = []
            columns = list(batch_data[0].keys()) if batch_data else []

            for i, row_dict in enumerate(batch_data):
                # Remove signature column from LLM input but keep for joining
                clean_row = {k: v for k, v in row_dict.items() if k != "_pb_signature"}
                clean_row["_pb_row_index"] = start_row + i
                rows.append(clean_row)

            # Remove signature from columns list
            columns = [col for col in columns if col != "_pb_signature"]

        else:
            # DataFrame-like object
            columns = [col for col in batch_data.columns if col != "_pb_signature"]
            rows = []

            # batch_data is already native format from slicing
            native_batch = batch_data

            # Handle different data frame types
            if hasattr(native_batch, "to_dicts"):
                # Polars DataFrame
                batch_dicts = native_batch.to_dicts()
            elif hasattr(native_batch, "to_dict"):
                # Pandas DataFrame
                batch_dicts = native_batch.to_dict("records")
            else:  # pragma: no cover
                # Fallback: manual conversion
                batch_dicts = []
                for i in range(len(native_batch)):
                    row_dict = {}
                    for col in columns:
                        row_dict[col] = (
                            native_batch[col].iloc[i]
                            if hasattr(native_batch[col], "iloc")
                            else native_batch[col][i]
                        )
                    batch_dicts.append(row_dict)

            # Clean up rows and add indices
            for i, row_dict in enumerate(batch_dicts):
                clean_row = {k: v for k, v in row_dict.items() if k != "_pb_signature"}
                clean_row["_pb_row_index"] = start_row + i
                rows.append(clean_row)

        return {
            "columns": columns,
            "rows": rows,
            "batch_info": {
                "start_row": start_row,
                "num_rows": len(rows),
                "columns_count": len(columns),
            },
        }

    def get_reduction_stats(self) -> Dict[str, Any]:
        """Get statistics about the row reduction optimization."""
        return self.reduction_stats.copy()


# ============================================================================
# Prompt Building
# ============================================================================


class _PromptBuilder:
    """
    Builds user messages for AI validation.

    Works in conjunction with the system prompt set on the chat instance.
    The system prompt contains role definition and general instructions,
    while this class builds user messages with specific validation criteria and data.
    """

    USER_MESSAGE_TEMPLATE = """VALIDATION CRITERIA:
{user_prompt}

DATA TO VALIDATE:
{data_json}"""

    def __init__(self, user_prompt: str):
        """
        Initialize the prompt builder.

        Parameters
        ----------
        user_prompt
            The user's validation prompt describing what to check.
        """
        self.user_prompt = user_prompt

    def build_prompt(self, batch_data: Dict[str, Any]) -> str:
        """
        Build a user message for a data batch.

        Parameters
        ----------
        batch_data
            The batch data dictionary from DataBatcher.

        Returns
        -------
        str
            The user message for the LLM.
        """
        data_json = json.dumps(batch_data, indent=2, default=str)

        return self.USER_MESSAGE_TEMPLATE.format(user_prompt=self.user_prompt, data_json=data_json)


# ============================================================================
# Response Parsing
# ============================================================================


class _UnusableReplyError(ValueError):
    """A model's reply to a batch that gave no results for it (its message quotes the reply)."""


def _reply_snippet(response: str, max_length: int = 80) -> str:
    """The start of a reply, on one line and in quotes, for error messages."""
    text = " ".join(str(response).split())
    if len(text) > max_length:
        text = text[: max_length - 3].rstrip() + "..."
    return f'"{text}"'


class _ValidationResponseParser:
    """Parses AI validation responses."""

    def __init__(self, total_rows: int):
        """
        Initialize the response parser.

        Parameters
        ----------
        total_rows
            Total number of rows being validated.
        """
        self.total_rows = total_rows

        # The error of the latest response that could not be parsed, or `None` if it could
        self.last_parse_error: Optional[Exception] = None

    def parse_response(self, response: str, batch_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Parse an LLM response for a batch.

        Parameters
        ----------
        response
            The raw response from the LLM.
        batch_info
            Information about the batch being processed.

        Returns
        -------
        List[Dict[str, Any]]
            List of parsed results with 'index' and 'result' keys.
        """
        self.last_parse_error = None

        try:
            # Try to extract JSON from the response
            json_response = self._extract_json(response)

            # Validate the structure
            self._validate_response_structure(json_response, batch_info)

            return self._keep_batch_rows(json_response, batch_info)

        except Exception as e:
            from pointblank._interrogation import _first_line

            # The reply goes in the error (it's recorded in the step's note), so that, e.g., a
            # refusal can be told apart from a malformed reply
            self.last_parse_error = _UnusableReplyError(
                f"{_reply_snippet(response)} ({_first_line(e)})"
            )
            self.last_parse_error.__cause__ = e
            logger.error(
                f"Failed to parse response for batch {batch_info.get('batch_id', 'unknown')}: {e}"
            )
            logger.error(f"Raw response: {response}")

            # Return default results (all False) for this batch
            return self._create_default_results(batch_info)

    def _extract_json(self, response: str) -> List[Dict[str, Any]]:
        """Extract JSON from LLM response."""
        # Clean up the response
        response = response.strip()

        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            parsed = None

        # A bare array is the expected reply; anything else (e.g., an object wrapping the array,
        # like {"results": [...]}) is searched for the array below
        if isinstance(parsed, list):
            return parsed

        # The model may wrap the array in prose, a code fence or an object, and that text can
        # itself contain square brackets (e.g., "rows [0-2]") or echoed input rows. Try each '['
        # as the start of a JSON value and keep the first array of result objects.
        decoder = json.JSONDecoder()
        start = response.find("[")
        while start != -1:
            try:
                candidate, _ = decoder.raw_decode(response, start)
            except json.JSONDecodeError:
                candidate = None
            if (
                isinstance(candidate, list)
                and candidate
                and all(
                    isinstance(item, dict) and "index" in item and "result" in item
                    for item in candidate
                )
            ):
                return candidate
            start = response.find("[", start + 1)

        # Nothing usable found; raise the parser's usual error (or return the non-array JSON so
        # that the structure check reports it)
        return json.loads(response)

    def _validate_response_structure(
        self, json_response: List[Dict[str, Any]], batch_info: Dict[str, Any]
    ) -> None:
        """Validate that the response has the correct structure."""
        if not isinstance(json_response, list):
            raise ValueError("Response must be a JSON array")

        expected_rows = batch_info["end_row"] - batch_info["start_row"]
        if len(json_response) != expected_rows:
            logger.warning(
                f"Expected {expected_rows} results, got {len(json_response)} for batch {batch_info.get('batch_id')}"
            )

        for i, result in enumerate(json_response):
            if not isinstance(result, dict):
                raise ValueError(f"Result {i} must be a dictionary")

            if "index" not in result or "result" not in result:
                raise ValueError(f"Result {i} must have 'index' and 'result' keys")

            if not isinstance(result["result"], bool):
                raise ValueError(f"Result {i} 'result' must be a boolean")

    def _keep_batch_rows(
        self, json_response: List[Dict[str, Any]], batch_info: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Keep the results for the batch's own rows.

        A result for another row (e.g., another batch's) would overwrite that row's result when
        the batches are combined, so it's dropped. A reply with no results for the batch's rows
        (e.g., `[]`) is unusable, like one that can't be parsed.
        """
        start, end = batch_info["start_row"], batch_info["end_row"]
        kept = [
            result
            for result in json_response
            if isinstance(result["index"], int)
            and not isinstance(result["index"], bool)
            and start <= result["index"] < end
        ]
        if not kept:
            raise ValueError(f"the reply has no results for rows {start} to {end - 1}")
        if len(kept) < len(json_response):
            logger.warning(
                f"Dropped {len(json_response) - len(kept)} results for rows outside "
                f"{start} to {end - 1} in the reply for batch {batch_info.get('batch_id')}"
            )
        return kept

    def _create_default_results(self, batch_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create default results (all False) for a batch."""
        results = []
        for i in range(batch_info["start_row"], batch_info["end_row"]):
            results.append({"index": i, "result": False})
        return results

    def combine_batch_results(
        self,
        batch_results: List[List[Dict[str, Any]]],
        signature_mapping: Optional[Dict[str, List[int]]] = None,
    ) -> Dict[int, bool]:
        """
        Combine results from multiple batches and project to original rows using signature mapping.

        Parameters
        ----------
        batch_results
            List of batch results from parse_response.
        signature_mapping
            Optional mapping from row signatures to original row indices for memoization.

        Returns
        -------
        Dict[int, bool]
            Dictionary mapping original row index to validation result.
        """
        logger.debug(f"🔀 Combining results from {len(batch_results)} batches")

        if signature_mapping:
            logger.debug(
                f"🎯 Using signature mapping optimization for {len(signature_mapping)} unique signatures"
            )

        # First, collect results from unique rows
        unique_results = {}
        total_processed = 0

        for batch_idx, batch_result in enumerate(batch_results):
            logger.debug(f"   Batch {batch_idx}: {len(batch_result)} results")

            for result in batch_result:
                index = result["index"]
                validation_result = result["result"]
                unique_results[index] = validation_result
                total_processed += 1

                # Log first few results
                if len(unique_results) <= 3 or total_processed <= 3:
                    logger.debug(f"     Unique row {index}: {validation_result}")

        # If no signature mapping, return unique results as-is (fallback to original behavior)
        if not signature_mapping:
            logger.debug("📊 No signature mapping - returning unique results")
            passed_count = sum(1 for v in unique_results.values() if v)
            failed_count = len(unique_results) - passed_count
            logger.debug(f"   - Final count: {passed_count} passed, {failed_count} failed")
            return unique_results

        # Project unique results back to all original rows using signature mapping
        combined_results = {}

        # We need to map from unique row indices back to signatures, then to original indices
        # This requires rebuilding the signatures from the unique rows
        # For now, let's assume the unique_results indices correspond to signature order
        signature_list = list(signature_mapping.keys())

        for unique_idx, validation_result in unique_results.items():
            if unique_idx < len(signature_list):
                signature = signature_list[unique_idx]
                original_indices = signature_mapping[signature]

                logger.debug(
                    f"   Projecting result {validation_result} from unique row {unique_idx} to {len(original_indices)} original rows"
                )

                # Project this result to all original rows with this signature
                for original_idx in original_indices:
                    combined_results[original_idx] = validation_result
            else:  # pragma: no cover
                logger.warning(f"Unique index {unique_idx} out of range for signature mapping")

        logger.debug("📊 Projected results summary:")
        logger.debug(f"   - Unique rows processed: {len(unique_results)}")
        logger.debug(f"   - Original rows mapped: {len(combined_results)}")
        logger.debug(
            f"   - Index range: {min(combined_results.keys()) if combined_results else 'N/A'} to {max(combined_results.keys()) if combined_results else 'N/A'}"
        )

        passed_count = sum(1 for v in combined_results.values() if v)
        failed_count = len(combined_results) - passed_count
        logger.debug(f"   - Final count: {passed_count} passed, {failed_count} failed")

        return combined_results


# ============================================================================
# AI Validation Engine
# ============================================================================


class _AIValidationEngine:
    """Main engine for AI-powered validation using chatlas."""

    def __init__(
        self,
        llm_config: _LLMConfig,
        attachments: Optional[List[Any]] = None,
    ):
        """
        Initialize the AI validation engine.

        Parameters
        ----------
        llm_config
            Configuration for the LLM provider.
        attachments
            Optional list of chatlas ``Content`` objects sent as global context
            alongside every batch's text prompt.
        """
        self.llm_config = llm_config
        self.attachments: List[Any] = list(attachments) if attachments else []
        self.chat = _create_chat_instance(
            provider=llm_config.provider,
            model_name=llm_config.model,
            api_key=llm_config.api_key,
            verify_ssl=llm_config.verify_ssl,
        )

    def _start_fresh_conversation(self) -> None:
        """
        Drop the earlier batches from the chat history.

        A chatlas `Chat` keeps every turn and sends all of them with each new request, so without
        this each batch would carry all the previous batches (and their replies and attachments).
        The system prompt is kept.
        """
        # Before chatlas 0.9.0, `set_turns()` also drops the system prompt (it is the first turn),
        # and that prompt holds the reply-format instructions, so put it back
        system_prompt = self.chat.system_prompt
        self.chat.set_turns([])
        self.chat.system_prompt = system_prompt

    def validate_batches(
        self, batches: List[Dict[str, Any]], prompt_builder: Any, max_concurrent: int = 3
    ) -> List[List[Dict[str, Any]]]:
        """
        Validate multiple batches.

        Parameters
        ----------
        batches
            List of batch dictionaries from DataBatcher.
        prompt_builder
            PromptBuilder instance for generating prompts.
        max_concurrent
            Maximum number of concurrent requests (ignored for now with chatlas).

        Returns
        -------
        List[List[Dict[str, Any]]]
            List of batch results, each containing validation results.
        """

        def validate_batch(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
            try:
                # Debug: Log batch information
                logger.debug(f"🔍 Processing batch {batch['batch_id']}")
                logger.debug(f"   - Rows: {batch['start_row']} to {batch['end_row'] - 1}")
                logger.debug(
                    f"   - Data shape: {batch['data'].shape if hasattr(batch['data'], 'shape') else 'N/A'}"
                )

                # Build the prompt for this batch
                prompt = prompt_builder.build_prompt(batch["data"])

                # Debug: Log the prompt being sent to LLM
                logger.debug(f"📤 LLM Prompt for batch {batch['batch_id']}:")
                logger.debug("--- PROMPT START ---")
                logger.debug(prompt)
                logger.debug("--- PROMPT END ---")

                # Get response from LLM using chatlas (synchronous). Attachments
                # ride along as global context content blocks for every batch.
                self._start_fresh_conversation()
                response = _chat_reply(self.chat, prompt, *self.attachments)

                # Debug: Log the raw LLM response
                logger.debug(f"📥 LLM Response for batch {batch['batch_id']}:")
                logger.debug("--- RESPONSE START ---")
                logger.debug(response)
                logger.debug("--- RESPONSE END ---")

                # Parse the response
                parser = _ValidationResponseParser(total_rows=1000)  # This will be set properly
                results = parser.parse_response(response, batch)

                # A reply that could not be parsed gives all-False results for the batch, which
                # counts as a failed batch below just like a failed request does
                if parser.last_parse_error is not None:
                    errors.append(parser.last_parse_error)
                    return results

                # Debug: Log parsed results  # pragma: no cover
                logger.debug(f"📊 Parsed results for batch {batch['batch_id']}:")
                for i, result in enumerate(results[:5]):  # Show first 5 results
                    logger.debug(f"   Row {result['index']}: {result['result']}")
                if len(results) > 5:
                    logger.debug(f"   ... and {len(results) - 5} more results")

                passed_count = sum(1 for r in results if r["result"])
                failed_count = len(results) - passed_count
                logger.debug(f"   Summary: {passed_count} passed, {failed_count} failed")

                logger.info(f"Successfully validated batch {batch['batch_id']}")
                return results

            except Exception as e:
                logger.error(f"Failed to validate batch {batch['batch_id']}: {e}")
                errors.append(e)
                # Return default results (all False) for failed batches
                default_results = []
                for i in range(batch["start_row"], batch["end_row"]):
                    default_results.append({"index": i, "result": False})
                return default_results

        # Execute all batch validations sequentially (chatlas is synchronous)
        errors: List[Exception] = []
        final_results = []
        for batch in batches:
            result = validate_batch(batch)
            final_results.append(result)

        # If no batch could be validated (e.g., an invalid API key), every row would be reported as
        # failing, so treat the step as one that couldn't be evaluated instead
        if batches and len(errors) == len(batches):
            from pointblank._interrogation import StepEvaluationError, _first_line

            first = errors[0]
            if isinstance(first, _UnusableReplyError):
                detail = f"the first reply couldn't be used: {first}"
            else:
                detail = f"the first failed with {_first_line(first)}"
            raise StepEvaluationError(
                f"None of the {len(batches)} requests to the model gave a usable response "
                f"({detail})."
            ) from first

        if errors:
            logger.warning(
                f"{len(errors)} of {len(batches)} batches could not be validated "
                f"and their rows are reported as failing."
            )

        return final_results

    def validate_single_batch(
        self, batch: Dict[str, Any], prompt_builder: Any
    ) -> List[Dict[str, Any]]:
        """
        Validate a single batch.

        Parameters
        ----------
        batch
            Batch dictionary from DataBatcher.
        prompt_builder
            PromptBuilder instance for generating prompts.

        Returns
        -------
        List[Dict[str, Any]]
            Validation results for the batch.
        """
        try:
            # Build the prompt for this batch
            prompt = prompt_builder.build_prompt(batch["data"])

            # Get response from LLM using chatlas (synchronous). Attachments
            # ride along as global context content blocks for every batch.
            self._start_fresh_conversation()
            response = _chat_reply(self.chat, prompt, *self.attachments)

            # Parse the response
            parser = _ValidationResponseParser(total_rows=1000)  # This will be set properly
            results = parser.parse_response(response, batch)

            logger.info(f"Successfully validated batch {batch['batch_id']}")
            return results

        except Exception as e:
            logger.error(f"Failed to validate batch {batch['batch_id']}: {e}")
            # Return default results (all False) for failed batch
            default_results = []
            for i in range(batch["start_row"], batch["end_row"]):
                default_results.append({"index": i, "result": False})
            return default_results


# ============================================================================
# Validation-plan code helpers (shared by DraftValidation and EditValidation)
# ============================================================================

import ast as _ast
import difflib as _difflib

# Validation method names a generated or edited plan may legitimately call. Used by the
# syntax guardrail to catch hallucinated methods before a plan is handed back to the user.
_KNOWN_PLAN_METHODS = frozenset(
    {
        "col_vals_gt",
        "col_vals_lt",
        "col_vals_eq",
        "col_vals_ne",
        "col_vals_ge",
        "col_vals_le",
        "col_vals_between",
        "col_vals_outside",
        "col_vals_in_set",
        "col_vals_not_in_set",
        "col_vals_increasing",
        "col_vals_decreasing",
        "col_vals_not_outlier",
        "col_vals_within_runs",
        "col_vals_null",
        "col_vals_not_null",
        "col_vals_blank",
        "col_vals_not_blank",
        "col_vals_regex",
        "col_vals_within_spec",
        "col_vals_expr",
        "col_vals_sql",
        "col_exists",
        "col_pct_null",
        "col_schema_match",
        "col_count_match",
        "row_count_match",
        "rows_distinct",
        "rows_complete",
        "data_freshness",
        "tbl_match",
        "tbl_reconcile",
        "conjointly",
        "specially",
        "interrogate",
    }
)


def _extract_code(text: str) -> str:
    """Extract Python source from a model response or fenced code block.

    Strips a single ```python ... ``` (or bare ``` ... ```) fence if present; otherwise returns
    the text unchanged (trimmed).
    """
    stripped = text.strip()
    if "```" not in stripped:
        return stripped

    fence_start = stripped.find("```")
    after = stripped[fence_start + 3 :]
    newline = after.find("\n")
    if newline != -1:
        first_line = after[:newline].strip()
        if first_line.lower() in ("python", "py", ""):
            after = after[newline + 1 :]
    fence_end = after.find("```")
    if fence_end != -1:
        after = after[:fence_end]
    return after.strip()


def _check_syntax(code: str) -> Tuple[bool, str]:
    """Parse `code` and flag unknown validation methods.

    Returns `(ok, message)`. `ok` is False if the code fails to parse or calls a method that
    looks like a validation method but is not in the known set; `message` describes the first
    problem found.
    """
    try:
        tree = _ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    unknown: List[str] = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute):
            name = node.func.attr
            if name.startswith(("col_", "row_", "rows_")) and name not in _KNOWN_PLAN_METHODS:
                unknown.append(name)
    if unknown:
        return False, f"Unknown validation method(s): {', '.join(sorted(set(unknown)))}"

    return True, ""


def _chain_base_is_validate(node: Any) -> bool:
    """Whether an attribute-call chain ultimately starts from a `Validate(...)` call."""
    cur = node
    # Descend through chained method calls (whose receiver is itself a call) to the base call
    while (
        isinstance(cur, _ast.Call)
        and isinstance(cur.func, _ast.Attribute)
        and isinstance(cur.func.value, _ast.Call)
    ):
        cur = cur.func.value
    if isinstance(cur, _ast.Call):
        func = cur.func
        if isinstance(func, _ast.Attribute):
            return func.attr == "Validate"
        if isinstance(func, _ast.Name):
            return func.id == "Validate"
    return False


def _chain_depth(node: Any) -> int:
    depth = 0
    cur = node
    while (
        isinstance(cur, _ast.Call)
        and isinstance(cur.func, _ast.Attribute)
        and isinstance(cur.func.value, _ast.Call)
    ):
        depth += 1
        cur = cur.func.value
    return depth


def _find_chain(code: str) -> List[Any]:
    """Find a plan's `Validate(...)` call and the calls chained on it, in the order they're made.

    Returns an empty list if the code cannot be parsed or contains no `Validate(...)` chain.
    """
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return []

    # Locate the deepest (outermost) Validate(...) method chain in the module
    best: Optional[Tuple[int, Any]] = None
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and _chain_base_is_validate(node):
            depth = _chain_depth(node)
            if best is None or depth > best[0]:
                best = (depth, node)
    if best is None:
        return []

    calls: List[Any] = [best[1]]
    while isinstance(calls[-1].func, _ast.Attribute) and isinstance(
        calls[-1].func.value, _ast.Call
    ):
        calls.append(calls[-1].func.value)
    calls.reverse()
    return calls


def _describe_call(method: str, call: Any) -> Dict[str, Any]:
    """Describe a call as `{"method": str, "text": str, "kwargs": {name: source}}`."""
    rendered = [_ast.unparse(a) for a in call.args]
    kwargs: Dict[str, Any] = {}
    for kw in call.keywords:
        value = _ast.unparse(kw.value)
        if kw.arg is None:
            rendered.append(f"**{value}")
        else:
            kwargs[kw.arg] = value
            rendered.append(f"{kw.arg}={value}")
    return {"method": method, "text": f"{method}({', '.join(rendered)})", "kwargs": kwargs}


def _extract_chain_steps(code: str) -> List[Dict[str, Any]]:
    """Parse a plan's code into an ordered list of step descriptors.

    Each descriptor is `{"method": str, "text": str, "kwargs": {name: source}}`. The terminal
    `.interrogate()` call, if present, is omitted. Returns an empty list if the code cannot be
    parsed or contains no `Validate(...)` chain.
    """
    return [
        _describe_call(call.func.attr, call)
        for call in _find_chain(code)[1:]
        if call.func.attr != "interrogate"
    ]


def _extract_validate_call(code: str) -> Optional[Dict[str, Any]]:
    """Describe the `Validate(...)` call that a plan's steps are chained on (`None` if none)."""
    chain = _find_chain(code)
    return _describe_call("Validate", chain[0]) if chain else None


def _is_same_code(code: str, other: str) -> bool:
    """Whether two plans have the same code, other than its formatting and comments."""
    try:
        return _ast.dump(_ast.parse(code)) == _ast.dump(_ast.parse(other))
    except SyntaxError:
        return code == other


def _diff_plan_steps(
    old_steps: List[Dict[str, Any]], new_steps: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Compute a structured, step-level diff between two parsed plans.

    Returns a list of change records, each `{"action": "add"|"remove"|"modify", "method": str,
    ...}`. For "add"/"modify" the record includes `"new"` (the new step text); for
    "remove"/"modify" it includes `"old"` (the old step text).
    """
    old_texts = [s["text"] for s in old_steps]
    new_texts = [s["text"] for s in new_steps]
    matcher = _difflib.SequenceMatcher(a=old_texts, b=new_texts, autojunk=False)

    changes: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            for k in range(i1, i2):
                changes.append(
                    {"action": "remove", "method": old_steps[k]["method"], "old": old_texts[k]}
                )
        elif tag == "insert":
            for k in range(j1, j2):
                changes.append(
                    {"action": "add", "method": new_steps[k]["method"], "new": new_texts[k]}
                )
        else:  # "replace": pair same-method steps as modifications, leftovers as add/remove
            matches: Dict[int, int] = {}
            for oi in range(i1, i2):
                for nj in range(j1, j2):
                    if (
                        nj not in matches.values()
                        and new_steps[nj]["method"] == old_steps[oi]["method"]
                    ):
                        matches[oi] = nj
                        break
            added = [nj for nj in range(j1, j2) if nj not in matches.values()]
            for oi in range(i1, i2):
                method = old_steps[oi]["method"]
                if oi not in matches:
                    changes.append({"action": "remove", "method": method, "old": old_texts[oi]})
                    continue
                # The steps that were added before this one go first
                while added and added[0] < matches[oi]:
                    nj = added.pop(0)
                    changes.append(
                        {"action": "add", "method": new_steps[nj]["method"], "new": new_texts[nj]}
                    )
                changes.append(
                    {
                        "action": "modify",
                        "method": method,
                        "old": old_texts[oi],
                        "new": new_texts[matches[oi]],
                    }
                )
            for nj in added:
                changes.append(
                    {"action": "add", "method": new_steps[nj]["method"], "new": new_texts[nj]}
                )
    return changes
