import ast
import builtins
import inspect
import itertools
import subprocess
import sys
import textwrap
from pathlib import Path

from pointblank._agg import AGGREGATOR_REGISTRY, COMPARATOR_REGISTRY, is_valid_agg

# Go from `.scripts/__file__.py` to `.`, allowing us to import `tests` which lives
# at the root.
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
from tests.test_agg_doctests import _TEST_FUNCTION_REGISTRY

VALIDATE_PYI_PATH = Path("pointblank/validate.pyi")
VALIDATE_PY_PATH = Path("pointblank/validate.py")


def _private_function_stubs(stub: str) -> str:
    """Stub the private functions and the module variables of `validate.py` that other modules import.

    `stubgen` omits these since they aren't in `__all__`. Annotations that use names the stub doesn't
    have are written as `Any`, and a variable is given the type of the class it's an instance of.
    """
    imported_names = {
        alias.name
        for path in Path("pointblank").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ImportFrom) and node.module == "pointblank.validate"
        for alias in node.names
    }
    imported = {name for name in imported_names if name.startswith("_")}

    known = set(dir(builtins))
    for node in ast.parse(stub).body:
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            known |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            known.add(node.name)

    def _annotation(annotation: ast.expr | None) -> ast.expr | None:
        names = (
            {n.id for n in ast.walk(annotation) if isinstance(n, ast.Name)} if annotation else set()
        )
        return annotation if names <= known else ast.Name("Any")

    stubs = []
    for node in ast.parse(VALIDATE_PY_PATH.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in imported_names - known
        ):
            value = node.value
            is_instance = (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in known
            )
            stubs.append(f"{node.targets[0].id}: {value.func.id if is_instance else 'Any'}")
            continue
        if not isinstance(node, ast.FunctionDef) or node.name not in imported - known:
            continue
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                arg.annotation = _annotation(arg.annotation)
        args.defaults = [ast.Constant(...) for _ in args.defaults]
        args.kw_defaults = [d and ast.Constant(...) for d in args.kw_defaults]
        node.returns = _annotation(node.returns)
        node.decorator_list = []
        node.body = [ast.Expr(ast.Constant(...))]
        stubs.append(ast.unparse(node))

    return "\n".join(stubs)


def _extract_body(func) -> str:
    """Extract method body from doctest function using AST parsing.

    Reliably finds the first non-docstring statement and returns the
    remaining function body as source code.
    """
    source = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(source)
    func_def = tree.body[0]
    stmts = func_def.body  # ty: ignore

    # Skip leading docstring if present
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant):
        stmts = stmts[1:]

    if not stmts:
        raise ValueError(f"No body found in {func.__name__}")

    source_lines = source.splitlines()
    first_line = stmts[0].lineno - 1  # ast line numbers are 1-indexed
    last_line = func_def.end_lineno  # inclusive

    return "\n".join(line.strip() for line in source_lines[first_line:last_line])


SIGNATURE = """
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
"""

DOCSTRING = """
        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
"""

CLS = "Validate"

IMPORT_HEADER = """
from pointblank import Actions, Thresholds
from pointblank._utils import _PBUnresolvedColumn
from pointblank.column import Column, ReferenceColumn
from pointblank._baseline import Anomaly, Baseline
from pointblank._typing import Tolerance
"""

# ensure all methods have tests before generating
all_methods = [
    f"col_{agg}_{comp}"
    for agg, comp in itertools.product(AGGREGATOR_REGISTRY.keys(), COMPARATOR_REGISTRY.keys())
]

missing_tests = [m for m in all_methods if m not in _TEST_FUNCTION_REGISTRY]
if missing_tests:
    raise SystemExit(f"Missing doctest entries for: {missing_tests}")

# all method names should be valid aggregator methods; sanity check
invalid = [m for m in all_methods if not is_valid_agg(m)]
if invalid:
    raise SystemExit(f"Invalid agg method names: {invalid}")

# Read the file and remove any previously generated sections
with VALIDATE_PYI_PATH.open() as f:
    content = f.read()

# Remove the GENERATED section if it exists (but keep everything around it)
if "# === GENERATED START ===" in content:
    start = content.rfind("\n", 0, content.find("# === GENERATED START ===")) + 1
    end_marker = "# === GENERATED END ===\n"
    end = content.find(end_marker)
    end = len(content) if end == -1 else end + len(end_marker)
    content = content[:start] + content[end:]
content = content.rstrip()

# Add the private functions ahead of the first class or function
private_stubs = _private_function_stubs(content)
if private_stubs:
    first = next(
        n for n in ast.parse(content).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    )
    lineno = min([first.lineno, *(d.lineno for d in first.decorator_list)]) - 1
    lines = content.splitlines()
    content = "\n".join([*lines[:lineno], private_stubs, *lines[lineno:]])

## Create grid of aggs and comparators
generated = ["    # === GENERATED START ===\n"]
for agg_name, comp_name in itertools.product(
    AGGREGATOR_REGISTRY.keys(), COMPARATOR_REGISTRY.keys()
):
    method = f"col_{agg_name}_{comp_name}"

    # Extract examples from the doctest registry using robust AST parsing
    doctest_fn = _TEST_FUNCTION_REGISTRY[method]
    body: str = _extract_body(doctest_fn)

    # Add >>> to each line in the body so doctest can run it
    body_with_arrows: str = "\n".join(f"\t>>> {line}" for line in body.split("\n"))

    # Build docstring
    meth_body = (
        f'"""Assert the values in a column '
        f"{agg_name.replace('_', ' ')} to a value "
        f"{comp_name.replace('_', ' ')} some `value`.\n"
        f"{DOCSTRING}"
        f"{body_with_arrows}\n"
        f'"""\n'
    )

    # Build the .pyi stub method
    temp = f"    def {method}({SIGNATURE}\t) -> {CLS}:\n        {meth_body}        ...\n\n"

    generated.append(temp)

generated.append("    # === GENERATED END ===\n")

# Add the generated methods at the end of the `Validate` class (which needn't be the last class of
# the module)
validate_cls = next(
    n for n in ast.parse(content).body if isinstance(n, ast.ClassDef) and n.name == "Validate"
)
lines = content.splitlines(keepends=True)
with VALIDATE_PYI_PATH.open("w") as f:
    f.write("".join(lines[: validate_cls.end_lineno]).rstrip("\n") + "\n\n")
    f.write("".join(generated))
    rest = "".join(lines[validate_cls.end_lineno :]).strip("\n")
    if rest:
        f.write("\n\n" + rest)
    f.write("\n")

## Run formatter on the generated file:
subprocess.run(["uv", "run", "ruff", "format", str(VALIDATE_PYI_PATH)])
