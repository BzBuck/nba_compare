"""
Lets you define custom stats as formulas over existing ones, e.g.
"PTS/G / USG Vol/G" for "points per used possession" -- using the EXACT
same stat labels shown in the comparison table (table.STAT_DEFS), not a
separate internal variable-naming scheme. That includes labels with
characters that aren't valid in a bare identifier, like "MIN/G", "TS%",
"+/-", or "MIN Floor (P10)".

This is NOT Python's eval() -- known stat labels are swapped for safe
placeholder identifiers BEFORE parsing (so "MIN/G" is treated as one
atomic value, not read as MIN divided by G), then the substituted
expression is walked as an AST that only allows numbers, those
placeholders, and +, -, *, /, ** (and parentheses, which the parser
handles automatically). No function calls, no attribute access, no
indexing, nothing else. A formula like "__import__('os')" is a syntax the
walker doesn't recognize and rejects, not something it executes.

The one function is games(condition): how many of the span's games pass
the condition, judged on each game's own box score -- games(+/- > 0),
games(PTS/G >= 30 and AST/G >= 10). Inside it a "/G" stat is just that
game's value, conditions use > >= < <= == != with and / or / not, and a
comparison counts as 1 or 0 in arithmetic, so a double-double is
games((PTS/G >= 10) + (TRB/G >= 10) + (AST/G >= 10) >= 2). A game with
a stat the condition needs not recorded (+/- before 1996-97) is left out
of the count rather than failing it, and a span with no game where the
condition can be judged gets a blank, not 0. The count is a number like
any other, so games(+/- > 0) / GP * 100 is the share of games.
Comparisons only mean something inside games(...), so they're rejected
outside it.
"""
from __future__ import annotations
import ast
import math
import operator
import re

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_ALLOWED_COMPARE = {
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}

# The count-of-games function -- see the module docstring.
GAMES_FN = "games"


class FormulaError(ValueError):
    pass


def _value(v):
    """A stat value as the evaluator uses it: NaN (an unrecorded stat in a
    game log) is None, the same as any other missing value."""
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


class _Evaluator:
    """Walks a parsed formula. `labels` maps each placeholder to its stat
    label; `variables` is {label: value} for the span; `game_rows`, when
    given, is labels -> [{label: value} for each game], what games(...)
    counts over."""

    def __init__(self, labels: dict, variables: dict, game_rows=None):
        self.labels = labels
        self.variables = variables
        self.game_rows = game_rows

    def __call__(self, tree):
        return self._eval(tree, self.variables, inside_games=False)

    def _label(self, node: ast.Name) -> str:
        if node.id not in self.labels:
            raise FormulaError(f"Unknown stat name: {node.id}")
        return self.labels[node.id]

    def _eval(self, node, values: dict, inside_games: bool):
        if isinstance(node, ast.Expression):
            return self._eval(node.body, values, inside_games)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise FormulaError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            return _value(values.get(self._label(node)))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = self._eval(node.left, values, inside_games)
            right = self._eval(node.right, values, inside_games)
            if left is None or right is None:
                return None
            # Stat values often arrive as numpy scalars, whose division by zero
            # quietly returns inf/nan instead of raising -- coerce to plain
            # floats so x/0 is blank the same way whatever the value's type.
            try:
                result = _ALLOWED_BINOPS[type(node.op)](float(left), float(right))
            except (ZeroDivisionError, OverflowError):
                return None
            if isinstance(result, complex) or not math.isfinite(result):
                return None
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            val = self._eval(node.operand, values, inside_games)
            return None if val is None else _ALLOWED_UNARY[type(node.op)](val)
        if isinstance(node, (ast.Compare, ast.BoolOp)) or (
                isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
            if not inside_games:
                raise FormulaError(
                    f"Comparisons (> < == and/or/not) only work inside {GAMES_FN}(...), "
                    f"e.g. {GAMES_FN}(+/- > 0)."
                )
            return self._condition(node, values)
        if isinstance(node, ast.Call):
            return self._games(node, inside_games)
        raise FormulaError(f"Unsupported expression near: {ast.dump(node)}")

    def _condition(self, node, values: dict):
        """True / False, or None when a stat it needs isn't recorded --
        three-valued, so "A and B" is still False when A is known False."""
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, values, True)
            for op, comparator in zip(node.ops, node.comparators):
                if type(op) not in _ALLOWED_COMPARE:
                    raise FormulaError("Only > >= < <= == != comparisons are allowed.")
                right = self._eval(comparator, values, True)
                if left is None or right is None:
                    return None
                if not _ALLOWED_COMPARE[type(op)](float(left), float(right)):
                    return False
                left = right
            return True
        if isinstance(node, ast.UnaryOp):  # not
            val = self._eval(node.operand, values, True)
            return None if val is None else not val
        results = [self._eval(v, values, True) for v in node.values]
        known = [bool(r) for r in results if r is not None]
        if isinstance(node.op, ast.And):
            if not all(known):
                return False
            return None if len(known) < len(results) else True
        if any(known):
            return True
        return None if len(known) < len(results) else False

    def _games(self, node: ast.Call, inside_games: bool):
        if not (isinstance(node.func, ast.Name) and node.func.id == GAMES_FN) or node.keywords or len(node.args) != 1:
            raise FormulaError(f"The only function is {GAMES_FN}(condition), e.g. {GAMES_FN}(+/- > 0).")
        if inside_games:
            raise FormulaError(f"{GAMES_FN}(...) can't go inside another {GAMES_FN}(...).")
        cond = node.args[0]
        if any(isinstance(n, ast.Call) for n in ast.walk(cond)):
            raise FormulaError(f"{GAMES_FN}(...) can't go inside another {GAMES_FN}(...).")
        if not _is_condition(cond):
            raise FormulaError(
                f"{GAMES_FN}(...) takes a condition to count games by, e.g. {GAMES_FN}(PTS/G >= 30)."
            )
        if self.game_rows is None:
            raise FormulaError(f"{GAMES_FN}(...) needs each game's stats, which aren't available here.")
        labels = {self._label(n) for n in ast.walk(cond) if isinstance(n, ast.Name)}
        count = judged = 0
        for row in self.game_rows(labels):
            result = self._eval(cond, row, True)
            if result is None:
                continue
            judged += 1
            count += bool(result)
        return count if judged else None


def _is_condition(node) -> bool:
    """Whether node reads as true/false: a comparison, and/or, or not."""
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))


def _tokenize_stat_labels(expr: str, labels) -> tuple[str, dict]:
    """
    Stat labels can contain characters that aren't valid in a bare Python
    identifier -- '/', '%', '+', '-', spaces, parentheses (e.g. "MIN/G",
    "TS%", "+/-", "MIN Floor (P10)"). Swaps every occurrence of a known
    label for a safe placeholder identifier BEFORE handing the expression
    to ast.parse, longest labels first so e.g. "TS% %ile" isn't chopped up
    by a "TS%" match winning first at the same starting position. Returns
    the substituted expression plus a {placeholder: label} dict.
    """
    labels = sorted(labels, key=len, reverse=True)
    if not labels:
        return expr, {}
    pattern = re.compile("|".join(re.escape(label) for label in labels))
    placeholder_labels: dict[str, str] = {}

    def _replace(match: re.Match) -> str:
        placeholder = f"__v{len(placeholder_labels)}__"
        placeholder_labels[placeholder] = match.group(0)
        return placeholder

    return pattern.sub(_replace, expr), placeholder_labels


def _parse(expr: str, labels) -> tuple[ast.Expression, dict]:
    substituted, placeholder_labels = _tokenize_stat_labels(expr, labels)
    try:
        return ast.parse(substituted, mode="eval"), placeholder_labels
    except SyntaxError as e:
        raise FormulaError(f"Invalid formula syntax: {e}")


def referenced_labels(expr: str, labels) -> set[str]:
    """The stat labels (out of `labels`) that expr actually uses, matched the
    same longest-first way safe_eval reads them -- so "TS% %ile" counts as
    that one stat, not as TS%. What league.py uses to work out which stat
    families a custom formula needs computed."""
    _, matched = _tokenize_stat_labels(expr, labels)
    return set(matched.values())


def uses_games(expr: str) -> bool:
    """Whether expr counts games (games(...)), and so needs each game's own
    stats -- see game_rows_for_formula."""
    return re.search(rf"\b{GAMES_FN}\s*\(", expr) is not None


def labels_in_games(expr: str, labels) -> set[str]:
    """The stat labels expr reads inside games(...) -- the ones that must
    have a value for a single game."""
    try:
        tree, placeholder_labels = _parse(expr, labels)
    except FormulaError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == GAMES_FN:
            out |= {placeholder_labels[n.id] for arg in node.args for n in ast.walk(arg)
                    if isinstance(n, ast.Name) and n.id in placeholder_labels}
    return out


def safe_eval(expr: str, variables: dict, game_rows=None):
    """
    Evaluates expr using only the given variables, keyed by stat label
    (e.g. "MIN/G", "TS%", "PTS %ile") exactly as shown in the comparison
    table. Raises FormulaError on anything outside +,-,*,/,**,
    parentheses, numbers, known stat labels and games(condition).

    game_rows: labels -> [{label: value} for each game of the span], what
    games(...) counts over (see game_rows_for_formula). A formula using
    games(...) without it raises FormulaError.
    """
    tree, placeholder_labels = _parse(expr, variables.keys())
    return _Evaluator(placeholder_labels, variables, game_rows)(tree)


def validate_formula(expr: str, sample_variables: dict, game_labels=None) -> str | None:
    """Returns an error message, or None if the formula is valid against a
    sample namespace. game_labels: the stats allowed inside games(...) --
    the ones a single game has a value for -- table.PER_GAME_LABELS by
    default."""
    if not expr or not expr.strip():
        return "Formula is empty."
    if game_labels is None:
        from .table import PER_GAME_LABELS as game_labels
    not_per_game = sorted(labels_in_games(expr, sample_variables.keys()) - set(game_labels))
    if not_per_game:
        return (f"{GAMES_FN}(...) can only use stats a single game has: box score stats like PTS/G, "
                f"+/-, TS%, W -- not {', '.join(not_per_game)}.")
    try:
        safe_eval(expr, sample_variables, lambda labels: [dict.fromkeys(labels, 1.0)])
        return None
    except FormulaError as e:
        return str(e)


def flatten_block_for_formula(block: dict | None, stat_defs: dict) -> dict:
    """
    {label: value} for every stat in stat_defs, evaluated against block --
    the exact labels table.py shows in the comparison table, so a custom
    formula can reference any built-in stat exactly as it's displayed
    there (no separate internal naming scheme to learn, and any stat
    added to STAT_DEFS becomes formula-usable automatically). A getter
    that raises (missing data for this block) contributes None rather
    than failing the whole formula -- same as table.py's build_stat_table.

    stat_defs is deliberately the caller's BUILT-IN stat_defs (e.g.
    table.STAT_DEFS), not a dict that also includes other custom
    formulas -- custom formulas can't reference each other, only
    built-ins, which avoids chaining/self-reference/evaluation-order
    issues entirely.
    """
    if block is None:
        return {}
    variables = {}
    for label, (getter, _fmt, _lower) in stat_defs.items():
        try:
            variables[label] = getter(block)
        except Exception:
            variables[label] = None
    return variables


def game_rows_for_formula(block: dict | None, stat_defs: dict):
    """
    safe_eval's game_rows for a stat block: labels -> each game's
    {label: value}, read off block["game_blocks"] (each game's own box
    score block -- compare.GameBlocks, or league.py's "game_log" family)
    with the same stat_defs getters as the span's own values, so PTS/G in
    a games(...) condition is that game's points. None when the block has
    no per-game blocks, which makes a games(...) formula blank.
    """
    games = (block or {}).get("game_blocks")
    if games is None:
        return None

    def rows(labels) -> list[dict]:
        getters = {label: stat_defs[label][0] for label in labels}
        out = []
        for game in games:
            row = {}
            for label, getter in getters.items():
                try:
                    row[label] = getter(game)
                except Exception:
                    row[label] = None
            out.append(row)
        return out
    return rows
