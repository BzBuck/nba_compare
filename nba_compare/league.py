"""
League mode: the whole league in one table -- one row per player (or per
player-season), one column per stat -- the way a season stats page shows
it, as opposed to the comparison table's one column per chosen span.

Every row is built from exactly the same stat code as a span in the
comparison table, so every built-in stat, custom formula and preset means
the same thing in both views. What's different is the scale: a season is
~500 players, so instead of building each player's full stat block the way
compare.aggregate_span does, the work is split up.

1. league_rows() fetches every player's games for the chosen seasons in
   ONE team/opponent join (NBADataStore.league_games_with_team_context),
   applies the season qualifiers and game filter to the whole league at
   once, then drops rows under the minimum games / minutes before anything
   expensive is computed for them.

2. family_values() computes one stat FAMILY (table.STAT_FAMILY -- a part
   of the stat block: box score, usage, consistency, Win Shares, ...) for
   every row. Only the families the chosen stats need are ever computed,
   so a table of per-game averages never pays for playoff series logs.

3. Each family has a measured cost (FAMILY_COST_MS). plan() prices the
   families a table needs, and when the total would be slow, holds the
   most expensive ones back until they're asked for -- the table shows
   without them first, rather than a stat added in passing quietly making
   every rerun crawl.

4. Game rows (one per player-game) are the exception to "every row": a
   season is ~26,000 of them, too many to compute every column for. They
   are ranked by one stat first (GameRank) -- a box score one in a single
   vectorized pass -- and only the top few hundred become rows.

5. Stat conditions (StatCondition: PTS/G >= 25, MVP Shares > 0) keep
   only the rows whose own values pass. Only the families the conditions
   read are computed for every row (meet_conditions); every other column
   is computed for the rows left -- so a condition makes a slow table
   faster, not slower. A condition switched to "each game"
   (StatCondition.per_game) instead narrows every row's games, alongside
   the game filter (LeagueQuery.game_conditions, game_condition_mask).

6. build_league_table() assembles the rows' blocks into one numeric
   DataFrame, evaluating custom formulas against them.

One league at a time: every league-wide number here (percentiles, league
averages, standings) is keyed by season within one league's store.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from typing import Callable

import pandas as pd

from .data import NBADataStore
from .compare import (
    _box_block, _box_blocks_by_game, _compute_usage, _compute_per_100, _compute_team_context, _compute_team_box,
    _compute_consistency, _relative_shooting, _league_averages, _regular_season_seed, bio_blocks,
    _bio_blocks_by_game, game_block_columns,
)
from .filters import GameFilter, apply_filter, player_seasons_passing
from .formulas import referenced_labels, safe_eval, uses_games, game_rows_for_formula
from .models import PlayerSpan, season_str
from .table import STAT_DEFS, STAT_FAMILY, value_sample
from .win_shares import compute_win_shares
from .awards import award_block
from . import percentiles as _percentiles
from . import playoffs as _playoffs

# Milliseconds per row, plus per player-season in the row (a combined
# multi-season row pays the second part once per season it covers), for
# each family -- measured with calibrate() below on NBA 2025 (one season)
# against 2016-2025 combined; rerun it after changing a family's code.
# Rough by nature: the point is telling a 1-second table from a 30-second
# one, not predicting either to the decimal.
FAMILY_COST_MS: dict[str, tuple[float, float]] = {
    "box":               (0.40, 0.00),
    "usage":             (0.65, 0.00),
    "per_100":           (0.85, 0.00),
    "team":              (1.75, 0.02),
    "team_box":          (3.00, 0.05),
    "consistency":       (1.65, 0.01),
    "relative_shooting": (0.55, 0.01),
    "league":            (0.15, 0.00),
    "avg_seed":          (0.10, 0.28),
    "win_shares":        (0.45, 1.15),
    "percentiles":       (0.02, 0.45),
    "depth":             (0.40, 2.80),
    "awards":            (0.55, 0.00),
    "bio":               (0.20, 0.00),
    "game_log":          (0.00, 1.05),
}

# Shown in the stat picker and the slow-table warning.
FAMILY_NAMES = {
    "box": "box score",
    "usage": "usage",
    "per_100": "per 100",
    "team": "team ratings",
    "relative_shooting": "relative shooting",
    "league": "league averages",
    "avg_seed": "avg seed",
    "percentiles": "percentiles",
    "win_shares": "Win Shares",
    "consistency": "consistency",
    "team_box": "team/opp box score",
    "depth": "playoff series",
    "awards": "awards",
    "bio": "age, size & position",
    "game_log": "game counts",
}

# A family costing at least this per row is marked slow in the stat picker:
# about a second for one NBA season, but 7+ for ten seasons split by year.
SLOW_FAMILY_MS = 1.5

# A table estimated to take longer than this holds back its most expensive
# families until they're asked for.
WARN_SECONDS = 5.0


def family_is_slow(family: str) -> bool:
    per_row, per_season = FAMILY_COST_MS[family]
    return per_row + per_season >= SLOW_FAMILY_MS


# What one row of the table is: a player over all the chosen seasons, one
# player-season, (playoffs only) one playoff series a player played in, or
# one game a player played in.
ROW_UNITS = {"player": "Player", "season": "Player-season", "series": "Playoff series", "game": "Player-game"}


CONDITION_OPS = {"≥": operator.ge, ">": operator.gt, "≤": operator.le, "<": operator.lt}


@dataclass(frozen=True)
class StatCondition:
    """Keep a row only when its value of `label` passes `op value` -- PTS/G
    >= 25, MVP Shares > 0. Judged on the row's value exactly as the table
    shows it, so a blank one (not recorded, or under the row minimums)
    never passes. `expr` is the label's formula when it's a custom one.

    per_game: judged on each GAME instead -- PTS/G >= 25 keeps the games
    the player scored 25+ in, and every column of the row is then built
    from just those, like a game filter (LeagueQuery.game_conditions,
    game_condition_mask). Only for stats a single game has a value for
    (per_game_capable)."""
    label: str
    op: str                           # a CONDITION_OPS key
    value: float
    expr: str | None = None
    per_game: bool = False

    def __post_init__(self):
        if self.op not in CONDITION_OPS:
            raise ValueError(f"op must be one of {list(CONDITION_OPS)}, not {self.op!r}")

    def holds(self, value) -> bool:
        return value is not None and not pd.isna(value) and CONDITION_OPS[self.op](value, self.value)

    def __str__(self) -> str:
        return f"{self.label} {self.op} {self.value:g}" + (" (each game)" if self.per_game else "")


# The families a stat may read and still be judged game by game: the box
# score (and formulas over it) is valued for every game in one pass, and
# age, size and position are per-game facts. Anything else -- Win Shares,
# percentiles, awards, series -- only exists over a span of games, or would
# cost a family's per-row price for each of a season's ~26,000 games.
PER_GAME_FAMILIES = {"box", "bio"}

# Judged game by game unless switched: a row's age is an average, so
# "Age >= 35" on the row would keep a ten-year span that merely averages 35,
# games at 31 included. (Height and weight never change -- same either way.)
PER_GAME_BY_DEFAULT = ("Age", "Height", "Weight", "PG%", "SG%", "SF%", "PF%", "C%")


def per_game_capable(label: str, formulas: dict[str, str]) -> bool:
    """Whether `label` (a built-in, or a formula in `formulas`) has a value
    for a single game, and so can be an each-game condition."""
    return families_for([label], formulas) <= PER_GAME_FAMILIES


def split_conditions(
    conditions: tuple[StatCondition, ...],
) -> tuple[tuple[StatCondition, ...], tuple[StatCondition, ...]]:
    """(the each-game conditions, the rest) -- LeagueQuery's
    game_conditions and conditions."""
    return tuple(c for c in conditions if c.per_game), tuple(c for c in conditions if not c.per_game)


def _condition_formulas(conditions) -> dict[str, str]:
    return {c.label: c.expr for c in conditions if c.expr}


@dataclass(frozen=True)
class GameRank:
    """Which games a game table keeps: the `top` best by `label`, out of
    those by a player whose name contains `player` for one of `teams` (any,
    when empty) -- narrowed before the cut, so a search finds a player's
    own best games rather than his share of the league's. Best is highest
    unless `ascending`. `expr` is the label's formula when it's a custom
    one, so editing the formula is a new ranking (and cache key)."""
    label: str
    top: int
    ascending: bool = False
    expr: str | None = None
    player: str = ""
    teams: tuple[str, ...] = ()

    def narrow(self, games: pd.DataFrame) -> pd.DataFrame:
        if self.player:
            games = games[games["PLAYER_NAME"].str.contains(self.player, case=False, na=False, regex=False)]
        if self.teams:
            games = games[games["TEAM_ABBREVIATION"].isin(self.teams)]
        return games


@dataclass(frozen=True)
class LeagueQuery:
    """Everything that decides which rows a league table has. Hashable, so
    the app can cache rows and family values under it."""
    league: str
    seasons: tuple[int, ...]
    season_type: str                  # "regular" or "playoffs"
    unit: str = "player"              # a ROW_UNITS key
    game_filter: GameFilter = GameFilter()
    min_games: int = 0
    min_minutes: float = 0.0          # MIN/G over the row's games
    rank: GameRank | None = None      # game rows: which games become rows
    conditions: tuple[StatCondition, ...] = ()
    # Each-game stat conditions (StatCondition.per_game): narrow every row's
    # games along with the game filter, so -- unlike `conditions` -- they're
    # part of which games a row has, and stay on games_query/unconditioned.
    game_conditions: tuple[StatCondition, ...] = ()

    def __post_init__(self):
        if self.unit not in ROW_UNITS:
            raise ValueError(f"unit must be one of {list(ROW_UNITS)}, not {self.unit!r}")
        if self.unit == "series" and self.season_type != "playoffs":
            raise ValueError("series rows only exist for playoff games")
        if self.rank is not None and self.unit != "game":
            raise ValueError("only game rows are ranked down to a top few")
        if any(not c.per_game for c in self.game_conditions) or any(c.per_game for c in self.conditions):
            raise ValueError("game_conditions are the each-game stat conditions, conditions the rest")

    @property
    def games_query(self) -> "LeagueQuery":
        """This query without its ranking or stat conditions: the same
        candidate games (league_games), whatever they're ranked or
        narrowed by."""
        return replace(self, rank=None, conditions=())

    @property
    def unconditioned(self) -> "LeagueQuery":
        """This query without its stat conditions: the rows meet_conditions
        narrows."""
        return replace(self, conditions=())

    @property
    def narrowed(self) -> bool:
        """Whether the game filter or an each-game stat condition drops games."""
        return self.game_filter.narrows(self.season_type) or bool(self.game_conditions)

    @property
    def whole_seasons(self) -> bool:
        """Whether each row's games are its seasons in full -- not under a
        game filter, and not for a single series. Same rule as aggregate_span:
        percentiles rank whole seasons, so they're blank otherwise, and Win
        Shares and playoff series logs use only the row's own games."""
        return not self.narrowed and self.unit not in ("series", "game")


@dataclass
class LeagueRows:
    query: LeagueQuery
    store: NBADataStore
    groups: dict[tuple, pd.DataFrame]   # row key -> that row's games
    info: pd.DataFrame                  # Player / Season / ... / Champion, indexed by row key
    games_total: int                    # games before the filter, for the caption
    games_kept: int                     # after it -- for game rows, the games that competed for a row
    # Lookups shared by every row's family values, built on first use --
    # e.g. every game's age and position in one pass (_bio_part).
    shared: dict = field(default_factory=dict, compare=False, repr=False)

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def player_seasons(self) -> int:
        return sum(g["SEASON"].nunique() for g in self.groups.values())


_ROW_KEYS = {
    "player": ["PLAYER_ID"],
    "season": ["PLAYER_ID", "SEASON"],
    # SERIES_ID counts a team's series within its postseason (playoffs.season_rounds).
    "series": ["PLAYER_ID", "SEASON", "TEAM_ID", "SERIES_ID"],
    "game": ["PLAYER_ID", "GAME_ID"],
}
# Pos: Basketball-Reference's position for the row's season (PG ... C), or
# for a row over several seasons the career listing ("G-F"). NBA only.
INFO_COLUMNS = {
    "player": ["Player", "Pos", "Team", "Champion"],
    "season": ["Player", "Pos", "Season", "Team", "Champion"],
    "series": ["Player", "Pos", "Season", "Round", "Opp", "Team", "Series", "Champion"],
    "game": ["Player", "Pos", "Date", "Team", "Opp", "Result", "Champion"],
}


def league_games(store: NBADataStore, query: LeagueQuery) -> tuple[pd.DataFrame, int]:
    """(every game in the table's rows, games before the filter): season
    qualifiers (judged on the full regular season, as in
    qualifying_seasons), then the game filter, then the row minimums. For
    game rows that's every candidate game, before GameRank cuts it down."""
    games = store.league_games_with_team_context(list(query.seasons), query.season_type)
    games_total = len(games)
    keys = _ROW_KEYS[query.unit]

    conditions = query.game_filter.season_conditions
    if conditions:
        regular = store._load("regular")
        keep = player_seasons_passing(regular[regular.SEASON.isin(query.seasons)], store, conditions)
        games = games[pd.MultiIndex.from_frame(games[["PLAYER_ID", "SEASON"]]).isin(keep)]
    games = apply_filter(games.reset_index(drop=True), store, query.game_filter, query.season_type)
    if query.game_conditions and not games.empty:
        games = games[game_condition_mask(store, query, games)].reset_index(drop=True)
    if query.unit == "series":
        # A game the team logs can't place in a series has no row to go in.
        games = games.merge(_series_table(store, query.seasons)["games"], on=["GAME_ID", "TEAM_ID"], how="inner")

    if not games.empty:
        grouped = games.groupby(keys)
        size = grouped.size()
        # Over the games with minutes recorded. A row with none (before
        # 1951-52) can't be checked against a minutes floor: it passes only
        # when there isn't one.
        minutes = grouped["MIN_NUM"].mean()
        enough_minutes = (minutes >= query.min_minutes) | (query.min_minutes <= 0)
        passing = size.index[(size >= query.min_games) & enough_minutes]
        games = games[games.set_index(keys).index.isin(passing)]
    return games, games_total


def game_condition_mask(store: NBADataStore, query: LeagueQuery, games: pd.DataFrame) -> list[bool]:
    """For each game (row) of `games`, whether it passes every each-game
    stat condition -- valued exactly as a one-game row of the table would
    be, box score and bio for every game in one pass each. A game with no
    value for a condition's stat (not recorded) fails it."""
    conditions = query.game_conditions
    formulas = _condition_formulas(conditions)
    labels = [c.label for c in conditions]
    # Only the parts the conditions read: building every game's box score
    # is most of the cost, and an age or position condition never reads it.
    reads = set()
    for label in labels:
        refs = referenced_labels(formulas[label], STAT_DEFS) if label in formulas else {label}
        reads |= {STAT_FAMILY[r] for r in refs if r in STAT_FAMILY}
    blocks = _box_blocks_by_game(games) if "box" in reads else [{} for _ in range(len(games))]
    if "bio" in reads:
        for block, bio in zip(blocks, _bio_blocks_by_game(store, games, query.season_type)):
            block.update(bio)
    evaluate = _row_evaluator(labels, formulas, query)
    return [all(c.holds(values[c.label]) for c in conditions) for values in map(evaluate, blocks)]


def league_rows(
    store: NBADataStore, query: LeagueQuery,
    games: tuple[pd.DataFrame, int] | None = None, on_progress: Callable[[float], None] | None = None,
) -> LeagueRows:
    """The rows of a league table and each row's games. `games`:
    league_games(store, query), if already at hand. A game table keeps only
    the games its GameRank picks (top_games); on_progress follows that
    ranking when it needs more than the box score."""
    games, games_total = games if games is not None else league_games(store, query)
    keys = _ROW_KEYS[query.unit]
    series = _series_table(store, query.seasons) if query.unit == "series" else None
    if query.unit == "game":
        if query.rank is None:
            raise ValueError("game rows need a GameRank -- a season is too many games to show every one")
        games, games_kept = top_games(store, query, games, on_progress)
    else:
        games_kept = len(games)

    groups = {(k if isinstance(k, tuple) else (k,)): g for k, g in games.groupby(keys, sort=False)}
    champions = _champion_seasons(store, query.seasons)
    pos_of = _position_labeler(store)
    info = pd.DataFrame(
        [_row_info(key, g, query, champions, series, pos_of) for key, g in groups.items()],
        index=pd.Index(list(groups), tupleize_cols=False),
        columns=INFO_COLUMNS[query.unit],
    )
    return LeagueRows(query, store, groups, info, games_total, games_kept)


def top_games(
    store: NBADataStore, query: LeagueQuery, games: pd.DataFrame,
    on_progress: Callable[[float], None] | None = None,
) -> tuple[pd.DataFrame, int]:
    """
    (the query.rank.top games of `games` (one player's game per row) best
    by query.rank.label, how many games competed). Only games passing
    rank.narrow and the stat conditions compete. Each is valued exactly as
    a one-game row of the table would be: a box score stat -- or a formula
    over them -- for every game in one pass (_box_blocks_by_game); one
    needing another family pays that family per game, the way rank_seconds
    prices it. A game with no value for the stat can't rank, so it's left out.
    """
    rank = query.rank
    games = quick_filtered_games(query, games)
    if games.empty:
        return games, 0
    labels = [rank.label, *(c.label for c in query.conditions)]
    formulas = {rank.label: rank.expr} if rank.expr else {}
    formulas |= _condition_formulas(query.conditions)
    keys = list(zip(games["PLAYER_ID"], games["GAME_ID"]))
    blocks = dict(zip(keys, _box_blocks_by_game(games)))
    others = sorted(f for f in families_for(labels, formulas) - {"box"} if family_applies(f, query))
    if others:
        candidates = LeagueRows(query, store, {k: g for k, g in games.groupby(_ROW_KEYS["game"], sort=False)},
                                pd.DataFrame(), len(games), len(games))
        for i, family in enumerate(others):
            done = (lambda frac, i=i: on_progress((i + frac) / len(others))) if on_progress else None
            for key, values in family_values(candidates, family, done).items():
                blocks[key].update(values)
    evaluate = _row_evaluator(labels, formulas, query)
    values = [evaluate(blocks[k]) for k in keys]
    meets = [all(c.holds(v[c.label]) for c in query.conditions) for v in values]
    ranked = pd.DataFrame({
        "value": pd.to_numeric(pd.Series([v[rank.label] for v in values]), errors="coerce"),
        "date": games["GAME_DATE"],
    })[meets]
    competing = len(ranked)
    # Ties go to the earlier game.
    ranked = ranked.dropna(subset=["value"])
    best = ranked.sort_values(["value", "date"], ascending=[rank.ascending, True]).index[:rank.top]
    return games.loc[best], competing


def rank_seconds(query: LeagueQuery, n_games: int, formulas: dict[str, str]) -> float:
    """About how long top_games takes to rank n_games candidate games by
    query.rank -- next to nothing for a box score stat (~0.5 s a season),
    a family's per-row cost per game for anything else."""
    labels = [query.rank.label, *(c.label for c in query.conditions)]
    formulas = formulas | _condition_formulas(query.conditions)
    others = {f for f in families_for(labels, formulas) - {"box"} if family_applies(f, query)}
    return estimate_seconds(others, n_games, n_games)


def quick_filtered_games(query: LeagueQuery, games: pd.DataFrame) -> pd.DataFrame:
    """`games` narrowed by query.rank.narrow and by every stat condition the
    box score alone answers, in one vectorized pass -- so a slower
    condition or ranking stat (USG%, Win Shares) is only computed for the
    games still in the running. Re-indexed from 0."""
    games = query.rank.narrow(games).reset_index(drop=True)
    quick = quick_conditions(query)
    if not quick or games.empty:
        return games
    evaluate = _row_evaluator([c.label for c in quick], _condition_formulas(quick), query)
    meets = [all(c.holds(values[c.label]) for c in quick)
             for values in map(evaluate, _box_blocks_by_game(games))]
    return games[meets].reset_index(drop=True)


def quick_conditions(query: LeagueQuery) -> tuple[StatCondition, ...]:
    """The stat conditions whose families aren't slow (family_is_slow) --
    checked on every row first, so the slow ones only meet the rows left."""
    formulas = _condition_formulas(query.conditions)
    return tuple(c for c in query.conditions
                 if not any(family_is_slow(f) for f in families_for([c.label], formulas) if family_applies(f, query)))


def condition_families(query: LeagueQuery) -> set[str]:
    """The families query's stat conditions read -- computed for every row
    of query.unconditioned before the rest (meet_conditions)."""
    labels = [c.label for c in query.conditions]
    return {f for f in families_for(labels, _condition_formulas(query.conditions)) if family_applies(f, query)}


def meet_conditions(rows: LeagueRows, query: LeagueQuery, parts: dict[str, dict]) -> LeagueRows:
    """
    The rows of `query`: `rows` narrowed to the ones meeting every stat
    condition. `parts` holds family_values for condition_families(query),
    for at least these rows. Families computed for the result are only
    computed for the rows left, and keyed by `query` -- conditions and all.
    Run in two steps by the app: quick_conditions on every row of
    query.unconditioned, then the rest on the rows those leave.
    """
    labels = [c.label for c in query.conditions]
    evaluate = _row_evaluator(labels, _condition_formulas(query.conditions), query)
    keep = set()
    for key in rows.groups:
        values = evaluate(_block(parts, key))
        if all(c.holds(values[c.label]) for c in query.conditions):
            keep.add(key)
    groups = {k: g for k, g in rows.groups.items() if k in keep}
    info = rows.info[[k in keep for k in rows.info.index]]
    return LeagueRows(query, rows.store, groups, info, rows.games_total, rows.games_kept)


def _champion_seasons(store: NBADataStore, seasons) -> dict[int, tuple[int, set[int]]]:
    """{season: (champion TEAM_ID, players who played a playoff game for
    it)} -- the same "won the title" the Championships stat counts
    (playoffs.compute_series_records): a player gets the ring for appearing
    in the champion's postseason, whatever the regular-season table shows."""
    playoffs = store._load("playoffs")
    out = {}
    for season in seasons:
        champion = _playoffs.season_champion_team_id(store, int(season))
        if champion is None:
            continue
        ring = playoffs[(playoffs.SEASON == season) & (playoffs.TEAM_ID == champion)]
        out[int(season)] = (champion, set(ring["PLAYER_ID"].tolist()))
    return out


def _series_table(store: NBADataStore, seasons) -> dict:
    """Every team's playoff series in these seasons: "games" maps (GAME_ID,
    TEAM_ID) to SERIES_ID, and "series" describes each (SEASON, TEAM_ID,
    SERIES_ID) -- round, opponent, and the team's result in it."""
    games, series = [], []
    for season in seasons:
        bracket = _playoffs.season_rounds(store, int(season))
        if bracket.empty:
            continue
        rounds = int(bracket["ROUND"].max())
        games.append(bracket[["GAME_ID", "TEAM_ID", "SERIES_ID"]])
        for (team_id, series_id), g in bracket.groupby(["TEAM_ID", "SERIES_ID"]):
            wins, losses = int((g["WL"] == "W").sum()), int((g["WL"] == "L").sum())
            series.append({
                "SEASON": int(season), "TEAM_ID": team_id, "SERIES_ID": series_id,
                "Round": _playoffs._label_round(int(g["ROUND"].iloc[0]), rounds, store.league),
                "Opp": g["OPPONENT"].iloc[0],
                "Series": f"{'W' if wins > losses else 'L'} {wins}-{losses}",
            })
    if not games:
        return {"games": pd.DataFrame(columns=["GAME_ID", "TEAM_ID", "SERIES_ID"]), "series": {}}
    return {
        "games": pd.concat(games, ignore_index=True),
        "series": {(s["SEASON"], s["TEAM_ID"], s["SERIES_ID"]): s for s in series},
    }


def _position_labeler(store: NBADataStore) -> Callable[[int, list[int]], str]:
    """pos_of(player id, seasons) for the Pos column: BBRef's position that
    season for a one-season row, else -- or when it has none -- the career
    listing. Blank for a league without positions."""
    by_season = store.season_position_labels("regular")
    playoff_only = store.season_position_labels("playoffs")
    bio = store.player_bio()
    listed = bio["POS"].dropna() if bio is not None else pd.Series(dtype=object)

    def pos_of(player_id: int, seasons: list[int]) -> str:
        if len(seasons) == 1:
            label = by_season.get((player_id, seasons[0])) or playoff_only.get((player_id, seasons[0]))
            if label:
                return label
        return listed.get(player_id, "")
    return pos_of


def _row_info(key: tuple, g: pd.DataFrame, query: LeagueQuery, champions: dict, series: dict | None,
              pos_of: Callable[[int, list[int]], str]) -> list:
    """Player name (as of the row's latest game), the teams played for in
    order -- "BKN/PHX" for a mid-season trade -- and whether the row is a
    title: a player-season the player won it in, or a series in a title
    run. A player row only when the whole table is one season, so a gold
    row means the same thing on every row -- over a range, the
    Championships stat counts them."""
    by_date = g.sort_values("GAME_DATE")
    teams = "/".join(dict.fromkeys(by_date["TEAM_ABBREVIATION"].dropna()))
    name = by_date["PLAYER_NAME"].iloc[-1]
    seasons = g["SEASON"].unique()
    season = int(seasons[0])
    pos = pos_of(int(key[0]), sorted(int(s) for s in seasons))
    team_id, ring = champions.get(season, (None, set()))
    if query.unit == "game":
        game = g.iloc[0]
        # "LAL @ BOS" / "LAL vs. BOS" -> "@ BOS" / "vs BOS"
        matchup = game["MATCHUP"]
        opp = f"@ {matchup.split(' @ ')[-1]}" if " @ " in matchup else f"vs {matchup.split(' vs. ')[-1]}"
        wl = game["WL"] if isinstance(game["WL"], str) else ""
        score = game.get("TEAM_PTS"), game.get("OPP_PTS")
        if all(pd.notna(p) for p in score):
            wl = f"{wl} {score[0]:.0f}-{score[1]:.0f}".strip()
        # Gold: a game for the team that won the title that season.
        return [name, pos, str(game["GAME_DATE"])[:10], teams, opp, wl,
                int(key[0]) in ring and game["TEAM_ID"] == team_id]
    if query.unit == "series":
        about = series["series"][(season, key[2], key[3])]
        return [name, pos, season_str(season, query.league), about["Round"], about["Opp"], teams,
                about["Series"], key[2] == team_id]
    champion = int(key[0]) in ring
    if query.unit == "season":
        return [name, pos, season_str(season, query.league), teams, champion]
    return [name, pos, teams, champion and len(query.seasons) == 1]


# ---------- families ----------
# Each takes (row key, the row's games, LeagueRows) and returns the stat
# block keys it fills -- the same keys and values aggregate_span gives a
# span over the same games.

def _percentiles_part(key, g, rows):
    if not rows.query.whole_seasons:
        return {}
    span = PlayerSpan(int(key[0]), "", sorted(int(s) for s in g["SEASON"].unique()))
    return {"percentiles": _percentiles.span_percentiles(rows.store, span, rows.query.season_type)}


def _depth_part(key, g, rows):
    if rows.query.season_type != "playoffs":
        return {}
    store = rows.store
    if not rows.query.whole_seasons:
        records = _playoffs.compute_series_records(store, g, wl_from_player_games=True)
        records = [r for r in records if r["player_played"]]
    else:
        seasons = sorted(int(s) for s in g["SEASON"].unique())
        records = _playoffs.compute_series_records(store, store.games(int(key[0]), seasons, "playoffs"))
    return {"series_records": records, "depth": _playoffs.depth_summary(records)}


def _bio_part(key, g, rows):
    # Every row's at once on first use (compare.bio_blocks) -- a lookup per
    # row would be nearly all of the cost.
    if "bio" not in rows.shared:
        rows.shared["bio"] = bio_blocks(rows.store, rows.groups, rows.query.season_type)
    return {"bio": rows.shared["bio"].get(key)}


def _game_log_part(key, g, rows):
    # Each game's own box score block, for a formula's games(...) count
    # (formulas.game_rows_for_formula) -- every row's games in one pass on
    # first use, since building them one row at a time would cost a
    # DataFrame per row.
    if "game_blocks" not in rows.shared:
        frames = list(rows.groups.values())
        blocks = (_box_blocks_by_game(pd.concat([f[game_block_columns(f)] for f in frames], ignore_index=True))
                  if frames else [])
        by_row, start = {}, 0
        for row_key, frame in rows.groups.items():
            by_row[row_key] = blocks[start:start + len(frame)]
            start += len(frame)
        rows.shared["game_blocks"] = by_row
    return {"game_blocks": rows.shared["game_blocks"].get(key)}


def _per_100_part(key, g, rows):
    possessions = _compute_per_100(g)
    return {"per_100": possessions["per_100"] if possessions else None, "possessions": possessions}


FAMILIES: dict[str, Callable[[tuple, pd.DataFrame, LeagueRows], dict]] = {
    "box": lambda key, g, rows: _box_block(g),
    "usage": lambda key, g, rows: {"usage": _compute_usage(g)},
    "per_100": _per_100_part,
    "team": lambda key, g, rows: {"team": _compute_team_context(g, rows.store.game_minutes)},
    "team_box": lambda key, g, rows: {"team_box": _compute_team_box(g)},
    "consistency": lambda key, g, rows: {"consistency": _compute_consistency(g)},
    "relative_shooting": lambda key, g, rows: {"relative_shooting": _relative_shooting(
        rows.store, g, _box_block(g)["shooting"], rows.query.season_type)},
    "league": lambda key, g, rows: {"league": _league_averages(rows.store, g, rows.query.season_type)},
    "avg_seed": lambda key, g, rows: (
        {"avg_seed": _regular_season_seed(rows.store, g)} if rows.query.season_type == "regular" else {}),
    "win_shares": lambda key, g, rows: {"win_shares": compute_win_shares(
        g, rows.store, rows.query.season_type, full_team_seasons=rows.query.whole_seasons)},
    "percentiles": _percentiles_part,
    "depth": _depth_part,
    # The row's seasons' awards, in a playoff table too -- see awards.py.
    "awards": lambda key, g, rows: {"awards": award_block(rows.store, (int(key[0]),), g)},
    "bio": _bio_part,
    "game_log": _game_log_part,
}
# game_log is the one family no built-in reads: only a formula's games(...).
assert set(FAMILIES) == set(FAMILY_COST_MS) == set(FAMILY_NAMES) == set(STAT_FAMILY.values()) | {"game_log"}


def family_applies(family: str, query: LeagueQuery) -> bool:
    """False for a family that's blank by definition here -- playoff series
    in a regular-season table, seed in a playoff one, percentiles under a
    game filter or for a single series, series logs or game-to-game spread
    for a single game -- so it's neither computed nor priced."""
    if family in ("depth", "consistency") and query.unit == "game":
        return False
    if family == "depth":
        return query.season_type == "playoffs"
    if family == "avg_seed":
        return query.season_type == "regular"
    if family == "percentiles":
        return query.whole_seasons
    return True


def family_values(rows: LeagueRows, family: str, on_progress: Callable[[float], None] | None = None) -> dict:
    """{row key: the block keys `family` fills} for every row."""
    fn = FAMILIES[family]
    out = {}
    n = len(rows.groups)
    for i, (key, g) in enumerate(rows.groups.items()):
        out[key] = fn(key, g, rows)
        if on_progress is not None and i % 25 == 0:
            on_progress(i / n)
    return out


# ---------- which families, and what they cost ----------

def families_for(labels: list[str], formulas: dict[str, str]) -> set[str]:
    """The families the stats in `labels` read -- a custom formula's are its
    built-in inputs' (see formulas.referenced_labels). Box score always,
    since it's cheap and the table's GP/MIN come from it."""
    needed = {"box"}
    for label in labels:
        if label in STAT_FAMILY:
            needed.add(STAT_FAMILY[label])
        elif label in formulas:
            needed |= {STAT_FAMILY[ref] for ref in referenced_labels(formulas[label], STAT_DEFS)}
            if uses_games(formulas[label]):
                needed.add("game_log")
    return needed


def estimate_seconds(families, n_rows: int, n_player_seasons: int) -> float:
    total_ms = 0.0
    for family in families:
        per_row, per_season = FAMILY_COST_MS[family]
        total_ms += per_row * n_rows + per_season * n_player_seasons
    return total_ms / 1000


def plan(rows: LeagueRows, needed: set[str], done: set[str]) -> tuple[set[str], set[str], float]:
    """
    (families to compute now, families to hold back, seconds the held ones
    would take). `done` are families already computed for these rows, which
    cost nothing. If everything left fits in WARN_SECONDS it all runs;
    otherwise the most expensive slow families (family_is_slow -- the ones
    the stat picker marks) are held back, one at a time, until what's left
    does. A cheap family always runs: a big table may take a few seconds
    for its basic columns, but never shows up without them.
    """
    todo = {f for f in needed if f not in done and family_applies(f, rows.query)}
    n, ps = len(rows), rows.player_seasons
    cost = {f: estimate_seconds([f], n, ps) for f in todo}
    held: set[str] = set()
    for family in sorted((f for f in todo if family_is_slow(f)), key=cost.get, reverse=True):
        if sum(cost[f] for f in todo - held) <= WARN_SECONDS:
            break
        held.add(family)
    return todo - held, held, sum(cost[f] for f in held)


# ---------- the table ----------

def _meets_minimums(sample: tuple[int, float | None] | None, query: LeagueQuery) -> bool:
    """Whether a value resting on only some of its row's games (value_sample)
    still meets the table's minimums on those games. The row's own GP and
    MIN/G passing them says nothing about a value built from fewer: it's left
    blank instead, and so is any formula using it."""
    if sample is None:
        return True
    games, minutes = sample
    if games < query.min_games:
        return False
    return minutes is None or query.min_minutes <= 0 or minutes / games >= query.min_minutes


def build_league_table(
    rows: LeagueRows, parts: dict[str, dict], labels: list[str], formulas: dict[str, str],
) -> pd.DataFrame:
    """
    One row per league row, Player (/Season) / Team then one column per
    label. `parts` is {family: family_values(...)} for whichever families
    have been computed; a stat whose family is missing comes out blank,
    like a stat a span has no data for. Custom formulas (label -> expr)
    are evaluated against each row's built-in values, so they mean exactly
    what they do in the comparison table. A value built from only some of
    its row's games has to meet the minimums on those games
    (_meets_minimums), or it's blank.
    """
    evaluate = _row_evaluator(labels, formulas, rows.query)
    records = [evaluate(_block(parts, key)) for key in rows.groups]
    columns = [l for l in labels if l in STAT_DEFS or l in formulas]
    stats = pd.DataFrame(records, index=rows.info.index, columns=columns)
    return pd.concat([rows.info, stats.apply(pd.to_numeric, errors="coerce")], axis=1)


def _block(parts: dict[str, dict], key: tuple) -> dict:
    """One row's stat block, from {family: family_values} for whichever
    families have been computed."""
    block: dict = {}
    for values in parts.values():
        block.update(values.get(key, {}))
    return block


def _row_evaluator(labels: list[str], formulas: dict[str, str], query: LeagueQuery) -> Callable[[dict], dict]:
    """block -> {label: value} for each built-in or formula in `labels`:
    a row's cells, as build_league_table and top_games both read them."""
    builtin = [l for l in labels if l in STAT_DEFS]
    formula_labels = [l for l in labels if l in formulas and l not in STAT_DEFS]
    refs = {l: referenced_labels(formulas[l], STAT_DEFS) for l in formula_labels}
    needed_vars = set(builtin).union(*refs.values()) if refs else set(builtin)
    getters = {l: STAT_DEFS[l][0] for l in needed_vars}

    def evaluate(block: dict) -> dict:
        variables = {}
        for label, getter in getters.items():
            try:
                variables[label] = getter(block)
            except Exception:
                variables[label] = None
            if not _meets_minimums(value_sample(block, label), query):
                variables[label] = None
        row = {l: variables[l] for l in builtin}
        for label in formula_labels:
            try:
                row[label] = safe_eval(formulas[label], {r: variables[r] for r in refs[label]},
                                       game_rows_for_formula(block, STAT_DEFS))
            except Exception:
                row[label] = None
        return row
    return evaluate


# ---------- calibration ----------

def calibrate(store: NBADataStore, single: int, span: range) -> dict[str, tuple[float, float]]:
    """
    Measures each family on one season (rows = player-seasons) and on a
    combined multi-season range, and solves for FAMILY_COST_MS's
    (per row, per player-season) pair. Run as `python -m nba_compare.league`.
    """
    import time
    samples = []
    for seasons, season_type in (((single,), "regular"), (tuple(span), "regular"),
                                 ((single,), "playoffs"), (tuple(span), "playoffs")):
        rows = league_rows(store, LeagueQuery(store.league, seasons, season_type, "player"))
        timings = {}
        for family in FAMILIES:
            if not family_applies(family, rows.query):
                continue
            family_values(rows, family)  # warm the per-season caches
            t = time.perf_counter()
            family_values(rows, family)
            timings[family] = (time.perf_counter() - t) * 1000
        samples.append((season_type, len(rows), rows.player_seasons, timings))

    result = {}
    for family in FAMILIES:
        pts = [(n, ps, t[family]) for _, n, ps, t in samples if family in t]
        (n1, p1, t1), (n2, p2, t2) = pts[0], pts[1]
        # t = a*n + b*ps; the single-season sample has n == ps.
        b = max(0.0, (t2 - t1 * n2 / n1) / (p2 - n2)) if p2 != n2 else 0.0
        a = max(0.0, (t1 - b * p1) / n1)
        result[family] = (round(a, 2), round(b, 2))
    return result


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    store = NBADataStore.from_config("NBA")
    latest = int(store._load("regular")["SEASON"].max())
    for family, (a, b) in calibrate(store, latest, range(latest - 9, latest + 1)).items():
        print(f'    "{family}": ({a:.2f}, {b:.2f}),')
