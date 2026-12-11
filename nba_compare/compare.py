"""
Turns game-level rows into a stat block per span, then assembles
N-way comparisons across spans (players, years, or mixed).
"""
from __future__ import annotations
from collections.abc import Mapping
import dataclasses
from functools import lru_cache
import pandas as pd
from .data import NBADataStore, COUNTING_STATS, TEAM_BOX_STATS, POSITIONS, POSITION_COLS
from .models import PlayerSpan, DuoSpan
from . import playoffs as _playoffs
from . import percentiles as _percentiles
from . import filters as _filters
from .win_shares import compute_win_shares
from .awards import award_block
from . import box as _box
from .box import FIRST_THREE_POINT_SEASON

# Stats we compute per-game standard deviation / coefficient-of-variation for,
# as a rough "consistency" read: how much a player's game-to-game output swings.
# Kept in sync with table.STAT_DEFS's *_CV%/*_Floor rows -- add a stat in both places.
CONSISTENCY_STATS = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FGM", "FTM"]



def _any_estimated(rows: pd.DataFrame) -> bool:
    """
    True if any of these rows had team box-score values rebuilt from summed
    player lines instead of taken from the official team logs (see
    data._fill_missing_team_stats) -- what the comparison table marks with
    an asterisk.

    Always asked of the SUBSET a stat was actually computed from, never the
    whole span: a pre-1977 row can carry TEAM_EST from a filled PTS while
    still having no turnovers and so being dropped from every possession
    calc, and flagging a number as estimated on the strength of a row that
    didn't feed into it would be a lie in the other direction.
    """
    if "TEAM_EST" not in rows.columns:
        return False
    return bool(rows["TEAM_EST"].fillna(False).astype(bool).any())


def _compute_per_100(games_with_team: pd.DataFrame) -> dict | None:
    """
    Every counting stat per 100 team possessions the player was on the floor
    for -- Basketball-Reference's "Per 100 Poss" definition.

    A box score doesn't record how many possessions a player was out there
    for, so it's the standard estimate: take the team's possessions over
    these games and prorate by the share of the team's floor time he
    occupied.

        team_poss   = FGA - OREB + TOV + 0.44*FTA   (summed over the games)
        player_poss = player_MIN * team_poss / (team_MIN / 5)
        per_100     = 100 * stat / player_poss

    team_MIN/5 turns the team's ~240 player-minutes into minutes of game
    clock, so team_poss / (team_MIN/5) is possessions per game minute --
    this team's ACTUAL measured pace over these exact games, not a league
    constant and not an era assumption. The only assumption is that the team
    ran at its full-game pace while this player was on the floor, which is
    the same one Basketball-Reference makes, and it's the whole reason
    per-100 says something per-36 can't: per-36 is blind to pace, so it
    reads a 1962 possession torrent and a 1999 rock fight as the same
    playing time.

    Totals are summed over the SAME subset of games as the possessions, so a
    span where half the games lack team data reports the honest per-100 rate
    of the half that has it, rather than full-span production divided by
    half-span possessions. Returns None when no game has usable team
    columns -- every season before 1977, where turnovers simply weren't
    recorded and there is no possession estimate to be made from any source.
    """
    valid = games_with_team.dropna(subset=["MIN_NUM", "TEAM_MIN", "TEAM_FGA", "TEAM_FTA", "TEAM_TOV", "TEAM_OREB"])
    if valid.empty:
        return None

    team_poss = (valid["TEAM_FGA"] - valid["TEAM_OREB"] + valid["TEAM_TOV"]
                 + 0.44 * valid["TEAM_FTA"]).sum()
    team_game_min = valid["TEAM_MIN"].sum() / 5
    player_min = valid["MIN_NUM"].sum()
    if not team_poss or not team_game_min or not player_min:
        return None

    player_poss = player_min * team_poss / team_game_min
    if not player_poss:
        return None

    # A stat the logs left blank for some of these games is its per-game
    # average (over the games that have it) per possession per game.
    n = len(valid)
    b = _box.box_sums(valid)
    return {
        "per_100": {
            c: 100 * (b["sums"][c] / b["counts"][c]) / (player_poss / n) if b["counts"][c] else None
            for c in COUNTING_STATS
        },
        "player_poss": player_poss,
        "player_poss_per_game": player_poss / n,
        "games_with_poss_data": n,
        "games_missing_poss_data": len(games_with_team) - n,
        "estimated": _any_estimated(valid),
    }


def _compute_usage(games_with_team: pd.DataFrame) -> dict | None:
    """
    Usage% aggregated across the whole span the same way Basketball-Reference
    does it for multi-game spans: sum the raw components across all games,
    then apply the formula once -- NOT an average of per-game percentages,
    which would overweight garbage-time/low-minute games.

    USG% = 100 * (player_FGA + .44*player_FTA + player_TOV) * (team_MIN/5)
                 / (player_MIN * (team_FGA + .44*team_FTA + team_TOV))

    Returns None if no games have matching team data (e.g. team parquet
    missing that GAME_ID/TEAM_ID combo).
    """
    # Only games with the player's own minutes and usage events recorded too
    # -- a blank there is unrecorded, and summing around it would set one
    # game's plays against another game's minutes.
    valid = games_with_team.dropna(subset=["MIN_NUM", "FGA", "FTA", "TOV", "TEAM_MIN", "TEAM_FGA", "TEAM_FTA", "TEAM_TOV"])
    if valid.empty:
        return None

    player_min = valid["MIN_NUM"].sum()
    player_usage_events = (valid["FGA"] + 0.44 * valid["FTA"] + valid["TOV"]).sum()
    team_min = valid["TEAM_MIN"].sum()
    team_usage_events = (valid["TEAM_FGA"] + 0.44 * valid["TEAM_FTA"] + valid["TEAM_TOV"]).sum()

    usg_pct = None
    if player_min and team_usage_events:
        usg_pct = 100 * (player_usage_events * (team_min / 5)) / (player_min * team_usage_events)

    # For a DUO's combined games (see NBADataStore.games_together), MIN_NUM/
    # FGA/FTA/TOV above are the two players' SUMMED totals -- fine for every
    # other stat here (linear), but USG% has minutes in the denominator, so
    # summing minutes first biases the ratio instead of just adding the two
    # players' own shares. games_together() stashes each player's own
    # MIN_NUM/FGA/FTA/TOV (over the same games) under A_*/B_* columns
    # specifically so it can be computed correctly per player and added --
    # which IS how USG% combines (it's each player's share of team plays,
    # and shares simply add).
    if "A_MIN_NUM" in valid.columns:
        usg_a = _single_usg_pct(valid, "A")
        usg_b = _single_usg_pct(valid, "B")
        if usg_a is not None and usg_b is not None:
            usg_pct = usg_a + usg_b

    # MIN% -- share of the team's total floor time this player occupied.
    # Same shape of calc as USG% but simpler: no possession-event estimate,
    # just player minutes over (team minutes / 5), aggregated across the span.
    min_pct = 100 * player_min / (team_min / 5) if team_min else None

    n = len(valid)
    return {
        "usg_pct": usg_pct,
        "usage_per_game": player_usage_events / n if n else None,  # raw plays used (FGA+.44FTA+TOV), PER GAME
        "total_usage": player_usage_events,  # full-span total, kept for reference/custom formulas
        "min_pct": min_pct,
        "games_with_team_data": n,
        "games_missing_team_data": len(games_with_team) - n,
        "estimated": _any_estimated(valid),
    }


def _single_usg_pct(valid: pd.DataFrame, prefix: str) -> float | None:
    """USG% for one half of a duo, from that player's own A_*/B_* minutes
    and events (see NBADataStore.games_together) against the shared
    TEAM_* totals -- same formula as the single-player case in
    _compute_usage, just scoped to one player's own numbers."""
    player_min = valid[f"{prefix}_MIN_NUM"].sum()
    player_events = (valid[f"{prefix}_FGA"] + 0.44 * valid[f"{prefix}_FTA"] + valid[f"{prefix}_TOV"]).sum()
    team_min = valid["TEAM_MIN"].sum()
    team_events = (valid["TEAM_FGA"] + 0.44 * valid["TEAM_FTA"] + valid["TEAM_TOV"]).sum()
    if not player_min or not team_events:
        return None
    return 100 * (player_events * (team_min / 5)) / (player_min * team_events)


def _compute_team_context(games_with_team: pd.DataFrame, game_minutes: float = 48) -> dict | None:
    """
    Team-level context for the games in this span: scoring pace, offensive
    rating, and defensive rating. Possessions are a standard single-team
    estimate (FGA - OREB + TOV + .44*FTA) applied separately to the team's
    own box line (for ORtg) and the opponent's box line (for DRtg) --
    not a full two-team pace formula, but the right idea for each side.

    ORtg = 100 * team points / team possessions
    DRtg = 100 * opponent points / opponent possessions (points allowed per
           100 opponent possessions -- lower is better defense)

    Pace uses the standard NBA formula (both sides' possessions, normalized
    to one regulation game -- game_minutes, 48 in the NBA and 40 in the
    WNBA -- via team minutes played, which is why it needs TEAM_MIN):
      Pace = game_minutes * ((team_poss + opp_poss) / (2 * (team_MIN / 5)))

    ORtg, DRtg, Net Rtg, pace and Poss/G are all figured over the SAME
    games: those with both teams' possession columns. Before 1985 a team
    line is often missing or rebuilt from the player logs for only some
    games (data._reconstructed_team_lines), and the team's and opponent's
    gaps fall on different games -- so an ORtg over one set of games minus a
    DRtg over another made a Net Rtg that matched neither the games nor the
    scoring margin. "coverage" is (those games, all games), for the
    table's partial-coverage mark and the league table's minimums.

    Margin of victory (MOV) is the plain, un-pace-adjusted average scoring
    margin (team points - opponent points, per game) -- distinct from Net
    Rtg, which is the same idea but normalized to per-100-possessions so
    it's comparable across different paces. MOV only needs TEAM_PTS/
    OPP_PTS, recorded for every game back to 1946, so it's over all the
    span's games and is there even when the ratings aren't.
    """
    def possessions(rows: pd.DataFrame, side: str) -> float:
        return (rows[f"{side}_FGA"] - rows[f"{side}_OREB"] + rows[f"{side}_TOV"] + 0.44 * rows[f"{side}_FTA"]).sum()

    result = {
        "team_pts_per_game": None,
        "team_poss_per_game": None,
        "team_ortg": None,
        "team_drtg": None,
        "team_net_rtg": None,
        "team_pace": None,
        "team_mov": None,
        "estimated": False,
        "coverage": (0, len(games_with_team)),
    }

    valid_mov = games_with_team.dropna(subset=["TEAM_PTS", "OPP_PTS"])
    if not valid_mov.empty:
        result["team_mov"] = (valid_mov["TEAM_PTS"] - valid_mov["OPP_PTS"]).mean()

    both = games_with_team.dropna(subset=[
        f"{side}_{c}" for side in ("TEAM", "OPP") for c in ("PTS", "FGA", "OREB", "FTA", "TOV")
    ])
    if both.empty:
        return result if result["team_mov"] is not None else None
    n = len(both)
    team_poss, opp_poss = possessions(both, "TEAM"), possessions(both, "OPP")
    team_pts = both["TEAM_PTS"].sum()
    result["team_pts_per_game"] = team_pts / n
    result["team_poss_per_game"] = team_poss / n
    result["team_ortg"] = 100 * team_pts / team_poss if team_poss else None
    result["team_drtg"] = 100 * both["OPP_PTS"].sum() / opp_poss if opp_poss else None
    if result["team_ortg"] is not None and result["team_drtg"] is not None:
        result["team_net_rtg"] = result["team_ortg"] - result["team_drtg"]
    result["coverage"] = (n, len(games_with_team))
    # Whether these numbers rest on rebuilt box-score lines -- never MOV,
    # which table.py deliberately leaves unmarked.
    result["estimated"] = _any_estimated(both)

    timed = both.dropna(subset=["TEAM_MIN"])
    team_min = timed["TEAM_MIN"].sum()
    if team_min:
        result["team_pace"] = game_minutes * (
            (possessions(timed, "TEAM") + possessions(timed, "OPP")) / (2 * (team_min / 5)))
    return result


def _compute_team_box(games_with_team: pd.DataFrame) -> dict | None:
    """
    The team's and the opponent's full box score, per game, over the games
    in this span: {"TEAM_MIN": ..., "TEAM_FGM": ..., "OPP_REB": ..., ...}.
    Raw material for the Team/Opp rows and for formulas like AST% or TRB%
    that need the whole floor's numbers, not just the player's.

    Each column is averaged over the games that actually have it, not the
    whole span -- a 1983 span keeps its official team PTS for every game
    even where the rebuilt FGM covers only some of them. "estimated" is
    per column for the same reason: a column is marked only if a rebuilt
    value went into THAT column's average.
    """
    if "TEAM_MIN" not in games_with_team.columns:
        return None
    # No 3-point line before 1979-80: those logs leave 3PM/3PA blank, but the
    # true count is zero -- and a blank Opp 3PA would wipe out BLK% (which
    # needs opponent 2-point tries) for the 1973-79 seasons that DO have
    # blocks. Player 3PM/3PA already come out as 0 there, since they're sums.
    if "SEASON" in games_with_team.columns:
        pre_three = games_with_team["SEASON"] < FIRST_THREE_POINT_SEASON
        if pre_three.any():
            games_with_team = games_with_team.copy()
            for col in ("TEAM_FG3M", "TEAM_FG3A", "OPP_FG3M", "OPP_FG3A"):
                games_with_team.loc[pre_three, col] = games_with_team.loc[pre_three, col].fillna(0)
    cols = ["TEAM_MIN"] + [f"{p}_{c}" for p in ("TEAM", "OPP") for c in TEAM_BOX_STATS]
    vals = games_with_team[cols].astype(float)
    # Much of the 1960s logs record team minutes as 0 -- missing, not a
    # real value, and averaging it in would sink the mean.
    vals["TEAM_MIN"] = vals["TEAM_MIN"].where(vals["TEAM_MIN"] > 0)
    present = vals.notna()
    means = vals.mean()
    result, estimated = {}, {}
    for col in cols:
        result[col] = means[col] if present[col].any() else None
        est_col = f"{col}_EST"
        estimated[col] = (
            bool((games_with_team[est_col].fillna(False).astype(bool) & present[col]).any())
            if est_col in games_with_team.columns else False
        )
    result["estimated"] = estimated
    return result


def _compute_consistency(games: pd.DataFrame) -> dict:
    """
    Per-game std dev and coefficient of variation (std/mean, as a %) for a
    handful of counting stats, PLUS three derived per-game series:
    TSA (true shot attempts = FGA + .44*FTA, i.e. usage without turnovers),
    USG_EVENTS (TSA + TOV, the full usage-event count), and TS_PCT (true
    shooting %, game by game -- NOT the same number as the span-aggregate
    TS% shown elsewhere, since this is the variability of the per-game rate,
    not a totals-based aggregate).

    CV lets you compare consistency across players/spans regardless of
    scoring level -- a 20% CV means the same relative swing whether someone
    averages 12 or 30 a game. CV is not computed for stats that can be
    ~zero or swing negative (see plus_minus_std in _stat_block instead).

    Each stat also gets a "floor" and P25/P75 -- see _stats_with_floor.
    """
    tsa_game = games["FGA"] + 0.44 * games["FTA"]
    series = {stat: games[stat] for stat in CONSISTENCY_STATS}
    series["TSA"] = tsa_game
    series["USG_EVENTS"] = tsa_game + games["TOV"]
    series["TS_PCT"] = (games["PTS"] / (2 * tsa_game)).replace([float("inf"), float("-inf")], None)
    series["MIN"] = games["MIN_NUM"]
    return _stats_with_floor(pd.DataFrame(series).astype(float))


def _stats_with_floor(frame: pd.DataFrame, floor_q: float = 0.10) -> dict:
    """
    {column: mean/std/cv_pct plus a "floor"} for every column of the game
    log `frame`, NaNs skipped. The floor is the floor_q percentile (default
    10th) -- not the true minimum: one fluky game (early exit, garbage-time
    DNP-ish line) shouldn't define "what to expect on a bad night." The 10th
    percentile means "about 1 game in 10 is this bad or worse," which is a
    much more usable idea of a realistic floor.

    Also the 25th and 75th percentiles ("p25"/"p75"), the middle half of
    the game log: a typical off night and a typical good one.

    One mean/std/quantile pass over the whole frame rather than one per
    column -- per column was most of what the consistency rows cost.
    """
    counts = frame.count()
    means, stds = frame.mean(), frame.std(ddof=1)
    quantiles = frame.quantile([floor_q, 0.25, 0.75])
    out = {}
    for col in frame.columns:
        if not counts[col]:
            out[col] = {"mean": None, "std": None, "cv_pct": None, "floor": None, "p25": None, "p75": None}
            continue
        mean = means[col]
        std = stds[col] if counts[col] > 1 else 0.0
        out[col] = {
            "mean": mean, "std": std, "cv_pct": (std / mean * 100) if mean else None,
            "floor": quantiles.at[floor_q, col], "p25": quantiles.at[0.25, col], "p75": quantiles.at[0.75, col],
        }
    return out


def _stat_block(games: pd.DataFrame, game_minutes: float = 48) -> dict | None:
    """One span's stats for one season-type (regular or playoffs). None if no
    games played. game_minutes is the league's regulation game length (see
    NBADataStore.game_minutes), which pace is normalized to."""
    if games.empty:
        return None

    # usage% and team context need TEAM_* columns -- only present if this df
    # came from games_with_team_context(). Fall back to None otherwise.
    usage = _compute_usage(games) if "TEAM_MIN" in games.columns else None
    team = _compute_team_context(games, game_minutes) if "TEAM_PTS" in games.columns else None
    possessions = _compute_per_100(games) if "TEAM_MIN" in games.columns else None
    return {
        **_box_block(games),
        # Per-100 is None (not zeros) whenever no game in the span has the
        # team possession columns -- i.e. anything before 1977. Callers must
        # treat it as optional the way they already do "usage"/"team".
        "per_100": possessions["per_100"] if possessions else None,
        "possessions": possessions,
        "usage": usage,
        "team": team,
        "team_box": _compute_team_box(games),
        "consistency": _compute_consistency(games),
        "game_blocks": GameBlocks(games),
    }


def _box_block(games: pd.DataFrame) -> dict:
    """The part of _stat_block read straight off the player's own box score
    -- games, minutes, W/L, per-game/per-36, shooting, plus-minus. No team
    columns needed, and cheap enough that league.py always computes it.

    Every average is over the games that recorded that stat, and every rate
    over the games with all its parts (see box.py) -- the early logs leave
    minutes, attempts, rebounds and assists blank for some games.
    "coverage" is how many games each number stands on, for the table's
    partial-coverage mark. Per-36 is the stat's per-game average over the
    minutes' -- the Per 36 preset's own formula -- so each half uses all the
    games that have it."""
    has_wl, has_pm = "WL" in games.columns, "PLUS_MINUS" in games.columns
    return _box_block_from(
        _box.box_sums(games),
        gp=len(games),
        wins=int((games["WL"] == "W").sum()) if has_wl else None,
        losses=int((games["WL"] == "L").sum()) if has_wl else None,
        # Plus-minus can be ~zero or negative, which makes CV% (std/mean) blow
        # up or flip sign nonsensically -- so this is a raw std dev, not a %.
        plus_minus=(
            games["PLUS_MINUS"].mean(),
            games["PLUS_MINUS"].std(ddof=1) if len(games) > 1 else None,
            int(games["PLUS_MINUS"].notna().sum()),
        ) if has_pm else (None, None, 0),
    )


def _box_blocks_by_game(games: pd.DataFrame) -> list[dict]:
    """_box_block of each game (row) of `games` on its own, in row order --
    built in one pass (box.box_sums_by_game), so a league table can rank
    every game of a season by a box score stat in about a second."""
    wl = games["WL"].tolist() if "WL" in games.columns else None
    pm = games["PLUS_MINUS"].tolist() if "PLUS_MINUS" in games.columns else None
    out = []
    for i, b in enumerate(_box.box_sums_by_game(games)):
        out.append(_box_block_from(
            b, gp=1,
            wins=int(wl[i] == "W") if wl is not None else None,
            losses=int(wl[i] == "L") if wl is not None else None,
            plus_minus=(pm[i], None, int(pd.notna(pm[i]))) if pm is not None else (None, None, 0),
        ))
    return out


def game_block_columns(games: pd.DataFrame) -> list[str]:
    """The columns of `games` that _box_blocks_by_game reads -- a slim copy
    of these is all a game's own block needs."""
    return [c for c in (*_box._COLS, "SEASON", "WL", "PLUS_MINUS") if c in games.columns]


class GameBlocks:
    """Each game of a span on its own -- _box_blocks_by_game -- for a
    custom formula's games(...) count (formulas.game_rows_for_formula).
    Built on first use, since most tables never count games; keeps a slim
    copy of just the box score columns until then."""

    def __init__(self, games: pd.DataFrame):
        self._games = games[game_block_columns(games)].reset_index(drop=True)
        self._blocks: list[dict] | None = None

    def __iter__(self):
        if self._blocks is None:
            self._blocks = _box_blocks_by_game(self._games)
            self._games = None
        return iter(self._blocks)


def _box_block_from(b: dict, gp: int, wins, losses, plus_minus: tuple) -> dict:
    """_box_block from its gp games' box_sums, W/L and (plus-minus mean, std
    dev, games recording it)."""
    per_game = _box.per_game(b)
    totals = {c: b["sums"][c] if b["counts"][c] else None for c in COUNTING_STATS}
    minutes_recorded = b["counts"]["MIN_NUM"]
    minutes = b["sums"]["MIN_NUM"] if minutes_recorded else None
    minutes_per_game = minutes / minutes_recorded if minutes_recorded else None
    per_36 = {
        c: per_game[c] * 36 / minutes_per_game if per_game[c] is not None and minutes_per_game else None
        for c in COUNTING_STATS
    }
    shooting = _box.shooting(b)
    tsa, tsa_games = b["matched"]["TSA"]
    coverage = {
        "MIN": minutes_recorded,
        **{c: b["counts"][c] for c in COUNTING_STATS},
        **{key: n for key, (_, n) in b["matched"].items()},
    }

    # True shot attempts = FGA + .44*FTA ("usage without the turnovers"),
    # over the games with both recorded -- and, unlike usage%/USG Vol, no
    # team data needed.
    tsa_per_game = (tsa["FGA"] + 0.44 * tsa["FTA"]) / tsa_games if tsa_games else None

    plus_minus_mean, plus_minus_std, plus_minus_recorded = plus_minus

    return {
        "games": gp,
        "minutes_total": minutes,
        "minutes_per_game": minutes_per_game,
        "wins": wins,
        "losses": losses,
        "totals": totals,
        "per_game": per_game,
        "per_36": per_36,
        "shooting": shooting,
        "tsa_per_game": tsa_per_game,
        "coverage": coverage,
        "plus_minus_per_game": plus_minus_mean,
        "plus_minus_std": plus_minus_std,
        # Plus-minus isn't recorded before NBA 1996-97 / WNBA 2008, and both
        # numbers above skip those games -- (games with it, games) is what
        # lets the table mark a span whose +/- covers only part of its games.
        "plus_minus_coverage": (plus_minus_recorded, gp),
    }


def _relative_shooting(store: NBADataStore, games: pd.DataFrame, shooting: dict, season_type: str) -> dict:
    """
    Each shooting rate in `shooting` minus the games-weighted league
    average for the same season(s) (see percentiles.span_league_average)
    -- e.g. rTS_PCT = +0.032 means 3.2 percentage points better than
    league average across these exact seasons. Weighted by how many games
    THIS span actually has in each season (from `games` itself), so a
    Duo's relative shooting is weighted toward the seasons/games they
    actually shared, not the league's own game counts.

    Unlike percentiles, this is meaningful for a Duo too -- it's plain
    subtraction against a league baseline, not a rank against a
    single-player distribution.
    """
    stats = _percentiles.RELATIVE_SHOOTING_STATS
    if games.empty or "SEASON" not in games.columns:
        return {stat: None for stat in stats}
    games_by_season = games.groupby("SEASON").size().to_dict()
    league = _percentiles.span_league_average(store, games_by_season, season_type)
    return {
        stat: (shooting[stat] - league[stat])
        if shooting.get(stat) is not None and league.get(stat) is not None else None
        for stat in stats
    }


@lru_cache(maxsize=128)
def _league_season_box(store: NBADataStore, season: int, season_type: str) -> dict | None:
    """
    The average team's box score per game for one whole season of the
    league ({"TEAM_PTS": ..., "TEAM_MIN": ...}), plus "PACE", "ORTG" and
    "DRTG" -- the same numbers as a span's Team rows, Team Pace and Team
    ORtg/DRtg, figured the same way (_compute_team_box/
    _compute_team_context) but over every team game of that season. The
    average opponent line is the same thing again, so only the TEAM_ side
    is kept -- and league ORtg and DRtg come out equal (every point scored
    is one allowed, over the same possessions), kept as two names so a
    formula can set Team DRtg against Lg DRtg. "estimated" is per key, as
    in team_box.
    """
    games = store.team_games_with_opponents(season, season_type)
    if games.empty:
        return None
    box = _compute_team_box(games)
    context = _compute_team_context(games, store.game_minutes)
    keys = ["TEAM_MIN"] + [f"TEAM_{c}" for c in TEAM_BOX_STATS]
    result = {k: box[k] for k in keys}
    for key, source in (("PACE", "team_pace"), ("ORTG", "team_ortg"), ("DRTG", "team_drtg")):
        result[key] = context[source] if context else None
    result["estimated"] = {
        **{k: box["estimated"][k] for k in keys},
        **dict.fromkeys(("PACE", "ORTG", "DRTG"), bool(context and context["estimated"])),
    }
    return result


def _league_averages(store: NBADataStore, games: pd.DataFrame, season_type: str) -> dict | None:
    """
    League-average team box score and pace across the seasons in `games`,
    weighted by how many games THIS span has in each season -- the same
    weighting as _relative_shooting, so a span (or a duo, or a filtered
    span) is set against the league it actually played in. Always the
    whole league's season, never filtered: "league average" means the
    league. Raw material for formulas like Team Pace / Lg Pace,
    Team ORtg - Lg ORtg, or a
    PER-style league adjustment. A season missing a value is skipped for
    that key rather than counted as zero.
    """
    if games.empty or "SEASON" not in games.columns:
        return None
    blocks = [
        (gp, _league_season_box(store, int(season), season_type))
        for season, gp in games.groupby("SEASON").size().items()
    ]
    blocks = [(gp, b) for gp, b in blocks if b is not None]
    if not blocks:
        return None
    result, estimated = {}, {}
    for key in blocks[0][1]["estimated"]:
        used = [(gp, b) for gp, b in blocks if b[key] is not None]
        total = sum(gp for gp, _ in used)
        result[key] = sum(gp * b[key] for gp, b in used) / total if total else None
        estimated[key] = any(b["estimated"][key] for _, b in used)
    result["estimated"] = estimated
    return result


def _regular_season_seed(store: NBADataStore, games: pd.DataFrame) -> float | None:
    """
    Average approximate conference seed (see playoffs.estimate_conference_seed)
    across every season in `games`, using whichever team the most of that
    season's games belong to (handles a mid-season trade the same way
    playoffs.compute_series_records() does -- pick the dominant team for
    the season, don't try to average across teams). Regular season only --
    a team's win%-rank standing exists whether or not this player (or duo)
    made the playoffs that year. Seasons where the seed can't be
    determined (conference/data missing) are excluded rather than counted
    as 0, and the whole thing is None if there's nothing to average.
    """
    if games.empty or "TEAM_ABBREVIATION" not in games.columns:
        return None
    seeds = []
    for season, g in games.groupby("SEASON"):
        team_abbr = g["TEAM_ABBREVIATION"].value_counts().idxmax()
        info = _playoffs.estimate_conference_seed(store, team_abbr, int(season))
        if info is not None:
            seeds.append(info["estimated_seed"])
    return sum(seeds) / len(seeds) if seeds else None


def _compute_bio(store: NBADataStore, games: pd.DataFrame, season_type: str) -> dict | None:
    """
    Age, size and position over these games (see NBADataStore.game_bio):
    - age: average exact age on game day across the games, so a span reads
      as how old the player was over the games it's built from.
    - height, weight: the listed ones (a single value per player).
    - pos: % of minutes at each position, weighted by minutes over the games
      that have an estimate (NBA 1996-97 on); "pos_coverage" is (those
      games, all games), for the partial-coverage footnote.
    A duo gets the average of its two players. None for a league without
    bios. bio_blocks() is the same for many single players at once.
    """
    if games.empty or store.player_bio() is None:
        return None
    if "B_PLAYER_ID" in games.columns:
        halves = [("A_PLAYER_ID", "A_MIN_NUM"), ("B_PLAYER_ID", "B_MIN_NUM")]
    else:
        halves = [("PLAYER_ID", "MIN_NUM")]
    ages, heights, weights, mixes = [], [], [], []
    has_pos = pd.Series(True, index=games.index)
    for id_col, min_col in halves:
        bio = store.game_bio(games, season_type, id_col)
        ages.append(bio["AGE"].mean())
        heights.append(bio["HEIGHT_IN"].mean())
        weights.append(bio["WEIGHT_LB"].mean())
        minutes = games[min_col]
        known = bio[POSITION_COLS].notna().all(axis=1)
        has_pos &= known
        weighted = known & (minutes > 0)
        total = minutes[weighted].sum()
        mixes.append(bio.loc[weighted, POSITION_COLS].mul(minutes[weighted], axis=0).sum() / total
                     if total > 0 else None)

    def both(values):
        values = [v for v in values if v is not None and pd.notna(v)]
        return sum(values) / len(values) if len(values) == len(halves) else None

    pos = {p: both([None if m is None else m[c] for m in mixes]) for p, c in zip(POSITIONS, POSITION_COLS)}
    return {
        "age": both(ages), "height": both(heights), "weight": both(weights),
        "pos": pos, "pos_coverage": (int(has_pos.sum()), len(games)),
    }


def bio_blocks(store: NBADataStore, groups: Mapping, season_type: str) -> dict:
    """{key: _compute_bio of that player's games} for {key: games} of
    single players -- a league table's rows -- in one game_bio lookup and
    one groupby instead of one of each per row."""
    if not groups or store.player_bio() is None:
        return {key: None for key in groups}
    frames = list(groups.values())
    everything = pd.concat(frames, ignore_index=True)
    bio = store.game_bio(everything, season_type)
    minutes = everything["MIN_NUM"]
    known = bio[POSITION_COLS].notna().all(axis=1)
    weight = minutes.where(known & (minutes > 0), 0.0)
    parts = pd.DataFrame({
        "row": [i for i, f in enumerate(frames) for _ in range(len(f))],
        "age": bio["AGE"], "height": bio["HEIGHT_IN"], "weight": bio["WEIGHT_LB"],
        "known": known, "minutes": weight,
        **{c: bio[c].fillna(0.0) * weight for c in POSITION_COLS},
    })
    agg = parts.groupby("row").agg(
        age=("age", "mean"), height=("height", "mean"), weight=("weight", "mean"),
        n_pos=("known", "sum"), n=("age", "size"), minutes=("minutes", "sum"),
        **{c: (c, "sum") for c in POSITION_COLS},
    )

    def value(v):
        return None if pd.isna(v) else float(v)

    out = {}
    for key, r in zip(groups, agg.itertuples()):
        mins = r.minutes
        out[key] = {
            "age": value(r.age), "height": value(r.height), "weight": value(r.weight),
            "pos": {p: (getattr(r, c) / mins if mins > 0 else None) for p, c in zip(POSITIONS, POSITION_COLS)},
            "pos_coverage": (int(r.n_pos), int(r.n)),
        }
    return out


def _bio_blocks_by_game(store: NBADataStore, games: pd.DataFrame, season_type: str) -> list[dict]:
    """_compute_bio of each game (row) of `games` on its own, in row order,
    as {"bio": ...} -- built from one game_bio lookup, the way
    _box_blocks_by_game is from one pass over the box scores."""
    if games.empty or store.player_bio() is None:
        return [{"bio": None} for _ in range(len(games))]
    bio = store.game_bio(games, season_type)
    known = bio[POSITION_COLS].notna().all(axis=1).tolist()
    cols = {c: bio[c].tolist() for c in ["AGE", "HEIGHT_IN", "WEIGHT_LB", *POSITION_COLS]}

    def value(v):
        return None if pd.isna(v) else float(v)

    return [{"bio": {
        "age": value(cols["AGE"][i]), "height": value(cols["HEIGHT_IN"][i]), "weight": value(cols["WEIGHT_LB"][i]),
        "pos": {p: value(cols[c][i]) for p, c in zip(POSITIONS, POSITION_COLS)},
        "pos_coverage": (int(known[i]), 1),
    }} for i in range(len(games))]


def span_season_ages(span: PlayerSpan | DuoSpan, store: NBADataStore, seasons: list[int]) -> dict[int, float]:
    """{season: age} for the span's seasons that have one -- season age in
    whole years on February 1 (NBADataStore.season_age); a duo's is the
    average of its two players'."""
    s = pd.Series(seasons, dtype="int64")
    ages = [store.season_age(pd.Series(pid, index=s.index), s) for pid in span.player_ids]
    age = sum(ages) / len(ages)
    return {int(season): float(a) for season, a in zip(s, age) if pd.notna(a)}


def same_age_seasons(
    spans: list, stores: list[NBADataStore], seasons: list[list[int] | None],
) -> tuple[list[list[int]], tuple[float, float] | None]:
    """
    "Same ages only": each span's seasons narrowed to the season ages every
    span covers -- from the oldest of their youngest seasons to the youngest
    of their oldest -- so a 22-year-old's career next to a veteran's keeps
    only the veteran's seasons at 19-22. Seasons in a gap inside the window
    (a season lost to injury) just aren't there; nothing is padded.

    seasons: each span's seasons so far (after season qualifiers), None for
    all of span.seasons. Returns (the narrowed seasons, the age window --
    None when the spans share no ages). A span without birthdates (WNBA)
    keeps no seasons: it can't be placed in the window, and a blank never
    passes a filter here.
    """
    by_span = [span_season_ages(span, store, chosen if chosen is not None else span.seasons)
               for span, store, chosen in zip(spans, stores, seasons)]
    dated = [ages for ages in by_span if ages]
    if not dated:
        return [[] for _ in spans], None
    low, high = max(min(a.values()) for a in dated), min(max(a.values()) for a in dated)
    if low > high:
        return [[] for _ in spans], None
    return [sorted(s for s, age in ages.items() if low <= age <= high) for ages in by_span], (low, high)


def span_games(span: PlayerSpan | DuoSpan, store: NBADataStore, season_type: str) -> pd.DataFrame:
    """Every game a span's numbers come from, before any game filter: one
    player's games, a duo's shared games, or either one narrowed to the
    games against span.vs_player_ids (head-to-head)."""
    if span.vs_player_ids:
        return store.games_head_to_head(span.player_ids, span.vs_player_ids, span.seasons, season_type)
    if isinstance(span, DuoSpan):
        return store.games_together(span.player_a_id, span.player_b_id, span.seasons, season_type)
    return store.games_with_team_context(span.player_id, span.seasons, season_type)


def _filtered_games(
    span, store: NBADataStore, season_type: str,
    game_filter: _filters.GameFilter | None, keep_ids: Mapping[str, set] | None,
    seasons: list[int] | None = None,
) -> tuple[pd.DataFrame, int]:
    """(the span's games after the filter, how many there were before it).
    seasons, when given, is the span's seasons that passed the season
    qualifiers (see qualifying_seasons). keep_ids, when given, is the
    already-decided set of GAME_IDs per season type -- how compare_spans
    makes both sides of a filtered head-to-head use the same games."""
    games = span_games(span, store, season_type)
    total = len(games)
    if seasons is not None:
        games = games[games["SEASON"].isin(seasons)].reset_index(drop=True)
    if keep_ids is not None:
        games = games[games["GAME_ID"].isin(keep_ids[season_type])].reset_index(drop=True)
    else:
        games = _filters.apply_filter(games, store, game_filter, season_type)
    return games, total


def aggregate_span(
    span: PlayerSpan, store: NBADataStore,
    game_filter: _filters.GameFilter | None = None, keep_ids: Mapping[str, set] | None = None,
    seasons: list[int] | None = None,
) -> dict:
    """
    A head-to-head span (span.vs_player_ids set) is built from only the
    games against that player, and differs in two ways:
    - no "percentiles" -- those rank whole seasons against the league and
      say nothing about these particular games, so they'd read as if they
      were head-to-head numbers when they aren't.
    - series records keep only the series actually played against the
      opponent, with W/L from those games. The team's other series that
      postseason would otherwise show up as "(DNP)" and count as series
      missed to injury.

    An active game_filter (see filters.py) narrows the games the same way
    and gets the same two treatments, for the same reasons: percentiles
    describe whole seasons, not the filtered games, and a series with no
    game passing the filter isn't a series the player missed.
    "filter_counts" maps each season type included to (games kept, games
    before the filter) -- equal when no filter is active -- plus "seasons":
    (seasons kept, seasons in the span) when `seasons` narrows it. `seasons`
    is the span's seasons that passed the filter's season qualifiers (see
    qualifying_seasons); a season-only filter keeps percentiles, since
    they describe whole seasons.
    """
    def narrowed(season_type: str) -> bool:
        # keep_ids only exists for a head-to-head pair, so vs_player_ids covers it.
        return bool(span.vs_player_ids) or (game_filter is not None and game_filter.narrows(season_type))

    # Percentiles and the playoff series log read span.seasons directly, so
    # they see only the qualifying seasons through this copy.
    qualified = dataclasses.replace(span, seasons=seasons, label=span.label) if seasons is not None else span
    result = {"span": span, "label": span.label, "regular": None, "playoffs": None, "filter_counts": {}}
    if seasons is not None:
        result["filter_counts"]["seasons"] = (len(seasons), len(span.seasons))
    if span.include_regular:
        reg_games, reg_total = _filtered_games(span, store, "regular", game_filter, keep_ids, seasons)
        result["filter_counts"]["regular"] = (len(reg_games), reg_total)
        result["regular"] = _stat_block(reg_games, store.game_minutes)
        if result["regular"] is not None:
            if not narrowed("regular"):
                result["regular"]["percentiles"] = _percentiles.span_percentiles(store, qualified, "regular")
            result["regular"]["avg_seed"] = _regular_season_seed(store, reg_games)
            result["regular"]["relative_shooting"] = _relative_shooting(
                store, reg_games, result["regular"]["shooting"], "regular"
            )
            result["regular"]["league"] = _league_averages(store, reg_games, "regular")
            result["regular"]["win_shares"] = compute_win_shares(
                reg_games, store, "regular", full_team_seasons=not narrowed("regular")
            )
            result["regular"]["awards"] = award_block(store, span.player_ids, reg_games)
            result["regular"]["bio"] = _compute_bio(store, reg_games, "regular")
    if span.include_playoffs:
        po_games, po_total = _filtered_games(span, store, "playoffs", game_filter, keep_ids, seasons)
        result["filter_counts"]["playoffs"] = (len(po_games), po_total)
        result["playoffs"] = _stat_block(po_games, store.game_minutes)
        if result["playoffs"] is not None:
            result["playoffs"]["relative_shooting"] = _relative_shooting(
                store, po_games, result["playoffs"]["shooting"], "playoffs"
            )
            result["playoffs"]["league"] = _league_averages(store, po_games, "playoffs")
            result["playoffs"]["win_shares"] = compute_win_shares(
                po_games, store, "playoffs", full_team_seasons=not narrowed("playoffs")
            )
            # Season awards, the regular-season MVP included -- see awards.py.
            result["playoffs"]["awards"] = award_block(store, span.player_ids, po_games)
            result["playoffs"]["bio"] = _compute_bio(store, po_games, "playoffs")
            if narrowed("playoffs"):
                records = _playoffs.compute_series_records(store, po_games, wl_from_player_games=True)
                records = [r for r in records if r["player_played"]]
            else:
                result["playoffs"]["percentiles"] = _percentiles.span_percentiles(store, qualified, "playoffs")
                raw_playoff_games = store.games(span.player_id, qualified.seasons, "playoffs")
                records = _playoffs.compute_series_records(store, raw_playoff_games)
            result["playoffs"]["series_records"] = records
            result["playoffs"]["depth"] = _playoffs.depth_summary(records)
    return result


def aggregate_duo_span(
    duo: DuoSpan, store: NBADataStore,
    game_filter: _filters.GameFilter | None = None, keep_ids: Mapping[str, set] | None = None,
    seasons: list[int] | None = None,
) -> dict:
    """
    Same shape of result as aggregate_span(), but built from the two
    players' COMBINED numbers for games they shared as teammates (see
    NBADataStore.games_together) instead of one player's games. No
    "percentiles" key -- league percentiles are a single-player-distribution
    concept and a duo's combined per-game value would trivially read near
    the 100th percentile, so it's omitted rather than shown misleadingly
    (table.py's getters already treat a missing percentiles key as "--").

    A head-to-head duo (duo.vs_player_ids set) keeps only the games against
    those player(s), and its series records only the series played against
    them -- see aggregate_span for why. An active game_filter likewise.
    """
    def narrowed(season_type: str) -> bool:
        return bool(duo.vs_player_ids) or (game_filter is not None and game_filter.narrows(season_type))

    result = {"span": duo, "label": duo.label, "regular": None, "playoffs": None, "filter_counts": {}}
    if seasons is not None:
        result["filter_counts"]["seasons"] = (len(seasons), len(duo.seasons))
    if duo.include_regular:
        reg_games, reg_total = _filtered_games(duo, store, "regular", game_filter, keep_ids, seasons)
        result["filter_counts"]["regular"] = (len(reg_games), reg_total)
        result["regular"] = _stat_block(reg_games, store.game_minutes)
        if result["regular"] is not None:
            result["regular"]["avg_seed"] = _regular_season_seed(store, reg_games)
            result["regular"]["relative_shooting"] = _relative_shooting(
                store, reg_games, result["regular"]["shooting"], "regular"
            )
            result["regular"]["league"] = _league_averages(store, reg_games, "regular")
            # A duo's team context is the games they shared, never the full season.
            result["regular"]["win_shares"] = compute_win_shares(reg_games, store, "regular")
            result["regular"]["awards"] = award_block(store, duo.player_ids, reg_games)
            result["regular"]["bio"] = _compute_bio(store, reg_games, "regular")
    if duo.include_playoffs:
        po_games, po_total = _filtered_games(duo, store, "playoffs", game_filter, keep_ids, seasons)
        result["filter_counts"]["playoffs"] = (len(po_games), po_total)
        result["playoffs"] = _stat_block(po_games, store.game_minutes)
        if result["playoffs"] is not None:
            result["playoffs"]["relative_shooting"] = _relative_shooting(
                store, po_games, result["playoffs"]["shooting"], "playoffs"
            )
            result["playoffs"]["league"] = _league_averages(store, po_games, "playoffs")
            result["playoffs"]["win_shares"] = compute_win_shares(po_games, store, "playoffs")
            result["playoffs"]["awards"] = award_block(store, duo.player_ids, po_games)
            result["playoffs"]["bio"] = _compute_bio(store, po_games, "playoffs")
            records = _playoffs.compute_series_records(store, po_games, wl_from_player_games=True)
            if narrowed("playoffs"):
                records = [r for r in records if r["player_played"]]
            result["playoffs"]["series_records"] = records
            result["playoffs"]["depth"] = _playoffs.depth_summary(records)
    return result


def qualifying_seasons(
    span: PlayerSpan | DuoSpan, store: NBADataStore, conditions: tuple[_filters.Condition, ...],
) -> list[int]:
    """
    The span's seasons that pass the season qualifiers (filters.SEASON_FIELDS),
    judged on the FULL regular season: the player's own games, or a duo's
    shared games -- never the head-to-head meetings, which would make "GP"
    mean three or four games, and never after a game filter.
    """
    if isinstance(span, DuoSpan):
        games = store.games_together(span.player_a_id, span.player_b_id, span.seasons, "regular")
    else:
        games = store.games(span.player_id, span.seasons, "regular")
    return _filters.seasons_passing(games, store, conditions)


def _head_to_head_keep_ids(
    a: PlayerSpan | DuoSpan, b: PlayerSpan | DuoSpan, store: NBADataStore, game_filter: _filters.GameFilter,
) -> dict[str, set]:
    """
    The GAME_IDs both sides of a filtered head-to-head keep, per season
    type. Applying the filter to each side on its own would split them: a
    "Wins" filter keeps opposite games for the two sides, and "MIN >= 30"
    could keep a game for one player and not the other. So the whole filter
    is read from the first row's side, the player conditions must also hold
    for the second row, and both are built from what's left.
    """
    keep = {}
    for season_type in ("regular", "playoffs"):
        ga, gb = span_games(a, store, season_type), span_games(b, store, season_type)
        ids_a = set(ga.loc[_filters.filter_mask(ga, store, game_filter, season_type), "GAME_ID"])
        ids_b = set(gb.loc[_filters.filter_mask(gb, store, game_filter, season_type, players_only=True), "GAME_ID"])
        keep[season_type] = ids_a & ids_b
    return keep


def compare_spans(
    spans: list[PlayerSpan | DuoSpan], store: NBADataStore | Mapping[str, NBADataStore],
    game_filter: _filters.GameFilter | None = None,
) -> "ComparisonResult":
    """
    store: one NBADataStore, or {league: store} when the spans may come from
    more than one league -- each span is then read from the store for its
    own span.league, so its percentiles, league averages and playoff
    structure are measured against its own league.

    game_filter: optional filters.GameFilter applied to every span's games
    before anything is computed. For a head-to-head pair, both sides keep
    the same games (see _head_to_head_keep_ids). Its same_ages switch
    narrows every span to the season ages they all cover (same_age_seasons)
    after the season qualifiers -- not for a head-to-head pair, whose games
    are already the same ones.
    """
    def store_for(span):
        return store[span.league] if isinstance(store, Mapping) else store

    h2h_pair = len(spans) == 2 and all(s.vs_player_ids for s in spans)

    seasons = [None] * len(spans)
    if game_filter is not None and game_filter.season_conditions:
        seasons = [qualifying_seasons(s, store_for(s), game_filter.season_conditions) for s in spans]
        if h2h_pair:
            # Only meetings in a season BOTH sides qualify in.
            shared = sorted(set(seasons[0]) & set(seasons[1]))
            seasons = [shared, shared]

    age_window = None
    if game_filter is not None and game_filter.same_ages and len(spans) > 1 and not h2h_pair:
        seasons, age_window = same_age_seasons(spans, [store_for(s) for s in spans], seasons)

    keep_ids = [None] * len(spans)
    if game_filter is not None and game_filter.filters_games and h2h_pair:
        narrowed_spans = [
            dataclasses.replace(s, seasons=q, label=s.label) if q is not None else s
            for s, q in zip(spans, seasons)
        ]
        shared_ids = _head_to_head_keep_ids(narrowed_spans[0], narrowed_spans[1], store_for(spans[0]), game_filter)
        keep_ids = [shared_ids, shared_ids]

    aggregates = [
        (aggregate_duo_span if isinstance(s, DuoSpan) else aggregate_span)(s, store_for(s), game_filter, ids, q)
        for s, ids, q in zip(spans, keep_ids, seasons)
    ]
    return ComparisonResult(aggregates, age_window)


class ComparisonResult:
    """
    Wraps the raw per-span aggregates and exposes convenient tabular views.
    age_window: (youngest, oldest) season age kept by "Same ages only", or
    None when it's off or the spans share no ages.
    """

    def __init__(self, aggregates: list[dict], age_window: tuple[float, float] | None = None):
        self.aggregates = aggregates
        self.age_window = age_window

    def wide_table(self, season_type: str = "regular", stat_group: str = "per_game") -> pd.DataFrame:
        """
        One row per stat, one column per span. season_type: 'regular'|'playoffs'.
        stat_group: 'per_game'|'per_36'|'per_100'|'totals'|'shooting'.

        An empty column means either no games in the span or no data for
        that group -- 'per_100' is legitimately absent for pre-1977 spans
        (see _compute_per_100), so it's read with .get() rather than [].
        """
        cols = {}
        for agg in self.aggregates:
            block = agg[season_type]
            cols[agg["label"]] = (block.get(stat_group) or {}) if block else {}
        return pd.DataFrame(cols)

    def long_table(self) -> pd.DataFrame:
        """
        Tidy long-format table across BOTH season types and
        per_game/per_36/per_100, for plotting.
        Columns: span, season_type, stat_group, stat, value

        Spans with no per-100 data (pre-1977) contribute no per_100 rows at
        all rather than rows of None, so a plot over this frame simply has
        nothing to draw for them instead of a line at zero.
        """
        rows = []
        for agg in self.aggregates:
            for season_type in ("regular", "playoffs"):
                block = agg[season_type]
                if not block:
                    continue
                for stat_group in ("per_game", "per_36", "per_100", "shooting"):
                    for stat, value in (block.get(stat_group) or {}).items():
                        rows.append({
                            "span": agg["label"],
                            "season_type": season_type,
                            "stat_group": stat_group,
                            "stat": stat,
                            "value": value,
                        })
                rows.append({
                    "span": agg["label"], "season_type": season_type,
                    "stat_group": "meta", "stat": "games", "value": block["games"],
                })
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        """Quick games/wins snapshot per span, both season types side by side."""
        rows = []
        for agg in self.aggregates:
            row = {"span": agg["label"]}
            for season_type in ("regular", "playoffs"):
                block = agg[season_type]
                prefix = "RS" if season_type == "regular" else "PO"
                row[f"{prefix}_GP"] = block["games"] if block else 0
                row[f"{prefix}_PPG"] = round(block["per_game"]["PTS"], 1) if block else None
                row[f"{prefix}_TS%"] = round(block["shooting"]["TS_PCT"], 3) if block and block["shooting"]["TS_PCT"] else None
            rows.append(row)
        return pd.DataFrame(rows)