"""
Game logs rebuilt from play-by-play, for games the dataset doesn't have yet
-- a season in progress, between pushes to the Hugging Face dataset.

The input is the flattened play-by-play the NBA Encyclopedia project writes
(process_pbp.py's pbp_<season>.csv): one row per action of the NBA live
feed, with the ten players on court after it in HOME_1..HOME_5 /
AWAY_1..AWAY_5. Those lineup columns are what make a full box score
possible: counting stats come from the actions, and minutes and plus-minus
from who was on court as the clock and the score moved.

convert() turns that into rows in the dataset's own game-log schema -- one
player file and one team file per league and season type -- and save()
keeps them in config.IMPORT_DIR, where every NBADataStore.from_config()
store merges them in on load. Games the dataset has are always read from
the dataset: an imported game only fills a gap, so once the season is
pushed its official box scores take over without anything being removed.

Counting rules follow process_pbp.py, checked against the official box
scores of the first 248 games of 2026-27: every stat matches except a
handful of scorer corrections, and minutes agree to the second.
- A missed shot logged with several rebounds keeps only the latest (the
  scorer's correction).
- Team rebounds (no player) aren't in any line, as in the team logs; team
  turnovers count toward the team's TOV, as they do there.
- Heaves are team actions the box score doesn't count as shots.
- Technical fouls aren't personal fouls.
- Free throw points go to the lineup on court at the foul that awarded them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

HOME_COLS = [f"HOME_{i}" for i in range(1, 6)]
AWAY_COLS = [f"AWAY_{i}" for i in range(1, 6)]
LINEUP_COLS = HOME_COLS + AWAY_COLS

# Every column convert() reads. The name columns are optional: a player the
# dataset already has is shown under the dataset's name regardless (see
# data._with_imported), so these only name new players.
PBP_COLUMNS = [
    "GAME_ID", "actionNumber", "orderNumber", "clock", "timeActual", "period", "teamId", "teamTricode",
    "actionType", "subType", "personId", "shotResult", "shotActionNumber", "assistPersonId",
    "blockPersonId", "stealPersonId", "scoreHome", "scoreAway",
] + LINEUP_COLS
NAME_COLUMNS = ["playerNameI", "playerName"]

# GAME_ID, zero-padded to 10 digits: 2 for the league, 1 for the game type,
# 2 for the season's start year, 5 for the game.
LEAGUE_PREFIXES = {"00": "NBA", "10": "WNBA"}
SEASON_TYPES = {"2": "regular", "4": "playoffs"}
# Game types with no file in the dataset, by name for the import summary.
SKIPPED_TYPES = {"1": "preseason", "3": "All-Star", "5": "play-in", "6": "NBA Cup final"}

OVERTIME_MINUTES = 5

# Columns in the order the dataset's files have them.
PLAYER_FILE_COLUMNS = [
    "SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID",
    "GAME_DATE", "MATCHUP", "WL", "MIN", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA",
    "FT_PCT", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS", "PLUS_MINUS", "FANTASY_PTS",
    "VIDEO_AVAILABLE",
]
TEAM_FILE_COLUMNS = [
    c for c in PLAYER_FILE_COLUMNS if c not in ("PLAYER_ID", "PLAYER_NAME", "FANTASY_PTS")
]
BOX_COLUMNS = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]

MULTI_SHOT_FTS = {"1 of 2", "2 of 2", "1 of 3", "2 of 3", "3 of 3"}


class PbpError(ValueError):
    """The file can't be turned into game logs -- the message says why."""


@dataclass
class PbpImport:
    """
    convert()'s result. tables maps (league, dataset key) -- the keys of
    config.FILENAMES, e.g. ("NBA", "regular") and ("NBA", "team_regular")
    -- to rows in that file's schema. skipped counts the games left out,
    by reason.
    """
    tables: dict[tuple[str, str], pd.DataFrame]
    skipped: dict[str, int] = field(default_factory=dict)

    def games(self) -> dict[tuple[str, str], int]:
        """(league, season type) -> games converted."""
        return {
            (league, key): df["GAME_ID"].nunique()
            for (league, key), df in self.tables.items() if not key.startswith("team_")
        }


def read_pbp(source, name: str = "") -> pd.DataFrame:
    """
    The play-by-play file at `source` (a path or an open file), reading only
    the columns convert() uses -- most of a play-by-play file is shot
    coordinates and descriptions, and skipping them roughly halves the read.
    `name` is the file's name when `source` is an upload: .parquet is read
    as parquet, anything else as CSV (gzipped when it ends in .gz).
    """
    name = name or str(source)
    wanted = set(PBP_COLUMNS) | set(NAME_COLUMNS)
    if name.endswith(".parquet"):
        df = pd.read_parquet(source)
        df = df[[c for c in df.columns if c in wanted]]
    else:
        compression = "gzip" if name.endswith(".gz") else "infer"
        df = pd.read_csv(source, usecols=lambda c: c in wanted, compression=compression, low_memory=False)
    missing = [c for c in PBP_COLUMNS if c not in df.columns]
    if missing:
        raise PbpError(
            "This doesn't look like a lineup-tracked play-by-play file -- missing column(s): "
            + ", ".join(missing)
        )
    return df


def convert(pbp: pd.DataFrame, game_minutes: dict[str, int] = config.GAME_MINUTES) -> PbpImport:
    """Game logs for every regular season and playoff game in `pbp`."""
    if pbp.empty:
        raise PbpError("The file has no rows.")
    df = pbp.copy()
    for c in NAME_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df["GAME_ID"] = df["GAME_ID"].astype("int64")
    code = df["GAME_ID"].map(lambda g: f"{g:010d}")
    df["_LEAGUE"] = code.str[:2].map(LEAGUE_PREFIXES)
    df["_TYPE"] = code.str[2].map(SEASON_TYPES)
    yy = code.str[3:5]
    df["SEASON_ID"] = (code.str[2] + np.where(yy >= "46", "19", "20") + yy).astype(int)

    skipped: dict[str, int] = {}
    unusable = df["_LEAGUE"].isna() | df["_TYPE"].isna()
    for gid in df.loc[unusable, "GAME_ID"].unique():
        c = f"{gid:010d}"
        reason = (
            "other league" if c[:2] not in LEAGUE_PREFIXES
            else SKIPPED_TYPES.get(c[2], f"game type {c[2]}")
        )
        skipped[reason] = skipped.get(reason, 0) + 1
    df = df[~unusable]
    if df.empty:
        raise PbpError("No regular season or playoff games in the file.")

    tables: dict[tuple[str, str], pd.DataFrame] = {}
    for (league, season_type), part in df.groupby(["_LEAGUE", "_TYPE"]):
        players, teams = _game_logs(part, game_minutes[league])
        tables[(league, season_type)] = players
        tables[(league, f"team_{season_type}")] = teams
    return PbpImport(tables, skipped)


def _game_logs(df: pd.DataFrame, regulation_minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player and team game logs for one league and season type."""
    df = df.sort_values(["GAME_ID", "period", "orderNumber"], kind="stable").reset_index(drop=True)
    # The feed can stamp "Game End" with the next period, which reads as an
    # empty overtime -- it belongs to the period it closes.
    game_end = df["actionType"].eq("game") & df["GAME_ID"].eq(df["GAME_ID"].shift())
    df.loc[game_end, "period"] = df["period"].shift()[game_end]
    df["period"] = df["period"].astype(int)
    df[LINEUP_COLS] = df[LINEUP_COLS].astype("int64")
    for c in ("scoreHome", "scoreAway"):
        df[c] = pd.to_numeric(df[c], errors="coerce").groupby(df["GAME_ID"]).ffill().fillna(0)

    teams = _game_teams(df)
    on_court = _minutes_and_plus_minus(df, regulation_minutes)
    box = _box_counts(df)

    players = on_court.merge(box, on=["GAME_ID", "PLAYER_ID"], how="left")
    players[BOX_COLUMNS] = players[BOX_COLUMNS].fillna(0)
    players = players.merge(teams, on=["GAME_ID", "HOME"], how="left")
    players["PLAYER_NAME"] = players["PLAYER_ID"].map(_player_names(df))
    players["FANTASY_PTS"] = (
        players["PTS"] + 1.2 * players["REB"] + 1.5 * players["AST"]
        + 3 * players["STL"] + 3 * players["BLK"] - players["TOV"]
    )
    players = _finish(players)[PLAYER_FILE_COLUMNS]

    team_lines = players.groupby(["GAME_ID", "TEAM_ID"])[BOX_COLUMNS].sum()
    team_turnovers = (
        df[df["actionType"].eq("turnover") & ~(df["personId"] > 0) & df["teamId"].notna()]
        .astype({"teamId": "int64"}).groupby(["GAME_ID", "teamId"]).size().rename_axis(["GAME_ID", "TEAM_ID"])
    )
    team_lines["TOV"] = team_lines["TOV"].add(team_turnovers, fill_value=0)
    team_lines = teams.join(team_lines, on=["GAME_ID", "TEAM_ID"])
    team_lines[BOX_COLUMNS] = team_lines[BOX_COLUMNS].fillna(0)
    # Official final score, which the summed player points must match.
    team_lines["PTS"] = np.where(team_lines["HOME"], team_lines["FINAL_HOME"], team_lines["FINAL_AWAY"])
    team_lines["PLUS_MINUS"] = team_lines["PTS"] - team_lines["OPP_PTS"]
    team_lines["MIN"] = 5 * team_lines["GAME_ID"].map(on_court.groupby("GAME_ID")["GAME_MINUTES"].first())
    team_lines = _finish(team_lines)[TEAM_FILE_COLUMNS]
    return players.reset_index(drop=True), team_lines.reset_index(drop=True)


def _game_teams(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per team per game: GAME_ID, HOME (bool), TEAM_ID,
    TEAM_ABBREVIATION, and the game facts every line of that team shares --
    SEASON_ID, GAME_DATE, MATCHUP, WL, final score, game length.
    """
    # Which team is home: the team of the players in the HOME lineup columns.
    has_team = df["personId"].gt(0) & df["teamId"].notna()
    in_home = df[HOME_COLS].eq(df["personId"], axis=0).any(axis=1) & has_team
    in_away = df[AWAY_COLS].eq(df["personId"], axis=0).any(axis=1) & has_team
    home_id = df[in_home].groupby("GAME_ID")["teamId"].agg(lambda s: s.mode().iloc[0])
    away_id = df[in_away].groupby("GAME_ID")["teamId"].agg(lambda s: s.mode().iloc[0])
    tricode = df.dropna(subset=["teamId", "teamTricode"]).groupby("teamId")["teamTricode"].last()

    games = df.groupby("GAME_ID").agg(
        SEASON_ID=("SEASON_ID", "first"),
        START=("timeActual", "first"),
        FINAL_HOME=("scoreHome", "last"),
        FINAL_AWAY=("scoreAway", "last"),
    )
    games["HOME_ID"] = home_id
    games["AWAY_ID"] = away_id
    broken = games[games["HOME_ID"].isna() | games["AWAY_ID"].isna() | games["HOME_ID"].eq(games["AWAY_ID"])]
    if not broken.empty:
        raise PbpError(f"Can't tell the two teams apart in game(s) {', '.join(map(str, broken.index[:5]))}.")

    # The dataset's GAME_DATE is the US Eastern date; the feed's clock is UTC.
    start = pd.to_datetime(games["START"], utc=True, errors="coerce")
    games["GAME_DATE"] = start.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")

    rows = []
    for home in (True, False):
        side = games.assign(
            HOME=home,
            TEAM_ID=games["HOME_ID" if home else "AWAY_ID"].astype("int64"),
            OPP_ID=games["AWAY_ID" if home else "HOME_ID"],
        )
        side["OPP_PTS"] = side["FINAL_AWAY" if home else "FINAL_HOME"]
        own_pts = side["FINAL_HOME" if home else "FINAL_AWAY"]
        side["WL"] = np.where(own_pts > side["OPP_PTS"], "W", "L")
        side["TEAM_ABBREVIATION"] = side["TEAM_ID"].map(tricode)
        opp = side["OPP_ID"].map(tricode)
        side["MATCHUP"] = side["TEAM_ABBREVIATION"] + np.where(home, " vs. ", " @ ") + opp
        rows.append(side)
    out = pd.concat(rows).reset_index()
    return out.drop(columns=["START", "HOME_ID", "AWAY_ID", "OPP_ID"])


def _clock_seconds(clock: pd.Series) -> pd.Series:
    """'PT07M03.40S' -> 423.4 seconds left in the period."""
    parts = clock.astype(str).str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    return parts[0] * 60 + parts[1]


def _minutes_and_plus_minus(df: pd.DataFrame, regulation_minutes: int) -> pd.DataFrame:
    """
    GAME_ID, PLAYER_ID, HOME, MIN, PLUS_MINUS and GAME_MINUTES for everyone
    who was on court, from the lineup columns.

    A row's lineup is the five on court AFTER that action, so the time
    between two actions belongs to the earlier action's lineup. The clock
    only runs down; a stamp later than the one before it is a scorer's typo
    and adds no time.
    """
    n = len(df)
    period_len = np.where(df["period"] <= 4, regulation_minutes / 4, OVERTIME_MINUTES) * 60.0
    keys = [df["GAME_ID"], df["period"]]
    left = _clock_seconds(df["clock"]).fillna(pd.Series(period_len, index=df.index))
    left = left.groupby(keys).cummin().clip(upper=period_len)
    before = left.groupby(keys).shift().fillna(pd.Series(period_len, index=df.index))
    elapsed = (before - left).to_numpy()

    lineups = df[LINEUP_COLS].to_numpy()
    first = (df["GAME_ID"].ne(df["GAME_ID"].shift()) | df["period"].ne(df["period"].shift())).to_numpy()
    previous = np.roll(lineups, 1, axis=0)
    previous[first] = lineups[first]
    # Whatever is left on the clock after a period's last action (normally
    # nothing) goes to the lineup that finished it.
    last = np.append(first[1:], True)

    home_side = np.tile([True] * 5 + [False] * 5, n)
    time_rows = pd.DataFrame({
        "GAME_ID": np.repeat(df["GAME_ID"].to_numpy(), 10),
        "PLAYER_ID": previous.reshape(-1),
        "HOME": home_side,
        "SECS": np.repeat(elapsed, 10),
    })
    tail = pd.DataFrame({
        "GAME_ID": np.repeat(df["GAME_ID"].to_numpy()[last], 10),
        "PLAYER_ID": lineups[last].reshape(-1),
        "HOME": np.tile([True] * 5 + [False] * 5, int(last.sum())),
        "SECS": np.repeat(left.to_numpy()[last], 10),
    })

    # Plus-minus: each change in the score, credited to the lineup on court
    # before that action (an edited action can put a score change on a
    # substitution row), and for free throws, the lineup at the foul. Subs
    # at the same clock go on as one batch: a score change stamped on a
    # later sub in the batch carries to the next action, as it does in
    # process_pbp.py -- whose plus-minus matches the official box scores.
    game, action = df["GAME_ID"], df["actionType"]
    same_spot = game.eq(game.shift()) & df["period"].eq(df["period"].shift()) & df["clock"].eq(df["clock"].shift())
    steps = np.flatnonzero(~(action.eq("substitution") & action.shift().eq("substitution") & same_spot))
    step_game = game.iloc[steps]
    d_home = df["scoreHome"].iloc[steps].groupby(step_game).diff().fillna(df["scoreHome"].iloc[steps]).to_numpy()
    d_away = df["scoreAway"].iloc[steps].groupby(step_game).diff().fillna(df["scoreAway"].iloc[steps]).to_numpy()
    moved = (d_home != 0) | (d_away != 0)
    scored, d_home, d_away = steps[moved], d_home[moved], d_away[moved]
    credited = previous[scored]
    for k in np.flatnonzero(first[scored] & action.iloc[scored].eq("substitution").to_numpy()):
        credited[k] = _lineup_before_subs(df, scored[k], lineups)
    fouls = _awarding_fouls(df, scored)
    credited[fouls >= 0] = lineups[fouls[fouls >= 0]]
    margin = np.array([1] * 5 + [-1] * 5)  # home columns gain the home team's points
    pm = (d_home - d_away)[:, None] * margin[None, :]
    pm_rows = pd.DataFrame({
        "GAME_ID": np.repeat(game.to_numpy()[scored], 10),
        "PLAYER_ID": credited.reshape(-1),
        "HOME": np.tile([True] * 5 + [False] * 5, len(scored)),
        "PM": pm.reshape(-1),
    })

    on_court = (
        pd.concat([time_rows, tail]).groupby(["GAME_ID", "PLAYER_ID", "HOME"])["SECS"].sum()
        .to_frame().join(pm_rows.groupby(["GAME_ID", "PLAYER_ID", "HOME"])["PM"].sum())
        .reset_index()
    )
    if on_court.duplicated(["GAME_ID", "PLAYER_ID"]).any():
        bad = on_court.loc[on_court.duplicated(["GAME_ID", "PLAYER_ID"]), "GAME_ID"].unique()
        raise PbpError(f"A player is in both teams' lineup columns in game(s) {', '.join(map(str, bad[:5]))}.")
    on_court["MIN"] = on_court.pop("SECS") / 60
    on_court["PLUS_MINUS"] = on_court.pop("PM").fillna(0)
    periods = df.groupby("GAME_ID")["period"].max()
    on_court["GAME_MINUTES"] = on_court["GAME_ID"].map(
        regulation_minutes + OVERTIME_MINUTES * (periods - 4).clip(lower=0)
    )
    return on_court


def _lineup_before_subs(df: pd.DataFrame, i: int, lineups: np.ndarray) -> np.ndarray:
    """
    The ten on court just before the batch of subs starting at row i (subs
    at the same clock), with no earlier row in the period to read it from:
    the lineup after the batch, with its subs undone. Falls back to that
    after-batch lineup if undoing them doesn't leave five a side.
    """
    same = (
        df["GAME_ID"].eq(df["GAME_ID"].iat[i]) & df["period"].eq(df["period"].iat[i])
        & df["clock"].eq(df["clock"].iat[i]) & df["actionType"].eq("substitution")
    ).to_numpy()
    end = i
    while end + 1 < len(df) and same[end + 1]:
        end += 1
    batch = df.iloc[i:end + 1]
    ins = set(batch.loc[batch["subType"].eq("in"), "personId"].astype("int64"))
    outs = batch.loc[batch["subType"].eq("out"), "personId"].astype("int64")
    game_rows = lineups[df["GAME_ID"].eq(df["GAME_ID"].iat[i]).to_numpy()]
    home_players = set(game_rows[:, :5].ravel())
    home = [p for p in lineups[end][:5] if p not in ins] + [p for p in outs if p in home_players]
    away = [p for p in lineups[end][5:] if p not in ins] + [p for p in outs if p not in home_players]
    return np.array(home + away) if len(home) == len(away) == 5 else lineups[end]


def _awarding_fouls(df: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """
    For each of `rows`, the row of the foul behind it when it's a free
    throw, else -1: searching back through actions at the same clock, the
    nearest foul by the shooter's opponents -- skipping technicals for a
    2- or 3-shot trip, since a technical and a sub can land between a foul
    and its free throws -- or failing that, the nearest foul of any kind.
    """
    game = df["GAME_ID"].to_numpy()
    period = df["period"].to_numpy()
    clock = df["clock"].astype(str).to_numpy()
    action = df["actionType"].astype(str).to_numpy()
    sub = df["subType"].astype(str).to_numpy()
    team = df["teamId"].to_numpy()
    out = np.full(len(rows), -1)
    for k, i in enumerate(rows):
        if action[i] != "freethrow":
            continue
        multi = sub[i] in MULTI_SHOT_FTS
        any_foul = -1
        j = i - 1
        while j >= 0 and game[j] == game[i] and period[j] == period[i] and clock[j] == clock[i]:
            if action[j] == "foul":
                if any_foul < 0:
                    any_foul = j
                if team[j] != team[i] and not (multi and sub[j] == "technical"):
                    out[k] = j
                    break
            j -= 1
        else:
            out[k] = any_foul
    return out


def _box_counts(df: pd.DataFrame) -> pd.DataFrame:
    """GAME_ID, PLAYER_ID and the counting stats (BOX_COLUMNS), counted from the actions."""
    action = df["actionType"]
    shot = action.isin(["2pt", "3pt"])
    three = action.eq("3pt")
    made = df["shotResult"].eq("Made")
    ft = action.eq("freethrow")
    # A missed shot logged with several rebounds keeps only the latest.
    reb = action.eq("rebound")
    tied = reb & df["shotActionNumber"].notna()
    latest = df[tied].groupby(["GAME_ID", "shotActionNumber"])["actionNumber"].transform("max")
    reb &= ~(tied & df["actionNumber"].ne(latest.reindex(df.index)))
    offensive = df["subType"].eq("offensive")

    credits = [
        ("FGA", shot, "personId", 1), ("FGM", shot & made, "personId", 1),
        ("FG3A", three, "personId", 1), ("FG3M", three & made, "personId", 1),
        ("FTA", ft, "personId", 1), ("FTM", ft & made, "personId", 1),
        ("PTS", shot & made, "personId", np.where(three, 3, 2)), ("PTS", ft & made, "personId", 1),
        ("AST", shot & made, "assistPersonId", 1), ("BLK", shot & ~made, "blockPersonId", 1),
        ("OREB", reb & offensive, "personId", 1), ("DREB", reb & ~offensive, "personId", 1),
        ("TOV", action.eq("turnover"), "personId", 1), ("STL", action.eq("turnover"), "stealPersonId", 1),
        ("PF", action.eq("foul") & df["subType"].ne("technical"), "personId", 1),
    ]
    parts = []
    for stat, mask, who, n in credits:
        part = pd.DataFrame({"GAME_ID": df["GAME_ID"], "PLAYER_ID": df[who], "STAT": stat, "N": n})[mask]
        parts.append(part[part["PLAYER_ID"] > 0])  # 0 / blank: a team action
    long = pd.concat(parts)
    long["PLAYER_ID"] = long["PLAYER_ID"].astype("int64")
    box = long.pivot_table(index=["GAME_ID", "PLAYER_ID"], columns="STAT", values="N", aggfunc="sum", fill_value=0)
    box = box.reindex(columns=BOX_COLUMNS, fill_value=0)
    box["REB"] = box["OREB"] + box["DREB"]
    return box.reset_index()


def _player_names(df: pd.DataFrame) -> pd.Series:
    """PLAYER_ID -> the feed's name for them ("J. Tatum"). Only shown for a
    player the dataset doesn't have yet; a player seen only in lineup
    columns, never in an action, is "Player <id>"."""
    named = df[df["personId"] > 0]
    initial = named.dropna(subset=["playerNameI"]).groupby("personId")["playerNameI"].last()
    last_name = named.dropna(subset=["playerName"]).groupby("personId")["playerName"].last()
    names = initial.combine_first(last_name)
    names.index = names.index.astype("int64")
    ids = pd.Series(np.unique(df[LINEUP_COLS].to_numpy()))
    return ids.map(names).fillna(ids.map(lambda p: f"Player {p}")).set_axis(ids.to_numpy())


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    """The columns every line has besides its counts: shooting percentages
    (3 places, blank with no attempts, as in the dataset), TEAM_NAME and
    VIDEO_AVAILABLE."""
    df = df.copy()
    for pct, made, att in (("FG_PCT", "FGM", "FGA"), ("FG3_PCT", "FG3M", "FG3A"), ("FT_PCT", "FTM", "FTA")):
        df[pct] = (df[made] / df[att].where(df[att] > 0)).round(3)
    # The real name is filled in on load, from the dataset's own lines for
    # this team (data._with_imported).
    df["TEAM_NAME"] = df["TEAM_ABBREVIATION"]
    df["VIDEO_AVAILABLE"] = 0
    df["TEAM_ID"] = df["TEAM_ID"].astype("int64")
    return df


# ---------- the saved imports ----------

def save(result: PbpImport, import_dir: Path | None = None) -> None:
    """
    Merge `result` into the imports kept in import_dir (config.IMPORT_DIR by
    default): a game in both replaces the saved one, so re-importing the
    whole season file every day just refreshes it, and importing one night's
    games adds them.
    """
    for (league, key), new in result.tables.items():
        path = config.imported_path(key, league, import_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = pd.read_parquet(path)
            new = pd.concat([old[~old["GAME_ID"].isin(new["GAME_ID"])], new], ignore_index=True)
        new.sort_values(["GAME_ID"] + (["TEAM_ID"] if key.startswith("team_") else ["TEAM_ID", "PLAYER_ID"])).to_parquet(
            path, index=False
        )


def remove(import_dir: Path | None = None) -> None:
    """Delete every saved import."""
    for league in config.LEAGUES:
        for key in config.IMPORTABLE:
            config.imported_path(key, league, import_dir).unlink(missing_ok=True)


def summary(import_dir: Path | None = None) -> pd.DataFrame:
    """One row per league / season type / season saved: GAMES and LAST_DATE."""
    rows = []
    for league in config.LEAGUES:
        for key in config.IMPORTABLE:
            path = config.imported_path(key, league, import_dir)
            if key.startswith("team_") or not path.exists():
                continue
            df = pd.read_parquet(path, columns=["SEASON_ID", "GAME_ID", "GAME_DATE"])
            for season_id, part in df.groupby("SEASON_ID"):
                rows.append({
                    "LEAGUE": league, "SEASON_TYPE": key, "SEASON": int(str(season_id)[1:]),
                    "GAMES": part["GAME_ID"].nunique(), "LAST_DATE": part["GAME_DATE"].max(),
                })
    return pd.DataFrame(rows, columns=["LEAGUE", "SEASON_TYPE", "SEASON", "GAMES", "LAST_DATE"])


def clear_derived_caches() -> None:
    """
    Empty the module-level caches keyed by store (league averages, Win
    Shares constants, percentile pools) -- call after the data changes, so
    nothing computed from the old games outlives them, and the old stores'
    frames can be freed.
    """
    from . import compare, percentiles, win_shares
    for fn in (
        compare._league_season_box, percentiles.season_league_table, percentiles.league_average_rates,
        win_shares.league_constants, win_shares._season_team_contexts,
    ):
        fn.cache_clear()
