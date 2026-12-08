"""
Loads your parquet game logs and turns raw per-game rows into
season-level aggregates for a given player + season list.

Expects the NBA stats API game log schema you already have:
SEASON_ID, PLAYER_ID, PLAYER_NAME, TEAM_ID, TEAM_ABBREVIATION, TEAM_NAME,
GAME_ID, GAME_DATE, MATCHUP, WL, MIN, FGM, FGA, FG_PCT, FG3M, FG3A, FG3_PCT,
FTM, FTA, FT_PCT, OREB, DREB, REB, AST, STL, BLK, TOV, PF, PTS, PLUS_MINUS,
FANTASY_PTS, VIDEO_AVAILABLE
"""
from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import Callable, Union

import pandas as pd

# A parquet source: a path/URL pandas can read, or a callable producing one
# on demand (see NBADataStore).
PathSource = Union[str, Callable[[], str]]

# Counting stats that are safe to SUM across games (rates get recomputed from these).
COUNTING_STATS = [
    "PTS", "REB", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF",
    "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
]

# Team box-score columns every possession-based number is built from
# (pace, ORtg/DRtg, USG%, and all the per-100 stats). The team parquet only
# carries these in full from 1985 onward -- see _reconstructed_team_lines.
# A rebuilt value in one of THESE is what sets TEAM_EST.
TEAM_POSSESSION_STATS = ["FGA", "FTA", "TOV", "OREB", "PTS"]

# Every team/opponent box-score column joined onto a player's games (as
# TEAM_<stat> / OPP_<stat>) -- the possession columns above plus the rest of
# the line (FGM, REB, AST, BLK, ...), which feed the Team/Opp rows and
# formulas like AST% or TRB%. Same gaps before 1985, same rebuild.
TEAM_BOX_STATS = COUNTING_STATS

# How far a game's summed player minutes may sit from the official team
# minutes before the player rows are treated as an incomplete roster and
# not used to rebuild that team line (see _fill_missing_team_stats).
ROSTER_MINUTES_TOLERANCE = 5.0

# Minimum minutes EACH player in a duo must log in a game for it to count
# as "played together" -- excludes token appearances (a garbage-time minute
# in a blowout, an early exit to injury) that technically share a GAME_ID/
# TEAM_ID but don't represent meaningful shared floor time.
DUO_MIN_MINUTES = 10.0

# Leagues whose official team logs need _repair_team_minutes. The WNBA's
# team logs carry MIN = 0 for every game 1997-2003 and scrambled values
# through 2004, while the player logs are complete. The NBA's team MIN gaps
# are all pre-1964, before turnovers were recorded, so nothing that divides
# by team minutes (USG%, per-100, pace -- all need TOV) can use those games
# anyway. (Zeros standing in for other unrecorded stats are blanked for
# every league -- see _blank_unrecorded_team_zeros.)
REPAIR_TEAM_MINUTES_LEAGUES = {"WNBA"}

# Same idea for head-to-head: both players must log at least this many
# minutes, on OPPOSITE teams, for a game to count as them "playing against
# each other" -- a 3-minute cameo before an ankle roll isn't a matchup.
H2H_MIN_MINUTES = 10.0

# Player bio and position columns a game row can be given (game_bio):
# AGE is exact age on game day in years; the *_PCT columns are the player's
# share of minutes at each position that season with that team, 0-100, from
# Basketball-Reference's play-by-play estimates -- 1996-97 on only.
POSITIONS = ("PG", "SG", "SF", "PF", "C")
POSITION_COLS = [f"{p}_PCT" for p in POSITIONS]
BIO_COLS = ["AGE", "HEIGHT_IN", "WEIGHT_LB", *POSITION_COLS]
DAYS_PER_YEAR = 365.2425


def _resolve(source: PathSource) -> str:
    return source() if callable(source) else source


def _to_minutes(min_col: pd.Series) -> pd.Series:
    """Handle both plain numeric minutes and legacy 'MM:SS' string formats."""
    if pd.api.types.is_numeric_dtype(min_col):
        return min_col.astype(float)

    def parse(v):
        if pd.isna(v):
            return float("nan")
        s = str(v)
        if ":" in s:
            m, sec = s.split(":")
            return int(m) + int(sec) / 60.0
        try:
            return float(s)
        except ValueError:
            return 0.0

    return min_col.map(parse)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """Add SEASON (start-year int) and MIN_NUM (float minutes) columns."""
    df = df.copy()
    df["SEASON"] = df["SEASON_ID"].astype(str).str[1:].astype(int)
    df["MIN_NUM"] = _to_minutes(df["MIN"])
    return df


def _fill_missing_team_stats(
    merged: pd.DataFrame, recon: pd.DataFrame, prefix: str, id_col: str
) -> pd.DataFrame:
    """
    Fill NaN <prefix>_<stat> columns (every TEAM_BOX_STATS stat) from `recon` (team lines
    rebuilt by summing player rows -- see
    NBADataStore._reconstructed_team_lines), matched on GAME_ID + id_col.
    Official values are never overwritten; this only fills gaps.

    A rebuilt line is only trusted where its summed player minutes agree
    with the OFFICIAL team minutes for that game (within
    ROSTER_MINUTES_TOLERANCE). That's the check that the player rows are a
    complete roster and not a partial scrape -- and it handles overtime
    games for free, since their minutes total is higher than the usual 240
    on both sides of the comparison. Games whose official minutes are
    missing or zero (some 1960s rows) get no fill at all.

    Accumulates a boolean TEAM_EST column marking rows where at least one
    POSSESSION value (TEAM_POSSESSION_STATS) came from a rebuilt line rather
    than the official team logs -- that's what the comparison table marks
    with an asterisk on the possession-based rows. Each stat also gets its
    own <prefix>_<stat>_EST column, so a Team/Opp row is only marked when
    its own column was rebuilt, and a filled AST can't mark USG% (or the
    reverse).
    """
    if merged.empty or id_col not in merged.columns:
        return merged

    # TEAM_ID arrives as int64 on the player's own side but float64 on the
    # opponent side (the left join introduces NaN for unmatched games), and
    # pandas refuses to merge those against each other -- so both sides of
    # the key go to float64. Team IDs are ~1.6e9, exactly representable.
    key = "_join_team_id"
    left = merged.assign(**{key: merged[id_col].astype("float64")})
    src_cols = TEAM_BOX_STATS + ["MIN_NUM"]
    right = recon.assign(**{key: recon["TEAM_ID"].astype("float64")})
    right = right[["GAME_ID", key] + src_cols].rename(
        columns={c: f"_recon_{c}" for c in src_cols}
    )
    out = left.merge(right, on=["GAME_ID", key], how="left")

    official_min = out[f"{prefix}_MIN"]
    roster_complete = (
        (out["_recon_MIN_NUM"] - official_min).abs() <= ROSTER_MINUTES_TOLERANCE
    ) & (official_min > 0)

    estimated = pd.Series(False, index=out.index)
    for stat in TEAM_BOX_STATS:
        target = f"{prefix}_{stat}"
        available = out[f"_recon_{stat}"].where(roster_complete)
        gap = out[target].isna() & available.notna()
        out.loc[gap, target] = available[gap]
        out[f"{target}_EST"] = gap
        if stat in TEAM_POSSESSION_STATS:
            estimated |= gap

    prior = out["TEAM_EST"] if "TEAM_EST" in out.columns else False
    out["TEAM_EST"] = estimated | prior
    return out.drop(columns=[key] + [f"_recon_{c}" for c in src_cols])


def _blank_unrecorded_minutes(players: pd.DataFrame, game_minutes: float) -> pd.DataFrame:
    """
    The player logs store minutes that weren't recorded as 0, not blank --
    most games before the mid-1960s, every game before 1951-52. Left as 0
    they read as real: Elgin Baylor's 1961-62 averaged 10.0 MIN/G (37 of his
    48 games say 0) instead of 43.7, and his per-36 numbers came out over
    100. So a 0 becomes NaN wherever the game's roster doesn't add up to a
    full game (5 * game_minutes, less ROSTER_MINUTES_TOLERANCE): those
    minutes went unrecorded. A game whose minutes DO add up keeps its zeros
    -- a modern player in for a few seconds really did log 0.
    """
    full_game = 5 * game_minutes - ROSTER_MINUTES_TOLERANCE
    roster = players.groupby(["GAME_ID", "TEAM_ID"])["MIN_NUM"].transform("sum")
    unrecorded = (players["MIN_NUM"] == 0) & (roster < full_game)
    players.loc[unrecorded, "MIN_NUM"] = float("nan")
    return players


def _blank_unrecorded_team_zeros(team: pd.DataFrame) -> pd.DataFrame:
    """
    Team logs that record "not recorded" as zero, in every league: the WNBA's
    TOV for every game of 1997, 2000 and 2003, and 22 NBA 1960-61 lines
    carrying OREB, STL, BLK and TOV -- none tracked until the 1970s -- all
    as 0 (and some REB and PF too). Left as zeros they read as real: those
    1960-61 lines shrank possessions enough that the Knicks' season ORtg/DRtg,
    resting on the one such game they played, came out 97.7/77.9 -- a +19.9
    Net Rtg for a team outscored by 6.4 a game.

    - TOV, REB or PF = 0 becomes NaN: no team has played a game without a
      turnover, a rebound or a foul. A blank TOV is what
      _fill_missing_team_stats rebuilds from the player logs (and
      asterisks as an estimate).
    - OREB, STL and BLK = 0 become NaN in a line where all three are 0 and
      so is TOV: a real game can lack one of them, never all four.
    """
    team = team.copy()
    untracked = (team["TOV"] == 0) & (team["OREB"] == 0) & (team["STL"] == 0) & (team["BLK"] == 0)
    for col in ("OREB", "STL", "BLK"):
        team[col] = team[col].where(~untracked)
    for col in ("TOV", "REB", "PF"):
        team[col] = team[col].where(team[col] != 0)
    return team


def _repair_team_minutes(team: pd.DataFrame, players: pd.DataFrame, game_minutes: float) -> pd.DataFrame:
    """
    Replace a team's MIN_NUM with its players' summed minutes wherever the
    official value falls short of a full game (5 * game_minutes, less
    ROSTER_MINUTES_TOLERANCE) but the player rows add up to at least one --
    the summed-minutes total is itself the proof the roster is complete, the
    same check _fill_missing_team_stats makes. Everything that divides by
    team minutes (USG%, per-100, pace) is off by the ratio otherwise, or
    dividing by zero.
    """
    full_game = 5 * game_minutes - ROSTER_MINUTES_TOLERANCE
    summed = players.groupby(["GAME_ID", "TEAM_ID"])["MIN_NUM"].sum().rename("_player_min")
    out = team.join(summed, on=["GAME_ID", "TEAM_ID"])
    fix = (out["MIN_NUM"] < full_game) & (out["_player_min"] >= full_game)
    out.loc[fix, "MIN_NUM"] = out.loc[fix, "_player_min"]
    return out.drop(columns="_player_min")


def _with_imported(df: pd.DataFrame, imported: pd.DataFrame) -> pd.DataFrame:
    """
    The dataset's rows plus the imported games it doesn't have (see
    pbp_import.py) -- a game the dataset has is always read from it, so
    pushing a season makes its official box scores take over. Imported rows
    take the dataset's player and team names wherever it knows the ID: the
    play-by-play only has initials ("J. Tatum") and abbreviations, and a
    player listed under two names would show up twice in the search.
    """
    new = imported[~imported["GAME_ID"].isin(df["GAME_ID"])].copy()
    if new.empty:
        return df
    for id_col, name_col in (("PLAYER_ID", "PLAYER_NAME"), ("TEAM_ID", "TEAM_NAME")):
        if name_col in new.columns:
            known = df.drop_duplicates(id_col, keep="last").set_index(id_col)[name_col]
            new[name_col] = new[id_col].map(known).fillna(new[name_col])
    return pd.concat([df, new[[c for c in df.columns if c in new.columns]]], ignore_index=True)


class NBADataStore:
    """
    Lazily loads the parquet game logs and serves filtered/prepped rows.
    Only loads a file the first time it's actually needed.

    Each source may be given either as a path/URL anything pandas can read,
    or as a zero-argument callable returning one. The callable form is what
    keeps from_config() lazy: resolving a Hugging Face file can mean
    downloading it, and nothing should pay that cost for a dataset the
    session never touches (most comparisons never open the playoff logs).

    One store holds ONE league. Everything league-wide here (percentile
    pools, league averages, playoff depth, standings) is keyed by season
    alone, and NBA 2015 and WNBA 2015 are different seasons -- so mixing
    leagues in a comparison means one store per league, with each span
    read from its own league's store (see compare.compare_spans).
    """

    def __init__(
        self,
        regular_path: PathSource = "nba_gamelogs.parquet",
        playoff_path: PathSource = "nba_playoffs_gamelogs.parquet",
        team_regular_path: PathSource = "nba_team_gamelogs.parquet",
        team_playoff_path: PathSource = "nba_team_playoffs_gamelogs.parquet",
        league: str = "NBA",
        awards_path: PathSource | None = None,
        imported_paths: dict[str, Path] | None = None,
        bio_path: PathSource | None = None,
        positions_path: PathSource | None = None,
    ):
        from . import config
        self.league = league
        # Dataset key -> a file of games imported from play-by-play (see
        # pbp_import.py), added to that dataset's games on load.
        self._imported_paths = imported_paths or {}
        # Regulation length of one game, in minutes -- pace is per this.
        self.game_minutes = config.GAME_MINUTES[league]
        self._paths: dict[str, PathSource] = {
            "regular": regular_path,
            "playoffs": playoff_path,
            "team_regular": team_regular_path,
            "team_playoffs": team_playoff_path,
        }
        # None for a league without award voting (config.LEAGUE_ONLY).
        self._awards_path = awards_path
        self._awards = None
        # None for a league without player bios / positions (config.LEAGUE_ONLY).
        self._bio_path = bio_path
        self._positions_path = positions_path
        self._cache: dict[str, pd.DataFrame] = {}

    @classmethod
    def from_config(cls, league: str = "NBA") -> "NBADataStore":
        """
        Convenience constructor using the source configured in config.py --
        the Hugging Face dataset by default. Constructing the store touches
        no data and hits no network; each file is fetched on first use.
        """
        from . import config
        return cls(
            regular_path=partial(config.resolve, "regular", league),
            playoff_path=partial(config.resolve, "playoffs", league),
            team_regular_path=partial(config.resolve, "team_regular", league),
            team_playoff_path=partial(config.resolve, "team_playoffs", league),
            league=league,
            awards_path=partial(config.resolve, "awards", league) if config.has_dataset("awards", league) else None,
            imported_paths={key: config.imported_path(key, league) for key in config.IMPORTABLE},
            bio_path=partial(config.resolve, "players", league) if config.has_dataset("players", league) else None,
            positions_path=(partial(config.resolve, "player_positions", league)
                            if config.has_dataset("player_positions", league) else None),
        )

    def _load(self, key: str) -> pd.DataFrame:
        if key not in self._cache:
            df = pd.read_parquet(_resolve(self._paths[key]))
            imported = self._imported_paths.get(key)
            if imported is not None and imported.exists():
                df = _with_imported(df, pd.read_parquet(imported))
            df = _prep(df)
            if not key.startswith("team_"):
                df = _blank_unrecorded_minutes(df, self.game_minutes)
            if key.startswith("team_"):
                df = _blank_unrecorded_team_zeros(df)
            if key.startswith("team_") and self.league in REPAIR_TEAM_MINUTES_LEAGUES:
                players = self._load(key.removeprefix("team_"))
                df = _repair_team_minutes(df, players, self.game_minutes)
            self._cache[key] = df
        return self._cache[key]

    def award_votes(self) -> "AwardVotes | None":
        """The players' award voting (see awards.py), loaded on first use --
        or None for a league the dataset has no award voting for."""
        if self._awards is None and self._awards_path is not None:
            from .awards import AwardVotes
            self._awards = AwardVotes(pd.read_parquet(_resolve(self._awards_path)))
        return self._awards

    # ---------- player bios and positions ----------
    # Built from Basketball-Reference by scripts/build_player_bio.py. Each
    # file is read on first use only, so a session that never asks about
    # age, size or position never downloads them.

    def player_bio(self) -> pd.DataFrame | None:
        """BIRTHDATE, HEIGHT_IN, WEIGHT_LB, POS (career listed position,
        "F-C" style) and the rest of the players file, indexed by PLAYER_ID
        -- or None for a league the dataset has no bios for."""
        if self._bio_path is None:
            return None
        if "bio" not in self._cache:
            df = pd.read_parquet(_resolve(self._bio_path))
            self._cache["bio"] = df.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
        return self._cache["bio"]

    def player_positions(self, season_type: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """(team rows, season rows) of the positions file for one season
        type, or None for a league without it. Team rows are indexed by
        (PLAYER_ID, SEASON, TEAM_ABBREVIATION), season rows by (PLAYER_ID,
        SEASON) -- a traded player's season total, everyone else's one team
        row. Both carry the *_PCT columns as 0-100 (blank before 1996-97)
        and SEASON_POS, BBRef's one-word position for that season."""
        if self._positions_path is None:
            return None
        key = f"positions_{season_type}"
        if key not in self._cache:
            if "positions" not in self._cache:
                self._cache["positions"] = pd.read_parquet(_resolve(self._positions_path))
            df = self._cache["positions"]
            df = df[(df["SEASON_TYPE"] == season_type) & df["PLAYER_ID"].notna()].copy()
            df["PLAYER_ID"] = df["PLAYER_ID"].astype("int64")
            df[POSITION_COLS] = df[POSITION_COLS] * 100
            cols = POSITION_COLS + ["SEASON_POS"]
            team = df[~df["IS_TOTAL"] & df["TEAM_ABBREVIATION"].notna()]
            team = team.drop_duplicates(["PLAYER_ID", "SEASON", "TEAM_ABBREVIATION"])
            totals = df[df["IS_TOTAL"]].drop_duplicates(["PLAYER_ID", "SEASON"])
            traded = pd.MultiIndex.from_frame(totals[["PLAYER_ID", "SEASON"]])
            single = team[~pd.MultiIndex.from_frame(team[["PLAYER_ID", "SEASON"]]).isin(traded)]
            season = pd.concat([totals, single]).drop_duplicates(["PLAYER_ID", "SEASON"])
            self._cache[key] = (
                team.set_index(["PLAYER_ID", "SEASON", "TEAM_ABBREVIATION"])[cols],
                season.set_index(["PLAYER_ID", "SEASON"])[cols],
            )
        return self._cache[key]

    def game_bio(self, games: pd.DataFrame, season_type: str, id_col: str = "PLAYER_ID") -> pd.DataFrame:
        """BIO_COLS for each row of `games`, aligned to its index, for the
        player in `id_col`: age on game day, height, weight, and that
        season's share of minutes at each position with that game's team
        (the season total if BBRef has no row for the team). All blank for a
        league without bios, and the position columns before 1996-97."""
        out = pd.DataFrame(float("nan"), index=games.index, columns=BIO_COLS)
        bio = self.player_bio()
        if bio is None or games.empty:
            return out
        ids = games[id_col]
        birth = ids.map(bio["BIRTHDATE"])
        out["AGE"] = (pd.to_datetime(games["GAME_DATE"]) - birth).dt.days / DAYS_PER_YEAR
        out["HEIGHT_IN"] = ids.map(bio["HEIGHT_IN"])
        out["WEIGHT_LB"] = ids.map(bio["WEIGHT_LB"])
        positions = self.player_positions(season_type)
        if positions is not None:
            team_rows, season_rows = positions
            by_team = team_rows[POSITION_COLS].reindex(
                pd.MultiIndex.from_arrays([ids, games["SEASON"], games["TEAM_ABBREVIATION"]])).to_numpy()
            by_season = season_rows[POSITION_COLS].reindex(
                pd.MultiIndex.from_arrays([ids, games["SEASON"]])).to_numpy()
            missing = pd.isna(by_team).all(axis=1)
            by_team[missing] = by_season[missing]
            out[POSITION_COLS] = by_team
        return out

    def season_age(self, player_ids: pd.Series, seasons: pd.Series) -> pd.Series:
        """Each player's age in each SEASON the way Basketball-Reference
        gives it: whole years on February 1 of the season (2023-24 -> Feb 1,
        2024). Blank without a birthdate, or for a league without bios."""
        bio = self.player_bio()
        if bio is None:
            return pd.Series(float("nan"), index=player_ids.index)
        birth = pd.to_datetime(player_ids.map(bio["BIRTHDATE"]))
        after_feb_1 = (birth.dt.month > 2) | ((birth.dt.month == 2) & (birth.dt.day > 1))
        return (seasons + 1 - birth.dt.year - after_feb_1.astype(int)).where(birth.notna())

    def season_position_labels(self, season_type: str = "regular") -> pd.Series:
        """BBRef's one-word position (PG ... C) per (PLAYER_ID, SEASON);
        empty for a league without positions."""
        positions = self.player_positions(season_type)
        if positions is None:
            return pd.Series(dtype=object)
        return positions[1]["SEASON_POS"].replace("", None).dropna()

    def _reconstructed_team_lines(self, season_type: str) -> pd.DataFrame:
        """
        Team box-score lines rebuilt by SUMMING the player game logs per
        GAME_ID + TEAM_ID -- a fallback for the seasons where the official
        team parquet simply doesn't have them.

        The team logs carry no FGA/FTA/TOV/OREB at all before 1985, but the
        player logs go further back for some of them (FGA into the 1960s,
        OREB from 1973-74, TOV from 1977-78), so summing players recovers a
        usable team line for roughly 1977-1984 -- and nothing before that,
        since with no turnovers recorded there is no possession estimate to
        make at any level.

        A column is only rebuilt when EVERY player row in that game/team
        has it: one null in the roster would make the sum silently
        undercount, so it's left missing instead. Checked against 2020,
        where these sums reproduce official team FGA/FTA/OREB/PTS exactly;
        TOV comes in ~0.6/game low because team turnovers aren't charged to
        any individual player, which makes possessions built this way about
        0.6% light. Coverage over 1977-1984 runs from ~35% of games to ~93%
        (best in 1983), and the games that survive are clustered by team,
        so a rebuilt league-wide average is a few points off a true one --
        why anything resting on these is asterisked in the table rather than
        shown as equivalent to the post-1985 numbers.
        """
        cache_key = f"recon_{season_type}"
        if cache_key not in self._cache:
            df = self._load(season_type)
            cols = TEAM_BOX_STATS + ["MIN_NUM"]
            group_keys = [df["GAME_ID"], df["TEAM_ID"]]
            sums = df[cols].groupby(group_keys).sum(min_count=1)
            null_counts = df[cols].isna().groupby(group_keys).sum()
            self._cache[cache_key] = sums.mask(null_counts > 0).reset_index()
        return self._cache[cache_key]

    def games(self, player_id: int, seasons: list[int], season_type: str) -> pd.DataFrame:
        """season_type: 'regular' or 'playoffs'"""
        df = self._load(season_type)
        return df[(df.PLAYER_ID == player_id) & (df.SEASON.isin(seasons))]

    def team_games_for_season(self, season: int, season_type: str = "regular") -> pd.DataFrame:
        """ALL teams' games for one season (not filtered to one team) --
        needed to work out league-wide playoff depth and rough standings."""
        key = "team_regular" if season_type == "regular" else "team_playoffs"
        df = self._load(key)
        return df[df.SEASON == season]

    def team_games_with_opponents(self, season: int, season_type: str = "regular") -> pd.DataFrame:
        """
        Every team game of one season, one row per team per game: TEAM_MIN
        and TEAM_<stat>, joined with that game's opponent line as OPP_MIN and
        OPP_<stat> -- the same columns games_with_team_context() gives one
        player's games, for the whole league. Gaps are filled from rebuilt
        team lines the same way (and TEAM_EST set the same way). For league
        constants that need both sides of every game, like league pace.
        """
        cache_key = f"team_opp_{season_type}"
        if cache_key not in self._cache:
            team_df = self._load("team_regular" if season_type == "regular" else "team_playoffs")
            cols = ["GAME_ID", "TEAM_ID", "SEASON", "MIN_NUM"] + TEAM_BOX_STATS
            own = team_df[cols].rename(columns={"MIN_NUM": "TEAM_MIN", **{c: f"TEAM_{c}" for c in TEAM_BOX_STATS}})
            opp = team_df[["GAME_ID", "TEAM_ID", "MIN_NUM"] + TEAM_BOX_STATS].rename(
                columns={"TEAM_ID": "OPP_TEAM_ID", "MIN_NUM": "OPP_MIN", **{c: f"OPP_{c}" for c in TEAM_BOX_STATS}}
            )
            merged = own.merge(opp, on="GAME_ID", how="left")
            merged = merged[merged["OPP_TEAM_ID"].isna() | (merged["OPP_TEAM_ID"] != merged["TEAM_ID"])]
            merged = merged.drop_duplicates(subset=["GAME_ID", "TEAM_ID"]).reset_index(drop=True)
            recon = self._reconstructed_team_lines(season_type)
            merged = _fill_missing_team_stats(merged, recon, "TEAM", "TEAM_ID")
            merged = _fill_missing_team_stats(merged, recon, "OPP", "OPP_TEAM_ID")
            self._cache[cache_key] = merged
        df = self._cache[cache_key]
        return df[df.SEASON == season]

    def team_rest_days(self, season_type: str) -> pd.DataFrame:
        """
        GAME_ID, TEAM_ID, REST_DAYS for every team game of this season type:
        full days off since that team's previous game, so 0 is the second
        night of a back-to-back. A team's first game of a season has none
        (NaN). Playoff games count from the team's previous game of either
        type, so a playoff opener's rest is the gap since the regular season
        ended -- which means the playoff case also loads the regular logs.
        """
        cache_key = f"rest_{season_type}"
        if cache_key not in self._cache:
            keys = ["team_regular"] if season_type == "regular" else ["team_regular", "team_playoffs"]
            sched = pd.concat(
                [self._load(k)[["GAME_ID", "TEAM_ID", "SEASON", "GAME_DATE"]].assign(_ST=k) for k in keys],
                ignore_index=True,
            )
            sched["_DATE"] = pd.to_datetime(sched["GAME_DATE"])
            sched = sched.sort_values(["TEAM_ID", "SEASON", "_DATE"])
            gap = sched.groupby(["TEAM_ID", "SEASON"])["_DATE"].diff().dt.days
            sched["REST_DAYS"] = gap - 1
            wanted = "team_regular" if season_type == "regular" else "team_playoffs"
            self._cache[cache_key] = (
                sched.loc[sched["_ST"] == wanted, ["GAME_ID", "TEAM_ID", "REST_DAYS"]]
                .drop_duplicates(["GAME_ID", "TEAM_ID"]).reset_index(drop=True)
            )
        return self._cache[cache_key]

    def team_abbreviations(self) -> list[str]:
        """Every team abbreviation in the regular-season team logs, all eras
        (relocations keep their old ones -- NJN and BKN are both listed)."""
        return sorted(self._load("team_regular")["TEAM_ABBREVIATION"].dropna().unique().tolist())

    def all_player_games_for_season(self, season: int, season_type: str = "regular") -> pd.DataFrame:
        """ALL players' games for one season (not filtered to one player) --
        needed to build league-wide percentile distributions."""
        df = self._load(season_type)
        return df[df.SEASON == season]

    def games_with_team_context(self, player_id: int, seasons: list[int], season_type: str) -> pd.DataFrame:
        """
        Same as games(), but left-joins each row with:
        - that game's full TEAM box line (TEAM_MIN plus TEAM_<stat> for every
          TEAM_BOX_STATS stat), matched on GAME_ID + TEAM_ID -- for usage%,
          team pace/scoring context, and the Team rows/formula variables.
        - that game's full OPPONENT box line (OPP_MIN, OPP_<stat>), matched
          on GAME_ID with a different TEAM_ID -- for team defensive rating
          (points allowed per 100 opponent possessions) and the Opp rows.

        Rows where no match is found get NaN in the relevant columns --
        callers should filter those out before computing with them.

        Because the team parquet has no possession columns at all before
        1985, any gap left in a TEAM_*/OPP_* box column is then
        filled where possible from team lines rebuilt out of the player
        logs (see _reconstructed_team_lines), and the boolean TEAM_EST
        column marks the rows where that happened for a possession column
        (per-column <prefix>_<stat>_EST flags cover the rest), so downstream
        stats can be flagged as estimates rather than passed off as
        officially sourced.
        """
        return self._with_team_context(self.games(player_id, seasons, season_type), season_type)

    def league_games_with_team_context(self, seasons: list[int], season_type: str) -> pd.DataFrame:
        """games_with_team_context() for EVERY player's games in these
        seasons at once -- one join instead of one per player, which is
        what makes a league-wide table affordable (see league.py)."""
        df = self._load(season_type)
        return self._with_team_context(df[df.SEASON.isin(seasons)], season_type)

    def _with_team_context(self, player_df: pd.DataFrame, season_type: str) -> pd.DataFrame:
        """The join behind games_with_team_context(), for any set of player
        rows -- one player's or a whole league's."""
        team_key = "team_regular" if season_type == "regular" else "team_playoffs"
        team_df = self._load(team_key)
        # Only these games' team lines can match -- narrowing first keeps a
        # league-wide join from dragging every other season through it.
        team_df = team_df[team_df["GAME_ID"].isin(player_df["GAME_ID"].unique())]

        team_slim = team_df[["GAME_ID", "TEAM_ID", "MIN_NUM"] + TEAM_BOX_STATS].rename(
            columns={"MIN_NUM": "TEAM_MIN", **{c: f"TEAM_{c}" for c in TEAM_BOX_STATS}}
        )
        merged = player_df.merge(team_slim, on=["GAME_ID", "TEAM_ID"], how="left")

        # OPP_MIN isn't used in any stat directly -- it's the completeness
        # check that lets a rebuilt OPPONENT line be trusted, the same way
        # TEAM_MIN does for the player's own team.
        opp_slim = team_df[["GAME_ID", "TEAM_ID", "MIN_NUM"] + TEAM_BOX_STATS].rename(
            columns={"TEAM_ID": "OPP_TEAM_ID", "MIN_NUM": "OPP_MIN", **{c: f"OPP_{c}" for c in TEAM_BOX_STATS}}
        )
        # Join on GAME_ID only (opponent has a different TEAM_ID by definition),
        # then keep just the row where the matched team ISN'T the player's own
        # team -- assumes exactly 2 teams per GAME_ID in the team parquet.
        # Deduped per player, since a league-wide frame has many per game.
        merged = merged.merge(opp_slim, on="GAME_ID", how="left")
        merged = merged[(merged["OPP_TEAM_ID"].isna()) | (merged["OPP_TEAM_ID"] != merged["TEAM_ID"])]
        merged = merged.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"], keep="first").reset_index(drop=True)

        recon = self._reconstructed_team_lines(season_type)
        merged = _fill_missing_team_stats(merged, recon, "TEAM", "TEAM_ID")
        merged = _fill_missing_team_stats(merged, recon, "OPP", "OPP_TEAM_ID")
        if "TEAM_EST" not in merged.columns:
            merged["TEAM_EST"] = False
        return merged

    def seasons_together(
        self, player_a_id: int, player_b_id: int, season_type: str = "regular",
        min_minutes: float = DUO_MIN_MINUTES,
    ) -> list[int]:
        """
        Seasons where the two players actually shared a team roster for at
        least one QUALIFYING game that season_type (matched on GAME_ID +
        TEAM_ID, each logging >= min_minutes -- see DUO_MIN_MINUTES) --
        narrower than the mere intersection of each player's individual
        seasons_played (see seasons_played()), which would also include
        seasons they were both merely active in the league on different
        teams. Same "played together" definition as games_together(), so a
        season offered here always yields at least one qualifying game
        there. Cheaper than games_together() -- just an ID join, no
        team-context merge -- since callers only need the season list, not
        full combined stats.
        """
        df = self._load(season_type)
        a = df.loc[df.PLAYER_ID == player_a_id, ["GAME_ID", "TEAM_ID", "SEASON", "MIN_NUM"]]
        b = df.loc[df.PLAYER_ID == player_b_id, ["GAME_ID", "TEAM_ID", "MIN_NUM"]]
        shared = a.merge(b, on=["GAME_ID", "TEAM_ID"], how="inner", suffixes=("", "_b"))
        shared = shared[(shared["MIN_NUM"] >= min_minutes) & (shared["MIN_NUM_b"] >= min_minutes)]
        return sorted(shared["SEASON"].unique().tolist())

    def games_together(
        self, player_a_id: int, player_b_id: int, seasons: list[int], season_type: str,
        min_minutes: float = DUO_MIN_MINUTES,
    ) -> pd.DataFrame:
        """
        Combined per-game rows for games where both players were on the
        SAME team roster for the SAME game (i.e. were teammates that game)
        AND each logged at least min_minutes (see DUO_MIN_MINUTES) -- a
        game where one of them only got token garbage-time/injury-exit
        minutes doesn't count as "played together" and is dropped before
        the box scores are combined. Matched on GAME_ID + TEAM_ID. Built
        from games_with_team_context() for each player, so the result
        carries the same TEAM_*/OPP_* context columns a single player's
        games would, and can be fed into _stat_block() /
        playoffs.compute_series_records() unmodified.

        COUNTING_STATS + MIN_NUM + PLUS_MINUS are summed across the two
        players. Everything else (GAME_ID, SEASON, TEAM_ID, MATCHUP,
        GAME_DATE, WL, TEAM_MIN, TEAM_FGA, TEAM_PTS, OPP_*, ...) is a
        game/team-level fact already identical for both players in a
        shared game, so it's kept as-is from player A's row rather than
        summed (summing it would double-count team/opponent context).

        Also stashes each player's own box line (every summed column, over
        these same qualifying games) under A_*/B_* columns. USG% and Win
        Shares are nonlinear in the box score (USG% has minutes in the
        denominator), so unlike everything else here they can't be correctly
        recomputed from combined totals -- they're computed per player and
        then added (see compare.py's _compute_usage and
        win_shares.compute_win_shares). Everything else in this frame
        ignores these extra columns.
        """
        a = self.games_with_team_context(player_a_id, seasons, season_type)
        b = self.games_with_team_context(player_b_id, seasons, season_type)
        if a.empty or b.empty:
            return a.iloc[0:0].copy()

        sum_cols = COUNTING_STATS + ["MIN_NUM", "PLUS_MINUS"]
        b_slim = b[["GAME_ID", "TEAM_ID"] + sum_cols]

        merged = a.merge(b_slim, on=["GAME_ID", "TEAM_ID"], how="inner", suffixes=("", "_b"))
        merged = merged[(merged["MIN_NUM"] >= min_minutes) & (merged["MIN_NUM_b"] >= min_minutes)]

        for c in sum_cols:
            merged[f"A_{c}"] = merged[c]
            merged[f"B_{c}"] = merged[f"{c}_b"]
        # Who each half is -- for anything read per player rather than off
        # the combined line, like age and position (game_bio).
        merged["A_PLAYER_ID"] = player_a_id
        merged["B_PLAYER_ID"] = player_b_id

        for c in sum_cols:
            merged[c] = merged[c] + merged[f"{c}_b"]
            merged = merged.drop(columns=[f"{c}_b"])
        return merged.reset_index(drop=True)

    def head_to_head_game_ids(
        self, side: list[int], opponents: list[int], seasons: list[int], season_type: str,
        min_minutes: float = H2H_MIN_MINUTES,
    ) -> set:
        """
        GAME_IDs within `seasons` where the two sides met: every player in
        `side` on one team, every player in `opponents` on the other, and
        ALL of them logging at least min_minutes (see H2H_MIN_MINUTES).
        Each side is one player or a duo -- a duo only counts in a game
        where both halves played, same rule as games_together(). Symmetric
        in the two sides, so both columns of a head-to-head comparison are
        built from the exact same games.
        """
        df = self._load(season_type)
        ids = list(side) + list(opponents)
        rows = df.loc[
            df.SEASON.isin(seasons) & df.PLAYER_ID.isin(ids) & (df.MIN_NUM >= min_minutes),
            ["GAME_ID", "PLAYER_ID", "TEAM_ID"],
        ]
        # One row per game, one column per player holding the team they
        # played for; dropna keeps only games where everyone qualified.
        teams = rows.pivot_table(index="GAME_ID", columns="PLAYER_ID", values="TEAM_ID", aggfunc="first")
        teams = teams.reindex(columns=ids).dropna()
        side_team = teams[list(side)]
        opp_team = teams[list(opponents)]
        met = (
            (side_team.nunique(axis=1) == 1)
            & (opp_team.nunique(axis=1) == 1)
            & (side_team.iloc[:, 0] != opp_team.iloc[:, 0])
        )
        return set(teams.index[met])

    def player_game_teams(
        self, player_ids: list[int], season_type: str, min_minutes: float = H2H_MIN_MINUTES,
    ) -> pd.DataFrame:
        """GAME_ID, PLAYER_ID, TEAM_ID for every game one of `player_ids`
        logged at least min_minutes -- what the opponent-player game filter
        (filters.py) checks a game's other team against. Same minutes rule as
        head-to-head, so "vs. X" counts the games X really played in."""
        df = self._load(season_type)
        return df.loc[
            df.PLAYER_ID.isin(player_ids) & (df.MIN_NUM >= min_minutes), ["GAME_ID", "PLAYER_ID", "TEAM_ID"]
        ]

    def games_head_to_head(
        self, side: list[int], opponents: list[int], seasons: list[int], season_type: str,
        min_minutes: float = H2H_MIN_MINUTES,
    ) -> pd.DataFrame:
        """
        `side`'s games (one player: games_with_team_context(); a duo:
        games_together()) narrowed to the games against `opponents` (see
        head_to_head_game_ids). Same columns as a normal span's games, so
        it feeds _stat_block() and playoffs.compute_series_records()
        unmodified -- and since WL is the side's team result in a game
        against the opponents, W/L over these rows IS the head-to-head record.
        """
        if len(side) == 1:
            games = self.games_with_team_context(side[0], seasons, season_type)
        else:
            games = self.games_together(side[0], side[1], seasons, season_type, min_minutes)
        ids = self.head_to_head_game_ids(side, opponents, seasons, season_type, min_minutes)
        return games[games["GAME_ID"].isin(ids)].reset_index(drop=True)

    def seasons(self, season_type: str = "regular") -> list[int]:
        """Every season the logs cover, oldest first."""
        return sorted(self._load(season_type)["SEASON"].unique().tolist())

    def seasons_played(self, player_id: int, season_type: str = "regular") -> list[int]:
        df = self._load(season_type)
        return sorted(df.loc[df.PLAYER_ID == player_id, "SEASON"].unique().tolist())

    def find_player_id(self, name_substring: str, season_type: str = "regular") -> pd.DataFrame:
        """Fuzzy lookup helper: returns matching (PLAYER_ID, PLAYER_NAME) pairs."""
        df = self._load(season_type)
        matches = df[df.PLAYER_NAME.str.contains(name_substring, case=False, na=False)]
        return matches[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates().reset_index(drop=True)

    def all_players(self, season_type: str = "regular") -> pd.DataFrame:
        """
        Full unique (PLAYER_ID, PLAYER_NAME) directory for search UIs, with
        each player's CAREER_MIN and CAREER_GP for this season type, sorted
        most minutes first -- so a search for a common name leads with the
        player people mean, not whoever is first alphabetically. Games break
        ties, which matters before 1951-52: no minutes were recorded, so
        every early player sits at (or near) zero.
        """
        df = self._load(season_type)
        career = df.groupby("PLAYER_ID").agg(CAREER_MIN=("MIN_NUM", "sum"), CAREER_GP=("GAME_ID", "size"))
        return (
            df[["PLAYER_ID", "PLAYER_NAME"]]
            .drop_duplicates()
            .join(career, on="PLAYER_ID")
            .sort_values(["CAREER_MIN", "CAREER_GP", "PLAYER_NAME"], ascending=[False, False, True])
            .reset_index(drop=True)
        )