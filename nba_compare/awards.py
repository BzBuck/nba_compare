"""
Awards -- MVP, Rookie of the Year, DPOY, Sixth Man, Most Improved, Clutch
Player, Finals / conference finals / Cup MVP, and the All-NBA, All-Defensive
and All-Rookie teams -- from the award voting file (the dataset's
nba_award_voting.parquet, staged locally as award_voting.parquet; see
config.py). scripts/check_award_voting.py checks it against the game logs.

Awards are season-level facts, not game-level ones, so a span's award
numbers aren't computed from its games; they're looked up for the seasons
its games cover. That's the same rule in the regular-season and playoff
tables alike, even though the regular-season MVP is voted on the regular
season and the Finals MVP on the Finals: the MVP who went out in the first
round is exactly the thing worth seeing next to his playoff numbers. A
game filter or head-to-head that leaves no games in a season drops that
season's awards with it, and a duo's are both players' added together.

An award a span's seasons all predate (the Cup MVP for a 1990s career) is
blank rather than zero -- the award didn't exist yet, which is different
from not winning it. So is every award in a league without award voting.
"""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

# Stat label prefix -> the parquet's award name. Coach of the Year is in the
# file too, but its rows are coaches, not players.
AWARDS = {
    "MVP": "MVP",
    "ROY": "Rookie",
    "DPOY": "DefensivePlayer",
    "6MOY": "SixthMan",
    "MIP": "MostImprovedPlayer",
    "Clutch POY": "ClutchPlayer",
    "Finals MVP": "MVPFinals",
    "Conf Finals MVP": "MVPConferenceFinals",
    "Cup MVP": "MVPCup",
    "All-NBA": "All-LeagueTeams",
    "All-Defense": "All-DefensiveTeams",
    "All-Rookie": "All-RookieTeams",
}

# Season awards decided by a media vote with a real history of ballots:
# these get vote shares, first-place shares and finishes. Raw points and
# vote counts aren't kept as stats: the number of voters and the points per
# ballot slot both changed over the years, so only shares compare. The playoff and
# Cup MVPs are small panels, mostly unanimous, with no ballots on record for
# much of their history -- only who won.
VOTED_AWARDS = ("MVP", "ROY", "DPOY", "6MOY", "MIP", "Clutch POY")

# Team selections: how many times picked to any team, and how many of those
# to the 1st. Their rows also hold vote-getters who missed every team, so
# the file's `team_selected` (1/2/3, blank for a miss) is what counts. They
# have vote shares too, but no finish -- the team made is the result.
TEAM_AWARDS = ("All-NBA", "All-Defense", "All-Rookie")

_COLUMNS = ["AWARD", "SEASON", "PLAYER_ID", "is_winner", "rank", "tier", "share", "first_share"]


class AwardVotes:
    """The players' rows of the award voting file, indexed for lookups by
    player. One per league store (NBADataStore.award_votes)."""

    def __init__(self, raw: pd.DataFrame):
        raw = raw.assign(first_share=_first_place_share(raw))
        rows = raw[raw["PLAYER_ID"].notna() & raw["award"].isin(AWARDS.values())]
        tier = rows["team_selected"] if "team_selected" in rows.columns else pd.Series(pd.NA, index=rows.index)
        # Award share: points won / the most anyone could have won that year.
        share = rows["points"] / rows["points_max"] if "points_max" in rows.columns else pd.NA
        label = {name: key for key, name in AWARDS.items()}
        # The file's season is the year a season ENDS ("the 2016 MVP");
        # SEASON everywhere else here is the year it starts.
        rows = rows.assign(
            AWARD=rows["award"].map(label),
            SEASON=rows["season"].astype(int) - 1,
            PLAYER_ID=rows["PLAYER_ID"].astype(int),
            tier=tier,
            share=share,
        )[_COLUMNS]
        self.seasons = {key: set(g["SEASON"]) for key, g in rows.groupby("AWARD")}
        self._by_player = {int(pid): g for pid, g in rows.groupby("PLAYER_ID")}

    def block(self, player_ids: Iterable[int], seasons: Iterable[int]) -> dict:
        """{award key: its numbers over these seasons, or None when no
        season falls in the award's history} for one player or a duo."""
        seasons = {int(s) for s in seasons}
        parts = [self._by_player[int(p)] for p in player_ids if int(p) in self._by_player]
        rows = pd.concat(parts) if parts else pd.DataFrame(columns=_COLUMNS)
        rows = rows[rows["SEASON"].isin(seasons)]
        out = {}
        for key in AWARDS:
            if not seasons & self.seasons.get(key, set()):
                out[key] = None
                continue
            r = rows[rows["AWARD"] == key]
            won = r["tier"].notna() if key in TEAM_AWARDS else r["is_winner"]
            out[key] = {"won": int(won.sum())}
            if key in VOTED_AWARDS or key in TEAM_AWARDS:
                out[key]["shares"] = _total(r["share"])
            if key in VOTED_AWARDS:
                out[key]["first_shares"] = _total(r["first_share"])
                out[key]["best_rank"] = int(r["rank"].min()) if r["rank"].notna().any() else None
            if key in TEAM_AWARDS:
                out[key]["first_team"] = int((r["tier"] == 1).sum())
        return out


def _first_place_share(raw: pd.DataFrame) -> pd.Series:
    """Each row's first-place votes / the ballots cast in its vote. Every
    ballot names one player first, so the ballots are the vote's first-place
    votes added up -- blank-ballot and "others" rows included (an "others"
    row stands for others_count players with that many votes each). Blank
    for a vote with any first-place count missing, and for team selections,
    whose ballots name a whole 1st team."""
    vote = [raw["award"], raw["season"], raw["conference"].fillna("") if "conference" in raw else ""]
    ballots = (raw["votes_1st"] * raw["others_count"].fillna(1).astype(float)).groupby(vote).transform("sum")
    unknown = raw["votes_1st"].isna().groupby(vote).transform("any")
    team = raw["award"].isin([AWARDS[k] for k in TEAM_AWARDS])
    return (raw["votes_1st"] / ballots).where(~unknown & ~team & (ballots > 0))


def _total(values: pd.Series) -> float | None:
    """Sum over the votes a player was in: 0 if none, None if every one of
    them is missing this number (an early vote with no ballot totals), else
    the sum of the ones recorded."""
    if values.empty:
        return 0.0
    return float(values.sum()) if values.notna().any() else None


def award_block(store, player_ids: Iterable[int], games: pd.DataFrame) -> dict | None:
    """The awards for the seasons these games cover -- what the stat block's
    "awards" key holds. None when the league has no award voting."""
    votes = store.award_votes()
    if votes is None or games.empty:
        return None
    return votes.block(player_ids, games["SEASON"].unique())
