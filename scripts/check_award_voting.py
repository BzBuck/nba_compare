"""
Checks the award voting file against the game logs and its own arithmetic,
and prints what looks wrong. Read-only: it never changes the file.

    cd "/Users/blakebuckner/Documents/Code/nba_compare"
    python scripts/check_award_voting.py                  # award_voting.parquet
    python scripts/check_award_voting.py PATH.parquet

Checks:
- every player row's PLAYER_ID played that season for that team (a Finals
  MVP: in that postseason), and every rookie award is the player's first
  season in the logs
- points add up from the ballot breakdown under the era's weights
  (FIRST_PLACE_WEIGHTS), and points_max matches ballots x first-place points
- ranks follow points (ties sharing a rank), and no share is over 1
- KNOWN_ERRORS: values found wrong against Basketball-Reference, still there

`season` is the year a season ENDS ("the 2016 MVP" is 2015-16); the game
logs' SEASON is the year it starts, so 2016 here is SEASON 2015 there.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nba_compare import NBADataStore  # noqa: E402

VOTE_COLUMNS = ["votes_1st", "votes_2nd", "votes_3rd", "votes_4th", "votes_5th"]
TEAM_AWARDS = ("All-LeagueTeams", "All-DefensiveTeams", "All-RookieTeams")

# award -> {first season (end year) of an era: points per ballot slot}, read
# off the data: seasons with a full ballot breakdown reproduce their points
# under these.
FIRST_PLACE_WEIGHTS = {
    "MVP": {1956: (1,), 1958: (5, 3, 1), 1965: (1,), 1966: (3, 2, 1), 1967: (5, 3, 1),
            1977: (1,), 1981: (10, 7, 5, 3, 1)},
    "Rookie": {1948: (1,), 2003: (5, 3, 1)},
    "Coach": {1963: (1,), 2003: (5, 3, 1)},
}

# (award, season, source_name) -> {column: correct value}, each checked
# against Basketball-Reference.
KNOWN_ERRORS = {
    # awards_1982.html: 406 points, not 456.
    ("MVP", 1982, "Larry Bird"): {"points": 406.0},
    # all_rookie.html: tied Vladimir Radmanovic at 11 points for the last
    # 2nd-team spot, and both made it.
    ("All-RookieTeams", 2002, "Joe Johnson"): {"team_selected": 2},
}


def weights_for(award: str, season: int) -> tuple[int, ...]:
    eras = FIRST_PLACE_WEIGHTS[award]
    return eras[max(start for start in eras if start <= season)]


def _section(title: str, rows: pd.DataFrame) -> None:
    print(f"\n== {title}: {len(rows)}")
    if len(rows):
        print(rows.to_string(index=False))


def check(df: pd.DataFrame, store: NBADataStore) -> None:
    show = ["award", "season", "rank", "source_name", "TEAM_ABBREVIATION", "points"]
    vote = [df["award"], df["season"], df["conference"].fillna("")]

    players = df[df["PLAYER_ID"].notna()].assign(SEASON=lambda d: d["season"] - 1)
    regular, playoffs = store._load("regular"), store._load("playoffs")
    played_for = set(zip(regular.PLAYER_ID, regular.SEASON, regular.TEAM_ID))
    playoffs_for = set(zip(playoffs.PLAYER_ID, playoffs.SEASON, playoffs.TEAM_ID))
    key = pd.Series(list(zip(players.PLAYER_ID, players.SEASON, players.TEAM_ID)), index=players.index)
    _section("player rows not on that team that season", players[~key.map(played_for.__contains__)][show])
    _section("Finals MVPs not in that postseason for that team",
             players[(players["award"] == "MVPFinals") & ~key.map(playoffs_for.__contains__)][show])
    rookies = players[players["award"].isin(["Rookie", "All-RookieTeams"])]
    first_season = regular.groupby("PLAYER_ID")["SEASON"].min()
    _section("rookie awards outside the player's first season in the logs",
             rookies[rookies["PLAYER_ID"].map(first_season) != rookies["SEASON"]][show])

    mismatched, ballots = [], {}
    for _, row in df[df["award"].isin(FIRST_PLACE_WEIGHTS)].iterrows():
        weights = weights_for(row["award"], row["season"])
        votes = row[VOTE_COLUMNS[: len(weights)]]
        if pd.notna(row["points"]) and not votes.isna().any() and row["row_type"] != "blank_ballots":
            expected = sum(v * w for v, w in zip(votes, weights))
            if abs(expected - row["points"]) > 1e-6:
                mismatched.append({**row[show].to_dict(), "from_ballots": expected})
    _section("points that don't add up from the ballot breakdown", pd.DataFrame(mismatched))

    # An "others" row stands for others_count players with that many votes each.
    ballots = (df["votes_1st"] * df["others_count"].fillna(1).astype(float)).groupby(vote).sum(min_count=1)
    per_vote = df.groupby(vote).agg(points_max=("points_max", "first"))
    per_vote["ballots"] = ballots
    per_vote = per_vote[per_vote.index.get_level_values(0).isin(FIRST_PLACE_WEIGHTS)].dropna()
    per_vote["expected"] = [b * weights_for(a, s)[0] for (a, s, _), b in zip(per_vote.index, per_vote["ballots"])]
    off = per_vote[(per_vote["expected"] - per_vote["points_max"]).abs() > 0.05].reset_index()
    _section("points_max that isn't ballots x first-place points", off)

    ranked = df[df["rank"].notna() & df["points"].notna() & ~df["award"].isin(TEAM_AWARDS)
                & (df["row_type"] != "blank_ballots")]
    by_points = ranked.groupby([ranked["award"], ranked["season"], ranked["conference"].fillna("")])["points"] \
        .rank(method="min", ascending=False)
    _section("ranks that don't follow points", ranked[by_points != ranked["rank"]].assign(
        by_points=by_points.astype(int))[show + ["by_points"]])

    share = df["points"] / df["points_max"]
    _section("shares over 1", df[share > 1 + 1e-9][show + ["points_max"]])

    still = []
    for (award, season, name), values in KNOWN_ERRORS.items():
        hit = df[(df["award"] == award) & (df["season"] == season) & (df["source_name"] == name)]
        for column, value in values.items():
            current = hit[column].iloc[0] if len(hit) else value
            if pd.isna(current) or current != value:
                still.append({"award": award, "season": season, "source_name": name,
                              "column": column, "is": current, "should_be": value})
    _section("known errors still in the file", pd.DataFrame(still))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("award_voting.parquet")
    check(pd.read_parquet(path), NBADataStore.from_config("NBA"))
