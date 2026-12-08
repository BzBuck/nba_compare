"""
Run from the project root (the folder this file lives in):

    cd "/Users/blakebuckner/Documents/Code/nba_compare"
    python smoke_test.py

Confirms: the parquet files resolve via config.py (by default fetched from
the Hugging Face dataset and cached locally), SEASON_ID parsing works on the
real data, award voting and player bios line up with it, and the
comparison, league table and viz pipelines run end to end.
"""
from nba_compare import PlayerSpan, NBADataStore, compare_spans, viz, config

store = NBADataStore.from_config()
print("data source:", config.describe_source())

# 1. Confirm the parquet files are actually loading and columns match.
matches = store.find_player_id("stephen curry")
print("player lookup:")
print(matches)

if matches.empty:
    raise SystemExit("No matches found — check the data source printed above.")
if len(matches) > 1:
    print(f"\nWarning: {len(matches)} matches found, using the first. "
          f"Narrow your search string if this isn't who you want.")

player_id = matches.iloc[0].PLAYER_ID
player_name = matches.iloc[0].PLAYER_NAME

# 2. Confirm SEASON_ID parsing works on your real data.
seasons = store.seasons_played(player_id)
print(f"\nseasons found for {player_name}:", seasons)

# 3. Run an actual comparison: full career vs. a specific season.
spans = [
    PlayerSpan.career(player_id, player_name, seasons),
    PlayerSpan.single_season(player_id, player_name, seasons[-1]),
]
result = compare_spans(spans, store)

print("\n--- summary (RS vs Playoffs) ---")
print(result.summary().to_string(index=False))

print("\n--- per-game, regular season ---")
print(result.wide_table("regular", "per_game").round(2))

# 4. Confirm the league table builds: every player that season, one row each.
from nba_compare.league import LeagueQuery, league_rows, family_values, families_for, build_league_table

stats = ["GP", "PTS/G", "TS%", "USG%"]
rows = league_rows(store, LeagueQuery("NBA", (seasons[-1],), "regular", "player", min_games=10))
parts = {f: family_values(rows, f) for f in families_for(stats, {})}
league_table = build_league_table(rows, parts, stats, {}).sort_values("PTS/G", ascending=False)
print(f"\n--- league table, {len(league_table)} players (top 5 by PTS/G) ---")
print(league_table.head(5).round(3).to_string(index=False))

# 4b. Game rows: every game that season ranked by PTS, only the top 5 built.
from nba_compare.league import GameRank, family_applies
game_query = LeagueQuery("NBA", (seasons[-1],), "regular", "game", rank=GameRank("PTS/G", 5))
game_rows = league_rows(store, game_query)
parts = {f: family_values(game_rows, f) for f in families_for(stats, {}) if family_applies(f, game_query)}
best_games = build_league_table(game_rows, parts, stats, {})
print(f"\n--- best games by PTS, top 5 of {game_rows.games_kept:,} ---")
print(best_games.round(3).to_string(index=False))
assert len(best_games) == 5 and best_games["PTS/G"].is_monotonic_decreasing, "game rows didn't rank"

# 4c. Stat conditions: only the rows whose own numbers pass, every other
# column computed for just those.
from dataclasses import replace
from nba_compare.league import StatCondition, condition_families, meet_conditions
conditioned = replace(rows.query, conditions=(StatCondition("PTS/G", "≥", 25),))
condition_parts = {f: family_values(rows, f) for f in condition_families(conditioned)}
scorers = meet_conditions(rows, conditioned, condition_parts)
parts = condition_parts | {f: family_values(scorers, f) for f in families_for(stats, {}) - set(condition_parts)}
scorers_table = build_league_table(scorers, parts, stats, {})
print(f"\n--- {len(scorers)} of {len(rows)} players at 25+ PTS/G ---")
assert 0 < len(scorers) < len(rows) and (scorers_table["PTS/G"] >= 25).all(), "stat conditions didn't apply"

# 4d. Each-game conditions: PTS/G >= 30 judged per game keeps only the
# 30-point games, so every row's PTS/G is at least 30.
per_game = replace(rows.query, game_conditions=(StatCondition("PTS/G", "≥", 30, per_game=True),))
big_games = league_rows(store, per_game)
big_table = build_league_table(big_games, {"box": family_values(big_games, "box")}, ["GP", "PTS/G"], {})
print(f"\n--- {len(big_table)} players with 30-point games, PTS/G over just those games ---")
assert len(big_table) and (big_table["PTS/G"] >= 30).all(), "each-game conditions didn't apply"

# 5. Confirm award voting loads and lines up: Curry's 2015-16 was the only
# unanimous MVP (share 1.000) -- and it counts in his playoff column too.
from nba_compare.table import build_stat_table
curry = int(store.find_player_id("stephen curry").iloc[0].PLAYER_ID)
awards = build_stat_table(
    compare_spans([PlayerSpan.single_season(curry, "Curry", 2015)], store),
    "playoffs", ["MVP", "MVP Shares", "MVP Best Finish"],
).iloc[:, 0]
print("\n--- awards, Curry 2015-16 playoffs ---")
print(awards.to_string())
assert awards["MVP"] == 1 and abs(awards["MVP Shares"] - 1) < 1e-9, "award voting didn't line up"

# 5b. Confirm the player bios and positions line up: Curry's 2015-16 season
# age is 27 (born March 1988), he's 6-2, mostly a point guard -- and "same
# ages only" keeps a 2015-16 Curry next to only LeBron's age-27 season.
from nba_compare.filters import GameFilter
bio = build_stat_table(compare_spans([PlayerSpan.single_season(curry, "Curry", 2015)], store),
                       "regular", ["Age", "Height", "PG%"]).iloc[:, 0]
print("\n--- bio, Curry 2015-16 ---")
print(bio.round(1).to_string())
assert 27 < bio["Age"] < 28.5 and bio["Height"] == 74 and bio["PG%"] > 50, "player bios didn't line up"
lebron = 2544
same = compare_spans([PlayerSpan.single_season(curry, "Curry", 2015),
                      PlayerSpan.career(lebron, "LeBron", store.seasons_played(lebron))],
                     store, GameFilter(same_ages=True))
assert same.age_window == (27, 27) and same.aggregates[1]["filter_counts"]["seasons"][0] == 1, "same ages didn't apply"

# 6. Confirm figures build and open one in the browser.
fig = viz.grouped_bar(result, stats=["PTS", "AST", "REB", "STL", "TOV"], season_type="regular")
fig.show()

print("\nAll checks passed.")