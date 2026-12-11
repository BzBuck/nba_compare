# nba_compare

Compares NBA and WNBA players across arbitrary time spans — full careers,
single seasons, or custom ranges — including regular season and playoff
stats, usage, per-possession rates, team context, and game-to-game
consistency, side by side. Rows can be single players or teammate duos,
restricted to the games two sides played against each other, and drawn
from either league or both at once. A second view, the **league table**,
lists every player in a league for a season or range of seasons, one
sortable row each, with the same stats, formulas and filters.

The core idea: the unit being compared is a **span** (one player + one set
of seasons), not a "player." That's what lets you compare two different
players, two different eras of the *same* player, or any mix, through the
exact same code path.

## Setup

```bash
cd nba_compare
pip install -r requirements.txt
```

That's the whole setup — there's no data to download by hand.

## Where the data comes from

Four parquet game-log files per league, plus the NBA's award voting, are
pulled from the Hugging Face dataset
[BBuckz/basketball-encyclopedia](https://huggingface.co/datasets/BBuckz/basketball-encyclopedia),
from its `nba/` and `wnba/` folders (same schema, `wnba_` prefix):

| logical name    | file                                 |
|-----------------|--------------------------------------|
| `regular`       | `nba_gamelogs.parquet`               |
| `playoffs`      | `nba_playoffs_gamelogs.parquet`      |
| `team_regular`  | `nba_team_gamelogs.parquet`          |
| `team_playoffs` | `nba_team_playoffs_gamelogs.parquet` |
| `awards`        | `nba_award_voting.parquet` (NBA only — `config.LEAGUE_ONLY`) |
| `players`       | `nba_players.parquet` (NBA only): birthdate, height, weight, listed position |
| `player_positions` | `nba_player_positions.parquet` (NBA only): position each season, % of minutes at each position from 1996-97 |

A file sitting in the project root is **staged**: it's read instead of the
Hub's copy, so a new file can be used in the app before it's pushed. That's
its dataset name, or for the award voting, `award_voting.parquet`
(`config.STAGED_NAMES`). Remove it after uploading, or the app keeps reading
the local one. `scripts/check_award_voting.py` checks the award file against
the game logs and its own arithmetic before it goes up (see "Awards" below):

```bash
python scripts/check_award_voting.py
hf upload BBuckz/basketball-encyclopedia award_voting.parquet nba/nba_award_voting.parquet --repo-type dataset
```

Each file is downloaded on **first use** and then served from the local
Hugging Face cache (`~/.cache/huggingface`, or wherever `HF_HOME` points),
so only the first run of a fresh machine waits on the network — and once a
file is cached, it loads even with no connection. The download is lazy per
file, not all four up front: a comparison that never opens the playoff tabs
never fetches the playoff logs, and a session that never picks WNBA (or
Both) never fetches any WNBA file. `NBADataStore.from_config()` itself does no
I/O at all.

To publish new data, push it to the dataset repo; clients pick it up on
their next cold start. Nothing in this project needs to change.

The two player files are built from Basketball-Reference by
`scripts/build_player_bio.py`, which writes them staged into the project
root and prints a report of anything that didn't line up. It only requests
pages per letter or per season (about 100 in all, one every 4 seconds), and
caches each page in `~/.cache/nba_compare/bbref`, so a rerun fetches
nothing new. `--refresh` re-fetches the season in progress:

```bash
python scripts/build_player_bio.py --refresh
hf upload BBuckz/basketball-encyclopedia nba_players.parquet nba/nba_players.parquet --repo-type dataset
hf upload BBuckz/basketball-encyclopedia nba_player_positions.parquet nba/nba_player_positions.parquet --repo-type dataset
```

BBRef's player IDs (`jamesle01`) are matched to the game logs' `PLAYER_ID`
through Wikidata, which records both for nearly every player. Anyone it
doesn't link, usually a current rookie, is matched on name plus seasons
played. `MANUAL_IDS` and `MANUAL_BIO` in the script cover the rest, each
with its source.

### NBA, WNBA, or both

The **League** picker at the top of the app searches NBA players, WNBA
players, or both at once — so an NBA player can sit in the same table as a
WNBA player. Each league gets its own `NBADataStore`
(`NBADataStore.from_config("WNBA")`), and `compare_spans(spans, {"NBA": ...,
"WNBA": ...})` reads every span from its own league's store. That matters
because everything league-wide is keyed by season: percentiles, relative
shooting, standings and playoff structure for a WNBA row are measured
against the WNBA only. Pace is per 48 minutes in the NBA and per 40 in the
WNBA; per-game numbers aren't adjusted, so compare /36 or /100 across
leagues.

Two WNBA data gaps (team minutes and team turnovers recorded as `0` in the
early seasons) are repaired on load — see "Per 100 possessions" below.

### Overriding the source

Both of these are optional environment variables, read by
[`config.py`](nba_compare/config.py):

```bash
# read the parquet files out of a local folder instead of the Hub --
# offline work, or testing a rebuild before it's pushed. The folder can hold
# nba/ and wnba/ subfolders, or one league's files loose.
export NBA_COMPARE_DATA_DIR="../NBA Encyclopedia/data"

# pull a branch, tag, or commit sha other than main -- pin a sha when a
# run has to be reproducible against one version of the data
export NBA_COMPARE_HF_REVISION=main
```

The override folder is expected to use the same filenames the Hub repo does.
`HF_TOKEN` and `HF_HOME` are read by `huggingface_hub` itself; a token is
only needed if the dataset is ever made private.

### The season in progress: importing play-by-play

The dataset only changes when it's pushed, so the season being played
isn't in it. The **Import play-by-play** sidebar section adds those games
from the NBA Encyclopedia's flattened play-by-play (`process_pbp.py`'s
`pbp_<season>.csv`, one row per action with the ten players on court in
`HOME_1`..`HOME_5` / `AWAY_1`..`AWAY_5`). Upload the file and press
**Import games**; every view then has the new games: the season appears in
the season sliders and the league table, and league averages, percentiles,
standings and Win Shares are computed with it.

[`pbp_import.py`](nba_compare/pbp_import.py) builds each game's box score
from the actions, in the dataset's own schema: counting stats from the
plays, minutes and plus-minus from the lineup columns, team lines from the
player lines plus team turnovers (team rebounds stay out, as in the team
logs). The counting rules are `process_pbp.py`'s. Checked against the
official box scores of the first 248 games of 2026-27, every player line
matches except 5 stats in scorer corrections (the same 5 `process_pbp.py`
reports), plus-minus matches in every line, and minutes are within a second.

- **Kept between runs**: imports are saved to `imported/` in the project
  root (git-ignored) and loaded on every start. Re-importing merges: a game
  in both replaces the saved one, so uploading the whole season file each
  day refreshes it, and a file of one night's games adds them.
  **Remove imported games** deletes them all.
- **The dataset wins**: a game the dataset has is always read from it, and
  the imported copy is ignored. Once a season is pushed, its official box
  scores take over without anything to remove.
- **Names**: a player already in the dataset keeps their dataset name. The
  feed only carries initials, so a player new this season, like a rookie,
  shows as "A. Dybantsa" until the season is pushed.
- **Which games**: the league and season type come from the `GAME_ID`.
  Regular season and playoff games are imported, NBA and WNBA alike.
  Preseason, All-Star, play-in and NBA Cup final games have no file in the
  dataset, so they're skipped, and the import says how many were.
- **Size**: a full season runs about 260 MB as CSV, so
  `.streamlit/config.toml` raises Streamlit's upload limit to 1 GB. A
  gzipped CSV (`.csv.gz`, about 1/8 the size) or a parquet copy also works.

## Interactive UI

```bash
streamlit run app.py
```

- **View** at the top: **Compare players** (everything below) or **League
  table** — every player in one league, one row each, sortable by any stat.
  See "League table" below. Switching back and forth keeps both views' setup.
- **League picker** (NBA / WNBA / Both) at the top — which league's players
  the search covers. **Both** lets an NBA and a WNBA player share a table;
  see "NBA, WNBA, or both" above.
- **Search and add players** by typing part of a name; add as many
  player+span rows as you want, including multiple spans of the same
  player (e.g. "prime LeBron" vs. "current LeBron"). **Drag to reorder**
  which column each one appears in across every table (box score, round
  comparisons, series listing) — requires giving spans with the same
  default name distinct labels first, since dragging can't tell apart two
  identically-named columns.
- **Duo mode**: each row can be a single **Player** or a **Duo** — two
  teammates compared as their *combined* numbers for the games they
  actually shared on the floor together, not their individual careers
  added up. A game only counts if both players logged real minutes in it
  (see "Duo mode" below for exactly what that means and how it interacts
  with usage% and playoff series records).
- **Head-to-head toggle**: with exactly two rows (players or duos), only
  count the games the two sides played *against* each other — both columns
  are built from the same games, and W/L becomes the head-to-head record.
  See "Head-to-head" below.
- **Game filters**: optionally count only the games that pass conditions
  you set — close games, games against top-8 seeds or winning teams,
  nights with 30+ minutes, road wins, overtime games, specific opponents,
  games against a chosen player, games against the eventual champion —
  combined freely, for every row at once. See "Game filters" below.
- **Season range slider** per span (single season, a few years, or full
  career), plus independent toggles for regular season / playoffs.
- **Stat presets**: one click swaps the table to a themed set of rows —
  Traditional, Totals, Per 36, Era-adjusted, Efficiency, Advanced, Team
  impact, Playoff résumé, Consistency — and you can save your own current
  selection as a preset. See "Stat presets" below.
- **Customize stats shown**: pick exactly which stats appear from the full
  catalog below (box score, per-100, usage, team and opponent box scores,
  consistency, percentiles, your own custom formulas), then **drag to
  reorder** them.
- **Custom stat formulas**: sidebar form to define your own stat as a
  formula over existing ones, using the exact stat labels shown in the
  table — e.g. `PTS/G / USG Vol/G` for points per used possession — with
  its own decimal places and a "lower is better" flag for highlighting.
  See "Custom formulas" below for the full variable list and what's
  actually allowed in an expression.
- **Save / Load setup**: sidebar section to save your current players
  and duos, seasons, league, head-to-head setting, stat selection, custom
  formulas and saved presets as a code (or file) you can paste back in
  later, in a different session, after the app's code has changed. See
  "Save / Load" below for why this is safe against future edits.
- **Import play-by-play**: sidebar section to add the season in progress,
  which the dataset doesn't have yet, from a play-by-play file. See "The
  season in progress" above.
- **Playoff series breakdown**: expander below the tables with two views —
  **Round-by-round comparison** (rows=stats, columns=spans, best value
  highlighted — same visual style as the main box score table, one
  section per round, so you can directly compare e.g. every span's
  combined Finals performance) and **By player** (each span's series
  listed chronologically). Season/Round/Opponent/Result are always
  shown in the "By player" view; everything else (GP, W, L, and any box
  score stat, plus Home Court and the approximate Seed) is toggleable and
  drag-reorderable — the same picker feeds both views. See "Playoff depth
  & series" below.

Results render as a Stathead-style table — one row per stat, one column
per span, best value in each row highlighted green and (with 3+ columns
being compared) worst highlighted red — split into separate Regular
Season and Playoffs tables. With exactly 2 columns, worst is never
highlighted, since it'd just be "not green" shown louder; ties at either
extreme aren't highlighted either. Short explanatory notes appear under the
tables for whichever stat families are showing (/100, /75, CV%, %ile,
Team/Opp, head-to-head, mixed leagues).

## Quick test (no UI)

```bash
python smoke_test.py
```

Prints the data source it resolved, then confirms the files load,
`SEASON_ID` parsing works on real data, and the comparison, league table
and chart pipelines run end to end.

## Folder layout

The project is self-contained — the data lives on the Hub (see "Where the
data comes from"), not in a sibling folder.

```
nba_compare/                        <- project root, cd here to work
    ├── nba_compare/                <- the importable package
    │   ├── __init__.py
    │   ├── models.py                PlayerSpan, DuoSpan
    │   ├── data.py                  NBADataStore -- loads/joins parquet
    │   ├── compare.py               stat computation + N-way comparison
    │   ├── box.py                   box-score sums that skip unrecorded games
    │   ├── table.py                 Stathead-style table + stat catalog
    │   ├── presets.py               built-in stat presets + their formulas
    │   ├── playoffs.py              series/round/championship identification
    │   ├── percentiles.py           league percentile ranks per season
    │   ├── formulas.py              safe evaluator for custom formulas
    │   ├── filters.py               optional game filters (close games, vs. top seeds, ...)
    │   ├── league.py                league table: every player's row, priced per stat family
    │   ├── session_config.py        save/load format for app setups
    │   ├── players.py               player search helper for the UI
    │   ├── awards.py                award voting lookups (MVP, ROY, Finals MVP, ...)
    │   ├── pbp_import.py            game logs built from play-by-play (season in progress)
    │   ├── viz.py                   Plotly charts (library-level, see below)
    │   └── config.py                where the parquet files come from, per league
    ├── app.py                       Streamlit UI, run this
    ├── .streamlit/config.toml       raises the upload limit for play-by-play files
    ├── imported/                    play-by-play imports (made by the app, git-ignored)
    ├── smoke_test.py                quick end-to-end check
    ├── scripts/
    │   ├── check_award_voting.py    checks the award file before it goes up
    │   └── build_player_bio.py      builds the player bio + position files from Basketball-Reference
    ├── requirements.txt
    └── README.md
```

The package and the project root share the name `nba_compare` on purpose —
that's what lets `from nba_compare import ...` resolve when you run scripts
from the project root, with nothing to install or put on the path.

## Stat catalog

Everything below lives in `table.STAT_DEFS`, one dict entry per row, so
adding/renaming a stat is a one-line change in `table.py`. All are
toggleable/reorderable in the app; the • ones are on by default.

In the rendered table, a small superscript number on a value points to a
numbered footnote under that table. Numbers are assigned per table in the
order the caveats appear, and only the footnotes a table uses are shown.
The kinds:

- **Rebuilt team data**: the value comes from team box scores rebuilt out
  of player rows. See "Per 100 possessions" below.
- **Partial plus-minus**: plus-minus wasn't recorded before NBA 1996-97 or
  WNBA 2008, so `+/-` and `+/- Std Dev` for a span reaching earlier are
  averaged over only the later games. The footnote gives each span's count,
  e.g. Jordan's career is 306 of 1,072. A span with none recorded shows `—`
  instead.
- **Partial box score** — the early game logs' gaps. See "Games with
  unrecorded stats" below.

### Games with unrecorded stats

The game logs before the 1970s are full of holes: minutes for most games
before the mid-1960s (and none at all before 1951-52), field goal attempts,
rebounds and assists for some, and the offensive/defensive rebound split,
steals, blocks and turnovers for part of 1977-82. A missing value is
*unrecorded*, not zero, so:

- **Every average is over the games that recorded it.** Elgin Baylor's
  1961-62 has minutes for 11 of his 48 games: MIN/G is 43.7 over those 11
  (Basketball-Reference: 44.4), not 10.0 over all 48. That also kept his
  PTS/36 over 100; it's now 31.5. Larry Bird's 1979-86 ORB/G and DRB/G
  (rebound split missing in 183 of 561 games) now add up to his TRB/G
  instead of falling three short.
- **Every rate uses only games with all its parts.** FG% is FGM over FGA
  from the games with both, never makes from 48 games over attempts from 37;
  TS% needs PTS, FGA and FTA. Per-36 is the stat's per-game average over the
  minutes' (the Per 36 preset's own formula), each over the games that have it.
- **The value is footnoted** with the games it rests on ("11 of 48 games"),
  our version of Basketball-Reference underlining an incomplete total.
  Their season pages come from the official season totals, which cover every
  game, so an average over a subset can differ slightly (Baylor's AST/G is
  5.6 over the 19 games that recorded assists; officially 4.6).
- **A stat with no games recorded is `—`**, not 0 — steals before 1973-74,
  for example — and so is its percentile.

Minutes need one extra step: the logs store unrecorded minutes as `0`, not
blank. On load, a `0` becomes blank wherever that team's player minutes for
the game don't add up to a full game (`data._blank_unrecorded_minutes`); a
modern player in for a few seconds still logs a real 0. The same rule covers
percentiles, league averages, per-100, usage, playoff series breakdowns and
game filters: a game whose minutes weren't recorded fails a `MIN ≥ 30`
condition rather than passing `MIN ≤ 20`, and a season qualifier's MIN/G is
over the games with minutes. Duo and head-to-head mode still need both
players' minutes (10+ each), so they can't count a game whose minutes went
unrecorded.

**Box score** — •GP, •W, •L, •MIN/G, •PTS/G, •TRB/G, ORB/G, DRB/G, •AST/G, •STL/G,
•BLK/G, •TOV/G, •PF/G, •+/-

**Shooting** — FGM/G, FGA/G, 3PM/G, 3PA/G, FTM/G, FTA/G, •FG%, •3P%, •FT%, •eFG%, •TS%, •TSA/G (true shot attempts =
FGA + .44·FTA, i.e. usage without the turnovers), rFG%/r3P%/rFT%/reFG%/rTS%
(each rate minus the games-weighted league average for the same season(s)
— see "Relative shooting" below)

**Per 100 possessions** — PTS/100, TRB/100, ORB/100, DRB/100, AST/100,
STL/100, BLK/100, TOV/100, PF/100, FGM/100, FGA/100, 3PM/100, 3PA/100,
FTM/100, FTA/100, Poss/G (the player's own estimated possessions per game).
Off by default, like /36. See "Per 100 possessions" below for the method and
the era limits.

**Usage** — •USG%, •USG Vol/G (raw plays used per game, not a %), MIN%
(share of the team's total floor time this player occupied)

**Team context** — Team Poss/G, Team Pace (real two-team pace
formula, not a single-team estimate — see below), Team ORtg, Team DRtg,
Net Rtg (ORtg − DRtg), Team MOV (plain, un-pace-adjusted average scoring
margin), Team W%, Avg Seed (approx) (regular-season-only average of the
same approximate conference seed used in the playoff series breakdown —
see "Playoff depth & series" below for its caveats)

**Team & opponent box score** — Team MIN/G, then the full box line per game
for the player's team and its opponents over the span's games: Team/Opp
PTS/G, TRB/G, ORB/G, DRB/G, AST/G, STL/G, BLK/G, TOV/G, PF/G, FGM/G, FGA/G,
3PM/G, 3PA/G, FTM/G, FTA/G. Labeled like the player's own rows ("Team AST/G"
next to "AST/G") so formulas such as AST% read the way Basketball-Reference
writes them. Each is averaged over the games that have it recorded; a column
rebuilt from player logs gets its own rebuilt-data footnote.

**League averages** — Lg MIN/G, Lg PTS/G, Lg TRB/G, Lg ORB/G, Lg DRB/G,
Lg AST/G, Lg STL/G, Lg BLK/G, Lg TOV/G, Lg PF/G, Lg FGM/G, Lg FGA/G,
Lg 3PM/G, Lg 3PA/G, Lg FTM/G, Lg FTA/G, Lg Pace, Lg ORtg, Lg DRtg. The
average team's box score per game (and pace and ratings, figured the same way
as Team Pace and Team ORtg/DRtg) over the whole
league for the span's seasons, weighted by the span's games in each season —
the same weighting as relative shooting, and never narrowed by a game filter.
Lg ORtg and Lg DRtg are always equal — across a whole league every point
scored is a point allowed — but both names exist so `Team ORtg - Lg ORtg` and
`Lg DRtg - Team DRtg` read as written. Like the team ratings, they're blank
before 1977-78 (no turnovers recorded) and rest on rebuilt lines through 1984.
Mainly raw material for formulas (`Team Pace / Lg Pace`, league shooting as
`Lg FGM/G / Lg FGA/G`, PER-style league adjustments), so these rows — and
any formula row whose label starts with `Lg ` — are never highlighted
best/worst. League TS% comes as the `Lg TS%` preset formula (in the
Efficiency preset): `Lg PTS/G / (2 * (Lg FGA/G + 0.44 * Lg FTA/G))`.

**Consistency** — MIN/PTS/TRB/AST/STL/BLK/TOV/3PM/FGM/FTM/TSA/Usage
Vol/TS% CV% (coefficient of variation — see below), plus
MIN/PTS/TRB/AST/STL/BLK/TS% Floor (P10), (P25) and (P75)

**Other** — +/- Std Dev

**Playoff depth** — Championships, Finals Apps, Series W, Series L, Best
Round Reached, Playoff Seasons, Series Missed (Injury) (all span-level
aggregates — see "Playoff depth & series" below for how these are derived)

**League percentiles** — PTS/TRB/AST/STL/BLK/TOV/FG%/3P%/FT%/eFG%/TS% %ile
(see "League percentiles" below)

**Awards** — for each voted award (MVP, ROY, DPOY, 6MOY, MIP, Clutch POY):
the count won plus Shares, 1st Shares and Best Finish (e.g. MVP, MVP Shares,
MVP 1st Shares, MVP Best Finish); Finals MVP, Conf Finals MVP, Cup MVP; for
each team selection (All-NBA, All-Defense, All-Rookie): the count plus 1st
and Shares (e.g. All-NBA, All-NBA 1st, All-NBA Shares) (NBA only; see
"Awards" below)

Presets add more rows on top of these — /36, /75, totals, AST%, TRB%, GmSc
and so on — as formulas rather than built-ins; see "Stat presets" below.

### What CV% actually means

Each stat's CV% is independent — a player's scoring volatility says
nothing about their rebounding volatility, so these are never combined
into one number. CV% = (game-to-game standard deviation ÷ mean) × 100. It
converts "points of swing" into "percent of a player's own average that
they swing by," so a 30-PPG star and a 10-PPG role player become directly
comparable on the same scale — lower means more predictable output game
to game. It's computed per stat independently, and isn't meaningful for
stats that can be zero or swing negative (plus-minus uses a raw standard
deviation instead, for that reason).

### What "Floor (P10)" means

The 10th percentile of the game log, not the true minimum. A single fluky
game (early exit, garbage-time line) shouldn't define "what to expect on
a bad night" — the floor means "about 1 game in 10 is this bad or worse,"
which is a more realistic idea of a bad-night baseline.

`(P25)` and `(P75)` are the 25th and 75th percentiles of the same game log:
the middle half of a player's games falls between them, so P25 is a typical
off night and P75 a typical good one.

### What "relative shooting" (rFG%, r3P%, rFT%, reFG%, rTS%) means

Each shooting rate minus the games-weighted league average for that exact
same set of seasons — e.g. `rTS%` of `+.032` means 3.2 percentage points
better than the league average across the seasons this span covers.
League averages are computed from every game that season (totals summed,
rate computed once — same convention used everywhere else here), not
just qualifying players. Unlike percentiles (below), this is meaningful
for a **Duo** span too, since it's plain subtraction against a league
baseline rather than a rank against a distribution of individual players.

### Per 100 possessions — and the rebuilt-data footnote

`/100` rows are Basketball-Reference's "Per 100 Poss": the stat per 100 team
possessions the player was on the floor for. A box score never records how
many possessions a player was out there for, so it's the standard estimate —
the team's possessions over these exact games, prorated by the share of the
team's floor time he occupied:

```
team_poss   = FGA − OREB + TOV + .44·FTA      (summed over the span)
player_poss = player_MIN × team_poss / (team_MIN / 5)
per_100     = 100 × stat / player_poss
```

`team_MIN / 5` converts the team's player-minutes (~240 in the NBA, ~200 in
the WNBA) into minutes of game
clock, so `team_poss / (team_MIN/5)` is possessions per minute of game clock
— **this team's own measured pace over these exact games**, not a league
constant and not an era assumption. The one assumption is that the team ran
at its full-game pace while this player was on the floor, which is the same
assumption Basketball-Reference makes for its per-100 table.

That assumption is the whole reason these rows say something `/36` can't:
per-36 is blind to pace, so it reads a 107-possession 1980 Lakers game and a
90-possession 1991 Bulls game as the same amount of playing time.

**Why there's no constant-pace fallback.** The tempting shortcut for the old
seasons is to plug in a fixed league or era pace. Don't: per-100 then becomes
per-36 multiplied by a constant, which adds exactly zero information while
*looking* like a possession adjustment. It also isn't standard —
Basketball-Reference declines to publish pace before 1973-74 for the same
reason. Where the possessions can't be estimated, these rows show `—`.

**Era coverage, and the footnote.** The team logs only carry FGA/FTA/TOV/OREB from
**1985** onward. Before that they're empty, which would blank out every
per-100 row (and Pace/ORtg/DRtg, as it always has). But the *player* logs
reach further back for some of those columns, so where the official team line
is missing, it's rebuilt by summing every player row in that game — see
`data._reconstructed_team_lines`. A column is only rebuilt when every player
row in the game has it, and only when the summed player minutes match the
official team minutes (which is how a partial roster gets rejected, and how
overtime games pass automatically).

| Seasons | Source | Footnoted |
|---|---|---|
| NBA 1985– | official team box scores | no |
| NBA 1977–1984 | rebuilt from summed player rows | yes |
| NBA –1976 | not computable at all | shows `—` |
| WNBA 1997, 2000, 2003 | team turnovers rebuilt from summed player rows | yes |
| WNBA, every other season | official team box scores | no |

The WNBA team logs record team turnovers as `0` for every game of 1997, 2000
and 2003; since no team plays a turnover-free game, those zeros are treated
as missing and rebuilt like the NBA's gaps. The WNBA team logs also carry
team minutes of `0` for 1997–2003 (scrambled through 2004); those are
replaced by the players' summed minutes where they add up to a full game —
see `data._repair_team_minutes` and `data._blank_unrecorded_team_zeros`. Without that, USG%, per-100 and pace would
divide by zero for the league's first seasons.

Anything resting on a rebuilt line gets a footnote number next to it in the
table. Two reasons it's a caveat and not just a footnote of pedantry:
coverage inside 1977-1984 is partial (roughly 35% of games in the thinnest
seasons up to ~93% in 1983) and clusters by team, and team turnovers that
aren't charged to any individual player are missing from the sum, which makes
rebuilt possessions run about 0.6% light. Checked against 2020, where these
sums reproduce official team FGA/FTA/OREB/PTS exactly.

Nothing before 1977 is recoverable from any source here: turnovers weren't
recorded (nor offensive rebounds before 1973-74), and without them there is
no possession estimate to make. Wilt's 1971-72 shows `—` on every /100 row —
correctly.

The star is only ever applied to rows that actually come out of the team box
score (`/100`, `Poss/G`, `USG%`, `MIN%`, `USG Vol/G`, and the Team
Pace/ORtg/DRtg/Net Rtg/PTS/Poss rows). A player's own `PTS/G` is official in
every season and never gets marked. `Team MOV` isn't marked either — it needs
only team and opponent points, which the official logs have back to 1946, so
it's computed off its own looser subset and is never an estimate.

**Duo spans** behave for `/100` exactly as they already do for `/36`: summed
stats over summed possessions is a minutes-weighted blend of the two players'
rates, not their combined output. `Poss/G` for a duo is likewise both
players' possessions added, the same way `MIN/G` is.

### Team ORtg / DRtg / Pace — what's real here, and what isn't

**Team-level** ORtg/DRtg/Pace are computed properly. ORtg = 100 × team
points ÷ team possessions; DRtg = 100 × opponent points ÷ opponent
possessions (needs the actual opposing team's box score for that game,
joined by `GAME_ID`). Possessions use the standard single-team estimate
(FGA − OREB + TOV + .44·FTA) applied to each side separately. Pace uses
the standard formula — both sides' possessions, normalized to one
regulation game via the team's actual minutes played (accounting for
overtime): `G × ((team_poss + opp_poss) / (2 × (team_MIN / 5)))`, where
`G` is 48 in the NBA and 40 in the WNBA (`config.GAME_MINUTES`), so each
league's pace reads on its own familiar scale.

These used to come back blank for every season before 1985, since the team
logs have no possession columns that far back. They now fill in for roughly
1977-1984 from rebuilt team lines, footnoted — see "Per 100
possessions" above.

**Individual (player-level) ORtg/DRtg are NOT implemented.** The real
Dean Oliver formula chains together roughly 15 intermediate terms (a
"qualified assist" estimate, team rebound rates, opponent defensive
rebounding, etc.), and small implementation mistakes produce numbers that
look plausible but are wrong. Rather than ship something unvalidated,
this was intentionally left out — ask if you want it built as its own
task, validated against known Basketball-Reference values before trusting it.

### Playoff depth & series

There's no bracket/schedule data source here — series, rounds, and
championships are all inferred from the game logs themselves:

- **Series** = a consecutive run of games against the same opponent for
  one team in one season (opponent parsed from the `MATCHUP` field, which
  the NBA stats API always writes as `"OWN @ OPP"` or `"OWN vs. OPP"`). A
  team never faces two different playoff opponents interleaved within one
  postseason, so this reliably separates series without needing an
  explicit round/series ID.
- **Round number** is the *league* round, not just the team's Nth series:
  walking the postseason's series in the order they start, each one is one
  round past the latest round either team has already played
  (`playoffs._league_rounds`). The two only differ when there are byes — a
  top seed skipping straight to the semifinals (NBA 1950s–60s and 1975–83,
  WNBA 2016–21) plays its first series in round 3, not round 1. Counting per
  team used to leave those seasons with no champion detected at all.
- **Round labels**: NBA seasons with 4 rounds use First Round / Conf Semis /
  Conf Finals / Finals; other NBA formats use Round N / Finals. WNBA rounds
  are named back from the Finals (Finals, Semifinals, then First/Second
  Round), since the WNBA has run 2 to 4 rounds and has had no conference
  rounds since 2016.
- **Championship detection does NOT hardcode "round 4 = Finals."** It
  looks at *every* team's playoff series that season (from the team-level
  parquet) to find the actual deepest round reached league-wide that
  year, then checks whether this team reached it and won. That keeps it
  correct even in historical formats with a different number of rounds —
  tested against a synthetic 2-round bracket where it correctly labeled
  rounds "Round 1"/"Finals" (not the standard 4-round names) and only
  flagged the true championship series, not an earlier round win.
- **Seed is a clearly-flagged APPROXIMATION**, not real seeding: it ranks
  teams by regular-season win% within a hardcoded conference table, one
  per league (`playoffs.CONFERENCES` — the leagues share abbreviations like
  CHA, MIA and SEA for different teams). WNBA seasons from 2016 on are
  ranked league-wide, since the WNBA stopped seeding by conference. It
  does **not** apply real tiebreakers (head-to-head, division record,
  etc.) and doesn't account for NBA play-in games (2020–present). Treat it
  as a rough "how good was this team" signal, not an authoritative seed
  number.
- **Home Court is exact, not an approximation** — whoever hosted Game 1
  of a series had home court advantage for the whole series, by
  definition. That's read straight from the same `MATCHUP` field already
  used for opponent detection, on the series' first game specifically.
  Verified against a synthetic bracket with a team having home court in
  one series and playing on the road in another — both cases came back
  correct.
- **Round-by-round comparison groups by round LABEL, not round number.**
  "Finals" always means the championship round, whether that season had
  4 rounds or 2 — so a span's Finals runs across different-format eras
  still bucket together correctly. If a span reached a round multiple
  times, its column shows the combined performance across every
  appearance (totals summed, then rates recomputed from those sums — not
  an average of each series' rate, which would overweight short series).
  Verified against a career-long span vs. a single-season subset of the
  same player: their one shared Round 1 appearance showed identical
  numbers, while Finals differed correctly since the career span included
  multiple Finals runs the single-season span didn't.
- **Round/championship detection uses TEAM-level games, not just the
  player's own, specifically so injuries don't cost a player their
  championship credit.** Round numbers and results come from
  `team_series_structure()` (the team's full game log, which has no gaps),
  and the player's own games are matched into that structure by
  `GAME_ID` — a round the player has zero games in still produces a
  correct record (marked `player_played: False`, shown as **(DNP)** in
  the app) instead of silently disappearing. That matters twice over: a
  missed round no longer mis-numbers every round after it, and a player
  hurt for the clinching series still gets championship credit if the
  team won it while they were on the roster. Verified against a
  synthetic case where a player only has game rows for Round 1 of a
  3-round bracket their team wins entirely — Round 2 and the Finals both
  showed up correctly labeled, and Champion was correctly `True` on the
  Finals row despite zero player games there. Before this fix, that
  player would have shown zero championships for a season their team
  actually won.
  **Known limitation**: this requires the player to have appeared in at
  least one game for that team that postseason — there's no roster data
  here, only game logs, so a player who missed an *entire* postseason for
  a team can't be picked up this way regardless of the fix.
- **Series Missed (Injury)** counts the DNP series above directly — how
  many of a span's series it got championship/record credit for despite
  having zero box score rows in that specific series.
- **Duo spans use each half's own W/L, not the team's.** `compute_series_records()`
  takes a `wl_from_player_games` flag for this — a Duo's GP/W/L columns
  come from the two players' own combined games (see "Duo mode" below),
  not the team's full series record, so games one half of the duo sat out
  don't get credited or blamed on the pair. **Result** and **Champion**
  always reflect the team's actual series outcome regardless of this flag
  — those are facts about the series, not about who played in it.

### League percentiles

Where a player's per-game value for a stat ranks among every qualifying
player in **their own league, that same season** — computed per season, never
pooled across a span, since league context (pace, 3-point rate) shifts
year to year. A span covering multiple seasons shows a games-weighted
average of that season's percentile; seasons where the player didn't meet
the minimum-games qualifier are excluded from the average entirely, not
counted as a 0.

Covers PTS, TRB, AST, STL, BLK, TOV, FG%, 3P%, FT%, eFG%, TS%. Turnovers
are inverted internally (low TOV → high percentile), so every percentile
column means the same thing: higher is always better, regardless of the
underlying stat's direction — verified against a synthetic 6-player pool
where a low-scoring, low-turnover player correctly landed with a low PTS
percentile but a *high* TOV percentile, independently of each other.

Qualifier: minimum 10 games for regular season, 1 game for playoffs
(series are short, and playoff appearance is already a relevance filter).
Adjustable via `min_games` in `percentiles.season_league_table()`.

**Not shown for a Duo span** — a percentile ranks one value against the
distribution of *individual* players in the league, so a duo's combined
per-game total would trivially read near the 100th percentile against
that same distribution. `aggregate_duo_span()` omits the `percentiles`
key entirely for duo blocks (rendering as "--" in the table) rather than
showing a misleading number. Use the relative shooting stats above
instead for a duo — they subtract a league average rather than ranking
against a player distribution, so they stay meaningful.

**Efficiency**: one grouped calculation per (season, season_type) covers
every player in the league at once (~500 players from one pass over that
season's rows) — it's not done per-player. Results are cached per
`(store, season, season_type, min_games)`, so comparing multiple players
or spans that share a season only pays that cost once. A full multi-player,
multi-season comparison including percentiles ran in well under half a
second in testing.

**Not currently covered by percentiles**: usage%, team-context stats
(ORtg/DRtg/Pace), and the consistency (CV%/Floor) stats. Adding usage%
percentiles specifically would need the team-join run for every league
player each season, not just the stats already summable straight from
player game logs — a real efficiency step up from what's here now. Ask if
you want that built.

### Awards

Awards come from the award voting file (see "Where the data comes from"),
each from its first season: All-NBA 1946-47, Rookie of the Year 1947-48,
MVP 1955-56, All-Rookie 1962-63, All-Defensive
and Finals MVP 1968-69, Defensive Player and Sixth Man 1982-83, Most
Improved 1985-86, the East/West conference finals MVPs 2021-22, Clutch
Player 2022-23 and the NBA Cup MVP 2023-24. Coach of the Year is in the file
too, but isn't a player stat.

**Season-level, in both tables.** Awards aren't computed from games; a
column gets the awards of every season its games cover. That holds in the
**playoff** table too, though the MVP is voted on the regular season — the
point is seeing an MVP season beside the playoff run that followed it (a
league table of playoff series, sorted by MVP Shares, puts the unanimous
2015-16 MVP's Finals loss right at the top). A game filter or head-to-head
that leaves no games in a season drops that season's awards; a duo's are
both players' added together.

**What the rows mean.**
- **MVP / ROY / DPOY / 6MOY / MIP / Clutch POY / Finals MVP / Conf Finals MVP
  / Cup MVP** — times won. **All-NBA / All-Defense / All-Rookie** — times
  selected to any team (the file's `team_selected`; vote-getters who missed
  every team don't count); **… 1st** — 1st-team selections.
- **Shares** (voted awards and team selections) — points won ÷ the most
  anyone could have won that year (the file's `points_max`), summed over the
  seasons: Basketball-Reference's award share. A unanimous MVP is 1.000.
- **1st Shares** (voted awards) — first-place votes ÷ ballots cast that
  year, summed the same way: a season where every voter put him first is
  1.000. Ballots are the vote's first-place votes added up, since each
  ballot names one player first.
- **Why shares and not points or votes.** Neither raw number compares across
  years. The MVP has been a one-name vote, 5-3-1, 3-2-1 and (from 1980-81)
  10-7-5-3-1, with anywhere from 69 to 247 voters; All-NBA points ran on
  scales from 0–1 (1961-62) to 18,000 (1974-75) to 645 today. So the raw
  points and vote counts stay in the file, but the stats are shares.
- **Best Finish** — best place in the voting (the file's `rank`; lower is
  better), blank if the player never got a vote.
- All-NBA voting totals aren't on record for 1950-51 and 1952-53 through
  1960-61, nor All-Rookie for 1963-64, so those seasons add selections but
  no Shares.

**Blank vs. zero.** An award shows — when none of the column's seasons fall
in its history (Jordan has no Cup MVP to win), and Shares show — for a
vote with no ballot totals on record (most ROY votes before 1963-64). A
WNBA column's awards are all —.

**Checking the file.** `scripts/check_award_voting.py` reports, without
changing anything: player rows whose ID didn't play that season for that
team (a Finals MVP: that postseason), rookie awards outside a player's first
season, points that don't add up from the ballot breakdown, `points_max`
that isn't ballots × first-place points, ranks that don't follow points,
shares over 1, and `KNOWN_ERRORS` — values found wrong against
Basketball-Reference that are still in the file (Joe Johnson's 2002
All-Rookie 2nd team: he tied Vladimir Radmanovic for the last spot and both
made it).

### Age, size & position

NBA only, from the two player files (see "Where the data comes from"). A
WNBA row shows them blank.

| Row | Means |
|---|---|
| Age | average exact age on game day over the row's games, so a single season reads about half a year past its season age |
| Height, Weight | listed height (inches) and weight (pounds), one value per career |
| PG%, SG%, SF%, PF%, C% | share of minutes at each position, weighted by minutes over the row's games |

The position shares are Basketball-Reference's play-by-play estimates.
They depend on knowing who was on the floor, which the NBA has only from
1996-97, so a row reaching earlier counts only its games since then (the
footnote says how many). A row entirely before then shows them blank.
Nothing earlier is guessed at. A duo gets its two players' averages. None
of these rows is ever highlighted, since being older or taller isn't doing
better.

Before 1996-97, all there is is a single listed position per season. The
league table shows it in its **Pos** column (for a row over several
seasons, the career listing, e.g. "G-F"). It's patchy before 1951-52.

## Duo mode

Each row in the app is either a **Player** span or a **Duo** span. A Duo
compares two teammates' *combined* numbers for the games they actually
shared on the floor together — not the two players' individual careers
added up.

- **What counts as "played together"**: same `GAME_ID` + same `TEAM_ID`
  (so they were both on the same roster for the same game), AND each
  player logged at least 10 minutes that game (`data.DUO_MIN_MINUTES`).
  A token garbage-time appearance or an early exit to injury doesn't
  count — it'd technically share a `GAME_ID`/`TEAM_ID` but isn't
  meaningful shared floor time.
- **Season picker** for a Duo shows only seasons where they were actually
  teammates for at least one qualifying game (`NBADataStore.seasons_together`)
  — narrower than intersecting each player's individual seasons played,
  which would also include seasons they were both merely active in the
  league on different teams.
- **What's summed vs. kept as-is**: counting stats (`PTS`, `REB`, `AST`,
  etc.), minutes, and plus-minus are summed across the two players'
  matching games. Game/team-level facts that are already identical for
  both players in a shared game (season, team, matchup, opponent context,
  team totals) are kept as-is rather than summed, which would double-count
  them.
- **USG% is the one stat that can't just sum the raw totals** — minutes
  is USG%'s denominator, so summing minutes first before applying the
  formula would bias the ratio. Each player's own USG% share is computed
  individually (from their own minutes/plays over the same shared games)
  and *those* are added, since usage shares are what actually combine
  additively.
- **Percentiles are omitted for Duo spans** (shown as "--") — a percentile
  ranks against the distribution of individual players, and a duo's
  combined per-game total would trivially read near the 100th percentile
  against that distribution. Relative shooting (rFG%, rTS%, etc.) stays
  meaningful for a Duo instead, since it's just subtraction against a
  league average.
- **Playoff series GP/W/L** reflect the duo's own combined record over
  games they shared, not the team's full series record — see "Duo spans
  use each half's own W/L" under "Playoff depth & series" above.
- **Both players must be from the same league** — a cross-league pair
  shows "Different leagues -- never teammates" in Both mode.

## League table

Switch **View** to **League table** for a season stats page: one row per
player, one column per stat, for every player in the league — click a
column header to sort (again to flip it). The **Rk** column numbers rows by
their position in the current sort, so it renumbers with every click, and
blank cells (a stat not recorded) always sort to the bottom. The table is an
AG Grid (`streamlit-aggrid`) rather than `st.dataframe` for exactly that:
`st.dataframe` sorts in the browser without telling the app the order, so a
rank column there would stay attached to its rows instead of renumbering.

- **One league at a time.** Every league-wide number (percentiles, league
  averages, standings) is per league, and NBA and WNBA rows in one sortable
  column would need their numbers put on one scale first.
- **Seasons**: one season by default; widen the slider for a range.
- **Rows**: **Player** combines each player's seasons in the range into one
  row (their totals and averages over it); **Season** is one row per
  player-season; **Series** (playoffs only) is one row per playoff series a
  player played in, with its Round, Opp and result (`W 4-2`) — each series
  stands on its own, so it sorts, filters and ranks like any other row. In
  a series row %ile is blank (it ranks whole seasons), and Win Shares and
  the series stats count only that series' games.
- **Game** rows are single games: one row per game a player played, with
  its Date, Opp (`@ BOS` / `vs BOS`) and Result (`W 112-104`), for finding
  the best games of a season. A season is ~26,000 player-games, far too
  many to compute every column for, so a game table loads only the **top**
  50–1,000 by the stat column it's sorted on and never computes the rest.
  **Clicking a stat's header loads that stat's best games** (a second click,
  its lowest — or for a lower-is-better stat like TOV, fewest first, then
  most); clicking Player, Date, ... just re-orders the games already
  loaded. Ranking by a box score stat — or a formula built from them, like
  Game Score — values every game in one vectorized pass, about half a
  second a season; anything else (USG%, team ratings, Win Shares) has to be
  computed for every game first, so when that would be slow the table keeps
  its current games and offers a **Rank by …** button. **Find player** and
  **Teams** narrow the games *before* the cut, so a search shows that
  player's best games rather than their share of the league's top 100, and
  **Min MIN** is that game's minutes. %ile, consistency and series columns
  are blank for a single game.
- **Stat conditions** keep only the rows whose own numbers pass — PTS/G ≥
  25, MVP Shares > 0, TS% ≥ .600, any stat or custom formula, with ≥, >, ≤
  or < — so the other columns can be sorted among just those players. Each
  is judged on the value the table shows, so a blank (not recorded, or under
  the minimums) never passes, and each condition's stat joins the table as
  a column. They also make tables *faster*: the quick conditions (box score,
  awards, ...) are checked on every row first, a slow one (Win Shares, ...)
  only on the rows they leave, and every other column only for the rows
  meeting them all — PPG ≥ 20 and OWS ≥ 8 over ten seasons computes Win
  Shares for a few hundred player-seasons, not 4,700. A slow condition with
  too many rows to check waits for an **Apply** click. For game rows the
  conditions decide which games compete for the top spots.
  - **Each game**: a switch on each condition that judges every *game*
    instead of the row. `PTS/G ≥ 25` with it on keeps only the games the
    player scored 25+ in, and every column, PTS/G included, is then built
    from just those, the way a game filter narrows games. So the table reads
    as "these players, in their 25-point games". It's applied with the game
    filter, before the row minimums. `Min GP 10` then means ten such games,
    and %ile rows go blank as under any game filter.
    - It works for anything a single game has a value for: every box score
      stat, any formula built only from them (`PTS/G + TRB/G + AST/G ≥ 40`),
      and age, size and position.
    - Stats that only exist over many games (Win Shares, percentiles,
      awards, playoff series, team ratings and usage) can't use it; the
      switch is greyed out for them.
    - It's on by default for Age, Height, Weight and the position %s. A
      row's Age is an average, so judging the row would let `Age ≥ 35`
      keep a whole ten-year span that merely averages 35.
    - Each-game and row conditions combine: the each-game ones pick the
      games, then the others judge rows built from those games. So
      `PTS/G ≥ 25 (each game)` plus `TS% ≥ .600` means shooting .600 over
      their 25-point games.
    - It's hidden for game rows, where every row is already one game.
    - Cost: a box score condition values every game, about half a second
      per season (the same pass the game rows use to rank). An age or
      position condition alone is much quicker.
- **Pos** next to the player is Basketball-Reference's position for the
  row's season, or the career listing for a row over several seasons (see
  "Age, size & position").
- **Gold rows won the title**: a player-season of a champion, a series in a
  title run, or a game for that season's champion (a Player row only when
  the table is a single season). "Won"
  is the same as the Championships stat: appearing in the champion's
  postseason.
- **Regular season or playoffs**, one at a time. Playoff series rows
  (Championships, Series W, ...) only fill in on the playoffs table, and Avg
  Seed only on the regular season one — the app says so when one is picked.
- **Min games / Min MIN/G** leave out rows below them, counted after the
  game filter — 10 games by default for the regular season and 1 for the
  playoffs, so a one-game 1.000 TS% doesn't top every rate column. A value
  built from only **some** of a row's games — Win Shares or a box-score
  stat where the old logs have gaps, plus-minus before it was recorded —
  has to meet them on its own games, or it's blank: a 15-game, 27.7-MIN/G
  row whose Win Shares rest on 2 games and 5 minutes doesn't get to rank
  them as a 4-game, 20-minute sample. (Minutes are checked where they're
  known; for a box-score gap they usually aren't, so it's games only.)
  **Find player** and **Teams** narrow the rows shown (a traded player's
  Team reads like `BKN/PHX`).
- **Same stats, presets, formulas and game filters** as the comparison —
  literally the same widgets, so a stat set or filter set up in one view is
  there in the other. Season qualifiers keep or drop each player's seasons
  one at a time; game conditions apply to every player's games.
- **Same numbers.** Every row is built by the same code as a span in the
  comparison: a player's row equals what Compare players shows for that
  player and seasons, stat for stat (checked across every built-in, both
  leagues, both season types, and with filters on). The only thing missing
  is the footnote marks (estimated / partial coverage) — add the player to
  the comparison to see which of their numbers carry one.

### Why some stats are marked ⏱

A league table is hundreds or thousands of rows, so it isn't built the way
a comparison column is. Each stat belongs to a **family** — the part of the
stat block it reads (`table.STAT_FAMILY`: box score, usage, per 100, team
ratings, team/opp box score, consistency, Win Shares, percentiles, playoff
series, ...) — and the table computes only the families its stats need, one
at a time for every row. A custom formula needs whatever its stats need.

Each family has a measured cost (`league.FAMILY_COST_MS`, per row plus per
player-season). One NBA season is about 500 rows, ten seasons split by year
about 4,800, and in round numbers:

| family | one season | ten seasons, row per season |
|---|---|---|
| box score, shooting, usage, per 100, relative shooting, league averages, percentiles, awards | under 0.5 s each | 1–4 s each |
| ⏱ team ratings, team/opp box, consistency, Win Shares | 0.8–1.5 s each | 8–15 s each |
| ⏱ playoff series (playoffs only, ~230 rows a season) | under 1 s | about 6 s |

The ⏱ families are marked in the stat picker. When the stats picked would
take more than about 5 seconds (`league.WARN_SECONDS`), the most expensive ⏱
families are **held back**: the table shows straight away with those columns
blank, and a **Load them (~N s)** button computes them. Cheap families are
never held — a big table may take a few seconds, but never shows up missing
its basic columns. Anything computed is cached, so sorting, searching or
re-picking stats afterwards is instant.

The costs are timings, so they go stale when a family's code changes —
rerun the measurement and paste its output over `FAMILY_COST_MS`:

```bash
python -m nba_compare.league
```

## Head-to-head

Turn on **Head-to-head** with exactly two rows (each a player or a duo) and
both columns are rebuilt from only the games the two sides played against
each other.

- **What counts as a meeting**: every player in both rows logged at least
  10 minutes (`data.H2H_MIN_MINUTES`), with the two rows on opposite teams.
  A duo only counts in games where both of its players qualified — the same
  rule as Duo mode.
- **Same games on both sides**: both rows use only the seasons *both* of
  their ranges cover, so neither column can include a meeting the other
  leaves out. W/L over those games is the head-to-head record.
- **Labels**: an auto label is rebuilt for the shared seasons and gains
  "vs. <opponent>"; a label you typed stays as typed.
- **Percentile rows show —** here: they rank whole seasons against the
  league and don't describe these particular games.
- **Playoff series** list only the series the two sides met in, with W/L
  from those games — the team's other series that postseason would
  otherwise show up as "(DNP)".
- Needs two rows with no player in common, from the same league — the app
  explains and falls back to the normal comparison otherwise.

## Game filters

The **Game filters** expander (under the player rows) narrows which games
every number is built from — each row, regular season and playoffs alike.
A game counts only if it passes **every** part of the filter:

- **Conditions** — any number of `field  op  value` rows (≥ ≤ > < = ≠).
  The quick-add buttons drop in the common ones (Close games `|Margin| ≤ 10`,
  Blowouts `|Margin| ≥ 20`, vs. top-8 seeds, vs. winning teams, team top-8
  seed, team .500+, 30+ minutes, back-to-backs, rested 2+ days), which you can then edit like any
  other row.

  | Field | Means |
  |---|---|
  | MIN, PTS, TRB, AST, STL, BLK, TOV, 3PM, FGA, +/- | the row's own line that game (a duo's combined — except MIN, which each player in a duo must meet) |
  | Margin | final margin from the row's team's side: +12 won by 12, −5 lost by 5 |
  | \|Margin\| | final margin either way |
  | Opp W% | the opponent's regular-season win% that season |
  | Opp Seed | the opponent's approximate conference seed that season (see "Playoff depth & series" for the approximation) |
  | Team W%, Team Seed | the row's **own** team's regular-season win% / approximate seed that season, game by game — so "Team W% ≥ .600" keeps only the years on a contender, and a mid-season trade is judged by the team each game was for |
  | Rest days | full days off since the row's team's previous game — 0 is a back-to-back; a season opener has none (a playoff opener counts from the end of the regular season) |
  | Series game #, Series lead | *playoffs only*: which game of the series, and the row's team's series wins minus losses before it (< 0 trailing). Regular-season games ignore these conditions rather than failing them |
  | Team PTS, Opp PTS | points scored by each side |
  | Age | *NBA only*: exact age on game day, in years (`Age < 25` is every game before the 25th birthday) |
  | Height, Weight | *NBA only*: listed height in inches (6-10 is 82) and weight in pounds |
  | PG%, SG%, SF%, PF%, C% | *NBA only*: % of the player's minutes at that position that season with that team (Basketball-Reference's estimate). Only from 1996-97: an earlier game fails, so `C% ≥ 50` keeps no Wilt games |

  Age, size and position fields are each player's own, so a duo must
  **each** meet them, like MIN.

- **Season qualifiers**: keep or drop *whole seasons*, using availability
  and role only. The fields are **GP**, **GP%** (games played as a % of that
  season's schedule: 82 in most NBA years, 66 in 2011-12, 34–44 in the
  WNBA), **MIN/G** and **Age** (NBA only). Age here is the season age:
  whole years on February 1, Basketball-Reference's convention. So
  `Age ≤ 24` keeps whole seasons instead of splitting one at a birthday
  the way the Age game condition does. Quick-adds: healthy seasons (GP% ≥ 60), starter
  minutes (30+ MIN/G), bench minutes (≤ 20 MIN/G).
  - **Judged on the full regular season**, before any game condition. So
    "close games only" can't knock a season out for being under the GP
    cutoff, and in head-to-head a season counts on each side's own season,
    not on three or four meetings. A duo is judged on its shared games, and
    MIN/G must hold for each player.
  - **A dropped season loses its playoff games too.** Jordan with GP% ≥ 60
    loses 1985-86 (18 games) and 1994-95 (17), keeping 13 of 15 seasons
    and all six titles.
  - **Use GP% to compare across leagues.** A raw `GP ≥ 50` drops every
    WNBA season.
  - **%ile rows stay** under a season-only filter, since whole seasons are
    what they rank.
  - **There are no production cutoffs (PTS/G ≥ 25 and the like) on
    purpose.** They would guarantee the very rows being compared.
- **Same ages only** (comparison table only): keeps every row to the season
  ages all the rows cover, from the oldest of their youngest seasons to the
  youngest of their oldest. Luka's career next to LeBron's and Jordan's
  keeps each player's age-21 to age-27 seasons. It's applied after the
  season qualifiers, and the caption shows the ages kept.
  - It works by season age, so seasons stay whole and %ile rows still apply.
  - A season missing inside the window (lost to injury, say) is simply
    absent; nothing is padded.
  - A duo's age is its two players' average.
  - A row without birthdates (any WNBA row) keeps no seasons.
  - It's ignored for a head-to-head pair, whose rows are already the same
    games.
- **Location** (Home / Away), **Result** (W / L), **Game length**
  (Regulation / Overtime — read from team minutes, which the NBA logs
  don't reliably have before 1963-64, so those games pass neither).
- **Opponent conference** — East, West, own conference or other conference.
  It uses the same fixed conference table as the seed estimate, i.e. today's
  alignment for every season, so realignments (Milwaukee moving East in
  1980, ...) aren't modeled, and pre-merger teams the table doesn't list
  fail it.
- **Opponents** — only vs., or excluding, a list of teams. Abbreviations are
  as they were at the time, so a relocated franchise appears under each name
  (SEA and OKC); pick all you mean.
- **Opponent players** — head-to-head as a filter: only games where the
  picked players were on the *other* team with 10+ minutes (the same rule
  head-to-head uses), for any number of rows and without touching their
  seasons. *vs. any of* keeps a game if one of them played, *vs. all of*
  only if every one did, *vs. none of* drops every game any of them played.
  A player from the other league never matches, so in **Both** mode a WNBA
  row keeps no games under "vs. LeBron".
- **Opponent's season / Own team's season** — how far that team went in
  that season's playoffs: won title, made Finals, made last 4, made last 8,
  made playoffs, missed playoffs. Cumulative (*made last 4* includes the
  Finalists) and counted back from the Finals like *Round* below, so it
  means the conference finals in a 4-round NBA year. It reads the whole
  postseason, so regular-season games against the eventual champion count.
  A season the data has no playoffs for (one in progress) fails every
  choice rather than counting as "missed".

- **Playoff games**: these narrow *only* playoff games. The regular-season
  table, and its %ile rows, are untouched.
  - **Round** is counted back from that season's Finals: Finals, Last 4,
    Last 8, Last 16. So "Last 4" is the conference finals in a 4-round NBA
    year, the semifinals in the WNBA, and round 2 of a 3-round year. It
    uses the same league-wide round numbering as the series breakdown,
    byes included.
  - **Series home court**: with / without home-court advantage in the
    series (hosted Game 1). This isn't the same as Location, which is
    about the game itself.
  - **Series situation**:
    - *Closeout*: a win would clinch the series.
    - *Elimination*: a loss would end it.
    - *Either*: closeout or elimination.
    - *Winner-take-all*: both at once, e.g. a Game 7, or any single-game
      round.
  - **Series length** isn't recorded, so it's read off the result: a series
    that ended 4–2 was best-of-7, and 3–1 was best-of-5. That's right for
    every completed series.
  - **Quick-adds**: Game 7s, trailing in series, Game 1s.
  - **Check**: LeBron's career gives 55 Finals games, 8 winner-take-all
    games (his eight Game 7s), and a 6–6 record in Finals elimination games.

There's no starter/bench split: the game logs have no starting-lineup
column, and guessing starters from minutes would just be a minutes filter.

A game whose field is unknown fails that condition rather than slipping
through — `+/-` isn't recorded before NBA 1996-97 (WNBA 2008), so a `+/-`
condition drops every earlier game. Playoff opponents are ranked by their regular season,
so "vs. top-8 seeds" in the playoffs keeps nearly everything.

While a filter is on, a note above the tables lists it and how many
seasons and games each row kept. While a *game* condition is on, two things
change for the season type it narrows (the playoff-only parts narrow only
the playoffs), for the same reasons as in head-to-head: **%ile rows show —** (they rank whole seasons, not these
games), and the **playoff series breakdown** — and the Championships /
Series W / Finals Apps rows built from it — counts only series with at
least one game that passed. A filter on your own box score (PTS ≥ 30)
is allowed, but the averages it produces are selected on the very thing
they measure, so read them as "in games like this", not as a skill.

**With head-to-head**, the filter is read from the **first** row's side
(Result W = games the first row won, Opp Seed = the second row's team), and
player conditions must hold for **both** rows (MIN ≥ 35 = everyone played
35+). That keeps both columns built from the same games — applying it to
each side separately would, for a "Wins" filter, keep opposite games.

The **Apply game filters** toggle switches the filter off without losing
it, and the filter is kept in save codes.

## Stat presets

The **Stat presets** pills above the table swap the rows to a themed set in
one click:

| Preset | What it shows |
|---|---|
| Traditional | the default box score + shooting + usage rows |
| Totals | season-span totals (PTS, TRB, AST, … = per game × GP) |
| Per 36 | every counting stat per 36 minutes |
| Era-adjusted | Poss/G, Team Pace, /75 rates, relative shooting, USG%, %iles |
| Efficiency | shooting splits, 2P%, e3P%, Lg TS%, 3PAr, FTr, points-share by shot type, AST/TOV, TOV% |
| Advanced | Basketball-Reference style PTS%/ORB%/DRB%/TRB%/AST%/STL%/BLK%/TOV%, USG%, MIN%, GmSc, PANTS, OWS/DWS/WS/WS/48 |
| Team impact | Team W%, MOV, ORtg/DRtg/Net, Pace, Team/Opp PTS/G, +/-, MIN%, Avg Seed |
| Playoff résumé | championships, Finals apps, series W/L, best round, missed series |
| Consistency | every Floor (P10) and CV% row, plus +/- Std Dev |

The rows a preset needs that aren't built-in stats (Totals, /36, /75, 2P%,
AST%, GmSc, …) are **custom formulas over the existing stats**, defined in
`presets.PRESET_FORMULAS` — kept as formulas rather than built-ins so they
don't crowd the variable list every custom formula is written against.
Picking a preset adds the formulas it needs (listed in the sidebar under
"Added by preset") and switching to another removes them again; formulas you
added yourself are never touched. The pill stays highlighted while the rows
match a preset exactly, and clears once you edit them by hand.

A few of the formulas worth knowing:

- **/75** = the /100 rate × 0.75 — the same pace adjustment, at roughly a
  starter's per-game possession count.
- **AST%, ORB%, DRB%, TRB%, STL%, BLK%, PTS%** = the player's share of what
  was available while on the floor, using the Team/Opp box score rows and
  the player's share of team floor time (`(Team MIN/G / 5) / MIN/G`).
- **e3P%** = 3P% × 1.5 (a made three on the same footing as eFG%).
- **PANTS** = PTS/G − TSA/G, points beyond one per true shot attempt.
- **GmSc** = Hollinger's Game Score from per-game averages.
- **WS** = OWS + DWS (both built-in -- see Win Shares below).

**Your own presets**: under "Customize stats shown", name the current rows
and **Save preset** — it keeps the rows in order plus the formulas behind
any of them, so it rebuilds them even in a session that doesn't have them.
Saving under an existing name updates it, and a built-in name is refused.

Your presets are written to `~/.nba_compare/presets.json` every time you save
or delete one, and read back when the app starts, so they survive a refresh
or restart. Set `NBA_COMPARE_PRESETS_FILE` to keep them somewhere else. The
file goes through the same checks as a save code (see "Save / Load setup"),
so a preset whose stats no longer exist is dropped and reported rather than
breaking the load. If the file can't be read, the app tells you and leaves
it untouched instead of overwriting it.

**Export presets** downloads them as a JSON file and **Import presets** adds
the presets from one, replacing any saved preset with the same name. Presets
also travel in your save code; loading a code adds its presets to the ones
you already have instead of replacing them. On a shared deployment everyone
uses the same presets file, so there export/import is the way to keep your
own.

## Custom formulas

Combine any existing stat, using the exact label shown in the comparison
table (e.g. `PTS/G`, `TS%`, `USG Vol/G`), with `+ - * / **` and
parentheses — e.g. `PTS/G / USG Vol/G` for points per used possession, or
`Team ORtg - Team DRtg` (though that one's already built in as Net Rtg).

This is **not** Python's `eval()` — `formulas.py` first swaps every known
stat label in the expression for a safe placeholder identifier (so a
label with characters that aren't valid in a bare Python identifier, like
`MIN/G`, `TS%`, `+/-`, or `MIN Floor (P10)`, is treated as one atomic
value rather than parsed as an operation), then walks the substituted
expression as an AST that only allows numbers, those placeholders, and
basic arithmetic. Function calls, attribute access, imports, anything
else — none of it exists to execute, so there's no code-injection
surface, even though the input is user-typed.

Available variables are every label in the stat catalog above, shown
exactly as displayed in the table — also listed in the app's "Available
variable names" sidebar expander. Any stat added to `table.STAT_DEFS`
becomes usable in a formula automatically, with no separate variable-name
mapping to maintain. Custom formulas can only reference built-in stats,
not each other, which sidesteps chaining/self-reference/evaluation-order
issues entirely.

Each formula carries its own display format (0–3 decimal places) and a
**Lower is better** flag, so a formula like a turnover rate highlights its
lowest value as the best.

## Save / Load

Sidebar → "Save / Load setup" → **Generate save code** produces a compact
text blob (or downloadable file) capturing your players and duos,
seasons, league (NBA / WNBA / Both), head-to-head setting, game filters, stat
selection/order, custom formulas (with their decimals and lower-is-better
flag), and saved presets. Paste it back in — in the same
session or a completely different one — and **Load setup** rebuilds
everything, switching the league picker to the one the save was made in.

This is designed to survive future edits to the code, not just work today:

- It's plain JSON (base64-wrapped), not a pickled Python object — a save
  file is just data, not a snapshot of class internals that a refactor
  could invalidate.
- Every field is read with a default, never assumed present — an old save
  missing a field a newer version added just gets a sensible default.
- Stats and custom formulas are re-validated against the *current* code
  before being applied. If a stat gets renamed/removed, or a formula
  references a variable that no longer exists, it's silently dropped (and
  reported to you) instead of crashing the whole load. Saved presets get
  the same check, and one left with no valid rows is dropped.
- The format is versioned (`session_config.CONFIG_VERSION`, currently 4).
  Older saves load unchanged: a save from before league support loads as
  NBA, and one from before game filters loads with none. A saved filter
  condition on a field that's since been renamed is dropped, like a stat.

## Using it as a library (outside the app)

```python
from nba_compare import PlayerSpan, DuoSpan, NBADataStore, compare_spans, viz

store = NBADataStore.from_config()          # NBA by default; from_config("WNBA") for the WNBA

spans = [
    PlayerSpan.range(201939, "Stephen Curry", 2015, 2016, label="Curry 2015-16 & 2016-17"),
    PlayerSpan.single_season(201939, "Stephen Curry", 2021, label="Curry 2021-22"),
    PlayerSpan.career(2544, "LeBron James", store.seasons_played(2544)),
    DuoSpan(201939, "Stephen Curry", 202691, "Klay Thompson",
            seasons=store.seasons_together(201939, 202691), label="Splash Bros"),
]
result = compare_spans(spans, store)  # DuoSpan rows go through aggregate_duo_span() automatically

result.summary()                          # quick GP/PPG/TS% snapshot, RS vs Playoffs
result.wide_table("regular", "per_game")  # full per-game stat table
result.long_table()                       # tidy format for custom plotting

viz.grouped_bar(result, stats=["PTS", "AST", "REB"], season_type="regular").show()
viz.radar(result, stats=["PTS", "AST", "REB", "STL", "BLK"]).show()
```

The league table works the same way outside the app:

```python
from nba_compare.league import LeagueQuery, league_rows, family_values, families_for, build_league_table

stats = ["GP", "MIN/G", "PTS/G", "TS%", "USG%", "OWS", "DWS"]
rows = league_rows(store, LeagueQuery("NBA", seasons=(2024,), season_type="regular",
                                      unit="player", min_games=20))
parts = {f: family_values(rows, f) for f in families_for(stats, formulas={})}
build_league_table(rows, parts, stats, formulas={}).sort_values("PTS/G", ascending=False)
```

To mix leagues, give each span its `league` and pass one store per league —
each span is then read from its own league's store:

```python
stores = {"NBA": NBADataStore.from_config("NBA"), "WNBA": NBADataStore.from_config("WNBA")}
spans = [
    PlayerSpan(2544, "LeBron James", [2012], league="NBA"),
    PlayerSpan(1628932, "A'ja Wilson", [2024], league="WNBA"),
]
result = compare_spans(spans, stores)
```

Game filters are a `filters.GameFilter` passed to `compare_spans`:

```python
from nba_compare.filters import GameFilter, Condition

close_vs_good = GameFilter(
    conditions=(Condition("|Margin|", "<=", 10), Condition("Opp Seed", "<=", 8)),
    location="Away",            # or "Home"; result="W"/"L"; game_length="Overtime"/"Regulation"
)
vs_champs = GameFilter(
    vs_players=(("NBA", 2544, "LeBron James"),),  # (league, player id, name)
    vs_players_mode="Any",      # or "All" / "None"
    opp_finish="Champion",      # filters.SEASON_FINISHES; team_finish= for the row's own team
)
result = compare_spans(spans, store, close_vs_good)
result.aggregates[0]["filter_counts"]   # {"regular": (games kept, games before), "playoffs": ...}
```

Head-to-head is the same span with `vs_player_ids` (and optionally
`vs_name`) set — `PlayerSpan(201939, "Stephen Curry", range(2014, 2019),
vs_player_ids=(2544,), vs_name="LeBron James")` — and works for a `DuoSpan`
too.

`viz.py`'s Plotly charts and `ComparisonResult`'s `summary()`/
`wide_table()`/`long_table()` aren't used by `app.py` (the Streamlit table
view replaced them there), but they're kept as a lighter-weight path for
notebook/script use — `smoke_test.py` exercises this exact path.

## Notes on the underlying stats

- Shooting percentages (FG%, 3P%, FT%, eFG%, TS%) are recomputed from
  summed makes/attempts across a span, not averaged from per-game
  percentages — a 1-for-1 game shouldn't weigh the same as a 10-for-15 game
  — over the games with both recorded (see "Games with unrecorded stats").
- Regular season and playoffs are always kept as separate stat blocks,
  never blended, since playoff sample sizes are much smaller and noisier.
- Usage% is aggregated the way Basketball-Reference does it for
  multi-game spans: sum the raw components across the whole span, then
  apply the formula once — not an average of per-game percentages, which
  would overweight low-minute games.
- **Win Shares** (OWS, DWS, WS/48 built in; WS = OWS + DWS in the Advanced
  preset) follow Basketball-Reference's method -- Dean Oliver's points
  produced and individual defensive rating against that season's league
  points per possession, points per game and pace -- computed per
  (season, team) and summed, so a traded player's season splits the way
  theirs does (`win_shares.py`). A plain season or career uses each team's
  full-season totals and reproduces Basketball-Reference to about 0.1 WS
  (LeBron 2008-09: 20.3 vs 20.2; Jokić 2021-22: 15.2 vs 15.2); a filtered
  span, head-to-head or duo uses only its own games. A duo's is the two
  players' own Win Shares added, not one run on the combined box line.
  NBA seasons before 1977-78 have no player turnovers and get none
  (Basketball-Reference estimates them from player age, which the data
  doesn't have), and into the mid-1980s some games still lack the
  offensive/defensive rebound split, steals or a full team line; a span
  with such games is footnoted with the games it covers. **WS/48 is blank**
  when the covered games are under half the span's minutes
  (`win_shares.WS_PER_48_MIN_COVERAGE`) -- otherwise a rate over a sliver
  tops the league table: Phil Ford's playoff career came down to two
  garbage-time games, 5 minutes, and a WS/48 of .746. 1977-84 rest on rebuilt team lines and are marked estimated.
  WS/48 is per 48 minutes in the WNBA too.
- BPM and VORP aren't included: BPM's team adjustment needs every
  teammate's season and a strength-of-schedule team rating.
