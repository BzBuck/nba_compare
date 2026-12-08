"""
Builds the NBA player bio and position files from Basketball-Reference,
keyed by the game logs' PLAYER_ID (NBA.com's person ID), and prints what
didn't line up. Writes two staged files to the project root:

  nba_players.parquet           one row per player: birthdate, height,
                                weight, listed position, colleges, HOF
  nba_player_positions.parquet  one row per player-season-team (+ the
                                season total for a traded player), regular
                                season and playoffs: BBRef's listed position
                                that season (SEASON_POS, every season) and,
                                from 1996-97 on, its play-by-play position
                                estimate -- % of minutes at each of
                                PG/SG/SF/PF/C. Before 1996-97 there's no
                                play-by-play to estimate from, so those
                                rows carry the listed position only
                                (SOURCE "listed", percentages blank).

    cd "/Users/blakebuckner/Documents/Code/nba_compare"
    python scripts/build_player_bio.py              # cached pages, fetches what's missing
    python scripts/build_player_bio.py --refresh    # re-fetch the latest season's page too

Requests are BBRef's per-letter player index (26 pages), one
play-by-play page per season from 1996-97 (~31) and one per-game stats
page per season before it (50), never a page per player, at most one
every REQUEST_GAP seconds (BBRef asks for no more than 20 a minute). Every
page is cached in CACHE_DIR, so a rerun fetches nothing new except, with
--refresh, the season in progress.

Matching BBRef's IDs (jamesle01) to PLAYER_ID: Wikidata records both for
almost every player (properties P3647 NBA.com player ID, P2685
Basketball-Reference player ID), pulled in one query. A player Wikidata
doesn't link -- a current rookie, usually -- is matched on name plus
seasons played, and only when exactly one BBRef player fits. MANUAL_IDS
overrides both.

BBRef seasons are named by the year they END (NBA_2024 = 2023-24); the
game logs' SEASON is the year they start, so 2024 there is SEASON 2023 here.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nba_compare import config  # noqa: E402

BBREF = "https://www.basketball-reference.com"
CACHE_DIR = Path.home() / ".cache" / "nba_compare" / "bbref"
REQUEST_GAP = 4.0           # seconds between BBRef requests (15/min)
USER_AGENT = "Mozilla/5.0 (compatible; nba_compare data build)"
FIRST_PBP_SEASON = 1997     # BBRef end-year of the first play-by-play season (1996-97)
FIRST_SEASON = 1947         # BBRef end-year of the first season (1946-47, BAA)
LAST_BAA_SEASON = 1949      # BBRef files 1946-47..1948-49 under BAA_, not NBA_

OUT_PLAYERS = ROOT / "nba_players.parquet"
OUT_POSITIONS = ROOT / "nba_player_positions.parquet"

# PLAYER_ID -> BBRef ID, for players neither Wikidata nor the name match
# gets right. Each should say how it was checked.
MANUAL_IDS: dict[int, str] = {
    # Luca Vildoza: BBRef's play-by-play has vildolu01 on MIL in 2021-22
    # with the same 17 minutes the logs have; not linked on Wikidata.
    1630492: "vildolu01",
}

# PLAYER_ID -> bio fields for a player BBRef's player index doesn't list.
# Filled in only where the index left them blank. Each should give its source.
MANUAL_BIO: dict[int, dict] = {
    # Luca Vildoza: birthdate, height, weight from Wikipedia; position is
    # BBRef's for his one season (2021-22 MIL, 75% PG).
    1630492: {"BBREF_NAME": "Luca Vildoza", "BIRTHDATE": pd.Timestamp("1995-08-11"),
              "HEIGHT_IN": 75.0, "WEIGHT_LB": 190.0, "POS": "G", "HALL_OF_FAME": False},
}

POSITIONS = ("PG", "SG", "SF", "PF", "C")


# --------------------------------------------------------------------- fetch

_last_request = 0.0


def fetch(path: str, refresh: bool = False) -> str | None:
    """A BBRef page's HTML, from the cache when it's there. None on a 404."""
    cached = CACHE_DIR / (path.strip("/").replace("/", "__") or "index")
    if cached.exists() and not refresh:
        return cached.read_text()
    global _last_request
    wait = REQUEST_GAP - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    req = urllib.request.Request(BBREF + path, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        if e.code == 429:
            sys.exit(f"BBRef rate-limited this machine (429) on {path}. Stop and try again later; "
                     "pages fetched so far are cached.")
        raise
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_text(html)
    print(f"  fetched {path}", file=sys.stderr)
    return html


# --------------------------------------------------------------------- parse

_CELL = re.compile(r'<(t[hd])\b([^>]*)\bdata-stat="([^"]+)"([^>]*)>(.*?)</\1>', re.S)
_CSK = re.compile(r'\bcsk="([^"]*)"')
_ID = re.compile(r'\bdata-append-csv="([^"]+)"')


def table_rows(html: str, table_id: str) -> list[dict]:
    """Body rows of one BBRef table (commented-out tables included) as
    {stat: text, stat+"_csk": sort key, "_id": BBRef ID}. Header rows
    repeated mid-table are skipped."""
    html = html.replace("<!--", "").replace("-->", "")
    start = html.find(f'id="{table_id}"')
    if start < 0:
        return []
    body = html[html.find("<tbody", start): html.find("</tbody>", start)]
    rows = []
    for tr in re.findall(r"<tr\b([^>]*)>(.*?)</tr>", body, re.S):
        attrs, inner = tr
        if "thead" in attrs:
            continue
        row = {}
        for _, pre, stat, post, content in _CELL.findall(inner):
            text = unescape(re.sub(r"<[^>]+>", "", content)).strip()
            row[stat] = text
            csk = _CSK.search(pre + post)
            if csk:
                row[stat + "_csk"] = csk.group(1)
            ident = _ID.search(pre + post)
            if ident:
                row["_id"] = ident.group(1)
        if row.get("_id"):
            rows.append(row)
    return rows


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def bbref_players(refresh: bool) -> pd.DataFrame:
    rows = []
    for letter in "abcdefghijklmnopqrstuvwxyz":
        html = fetch(f"/players/{letter}/", refresh=False)
        if html:
            rows += table_rows(html, "players")
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "BBREF_ID": df["_id"],
        "BBREF_NAME": df["player"].str.rstrip("*").str.strip(),
        "HALL_OF_FAME": df["player"].str.endswith("*"),
        "BBREF_FROM": df["year_min"].map(_num),
        "BBREF_TO": df["year_max"].map(_num),
        "POS": df["pos"].replace("", None),
        "HEIGHT_IN": df.get("height_csk").map(_num),
        "WEIGHT_LB": df["weight"].map(_num),
        "BIRTHDATE": pd.to_datetime(df.get("birth_date_csk"), format="%Y%m%d", errors="coerce"),
        "COLLEGES": df["colleges"].replace("", None),
    })
    return out.drop_duplicates("BBREF_ID")


def bbref_positions(last_end_year: int, refresh: bool) -> pd.DataFrame:
    frames = []
    for end_year in range(FIRST_PBP_SEASON, last_end_year + 1):
        html = fetch(f"/leagues/NBA_{end_year}_play-by-play.html",
                     refresh=refresh and end_year == last_end_year)
        if not html:
            print(f"  no play-by-play page for {end_year}", file=sys.stderr)
            continue
        for table_id, season_type in (("pbp_stats", "regular"), ("pbp_stats_post", "playoffs")):
            rows = table_rows(html, table_id)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            team = df["team_name_abbr"]
            out = pd.DataFrame({
                "BBREF_ID": df["_id"],
                "SEASON": end_year - 1,
                "SEASON_TYPE": season_type,
                "SOURCE": "pbp",
                "BBREF_TEAM": team,
                "IS_TOTAL": team.str.fullmatch(r"TOT|\dTM"),
                "SEASON_POS": df.get("pos"),
                "G": df["games"].map(_num),
                "MP": df["mp"].map(_num),
            })
            # pct_1..pct_5 = PG..C; the sort key holds the exact fraction.
            for i, pos in enumerate(POSITIONS, start=1):
                col = df.get(f"pct_{i}_csk", df.get(f"pct_{i}"))
                frac = col.map(_num)
                if f"pct_{i}_csk" not in df:
                    frac = frac / 100
                out[f"{pos}_PCT"] = frac
            frames.append(out)
    return pd.concat(frames, ignore_index=True)


def bbref_listed_positions(refresh: bool) -> pd.DataFrame:
    """Seasons before play-by-play: each player-season-team's listed
    position off BBRef's per-game stats page, percentages blank."""
    frames = []
    for end_year in range(FIRST_SEASON, FIRST_PBP_SEASON):
        league = "BAA" if end_year <= LAST_BAA_SEASON else "NBA"
        html = fetch(f"/leagues/{league}_{end_year}_per_game.html")
        if not html:
            print(f"  no per-game page for {end_year}", file=sys.stderr)
            continue
        for table_id, season_type in (("per_game_stats", "regular"), ("per_game_stats_post", "playoffs")):
            rows = table_rows(html, table_id)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            team = df["team_name_abbr"]
            games = df["games"].map(_num)
            out = pd.DataFrame({
                "BBREF_ID": df["_id"],
                "SEASON": end_year - 1,
                "SEASON_TYPE": season_type,
                "SOURCE": "listed",
                "BBREF_TEAM": team,
                "IS_TOTAL": team.str.fullmatch(r"TOT|\dTM"),
                "SEASON_POS": df.get("pos"),
                "G": games,
                # Minutes weren't recorded in the earliest seasons -- blank there.
                "MP": (games * df.get("mp_per_g_csk", df.get("mp_per_g", pd.Series(index=df.index))).map(_num)).round(),
            })
            for pos in POSITIONS:
                out[f"{pos}_PCT"] = float("nan")
            frames.append(out)
    return pd.concat(frames, ignore_index=True)


def wikidata_crosswalk() -> pd.DataFrame:
    query = ("SELECT ?nba ?bbr ?dob WHERE { ?p wdt:P3647 ?nba . "
             "OPTIONAL { ?p wdt:P2685 ?bbr } OPTIONAL { ?p wdt:P569 ?dob } }")
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": query})
    req = urllib.request.Request(url, headers={"Accept": "text/csv", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    df = df[pd.to_numeric(df["nba"], errors="coerce").notna()].copy()
    df["PLAYER_ID"] = df["nba"].astype(int)
    # P2685 is stored as "j/jamesle01"; BBRef's pages use the bare ID.
    df["BBREF_ID"] = df["bbr"].str.split("/").str[-1]
    df["WD_BIRTHDATE"] = pd.to_datetime(df["dob"].str[:10], errors="coerce")
    return df[["PLAYER_ID", "BBREF_ID", "WD_BIRTHDATE"]]


# --------------------------------------------------------------------- match

def norm_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", name.lower())
    return re.sub(r"[^a-z]", "", name)


def log_players() -> pd.DataFrame:
    """Every PLAYER_ID in the NBA game logs (dataset + imported games), with
    first/last SEASON."""
    cols = ["PLAYER_ID", "PLAYER_NAME", "SEASON_ID", "TEAM_ABBREVIATION", "MIN"]
    frames = []
    for key in ("regular", "playoffs"):
        sources = [config.resolve(key, "NBA"), config.imported_path(key, "NBA")]
        for src in sources:
            if Path(src).exists():
                frames.append(pd.read_parquet(src, columns=cols).assign(SEASON_TYPE=key))
    g = pd.concat(frames, ignore_index=True)
    g["SEASON"] = g["SEASON_ID"].astype(str).str[1:].astype(int)
    return g


def match_ids(players: pd.DataFrame, bio: pd.DataFrame, wd: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """PLAYER_ID -> BBREF_ID, and how each was matched."""
    found = wd.dropna(subset=["BBREF_ID"])
    found = found[found["BBREF_ID"].isin(bio["BBREF_ID"])]
    multi = found.groupby("PLAYER_ID")["BBREF_ID"].nunique()
    found = found[~found["PLAYER_ID"].isin(multi[multi > 1].index)].drop_duplicates("PLAYER_ID")
    ids = dict(zip(found["PLAYER_ID"], found["BBREF_ID"]))
    how = {pid: "wikidata" for pid in ids}

    taken = set(ids.values())
    bio_keys = bio.assign(KEY=bio["BBREF_NAME"].map(norm_name))
    for pid, row in players.iterrows():
        if pid in ids:
            continue
        # BBRef FROM/TO are end years; a player's seasons must sit inside them.
        cand = bio_keys[(bio_keys["KEY"] == norm_name(row["name"]))
                        & (bio_keys["BBREF_FROM"] <= row["first"] + 1)
                        & (bio_keys["BBREF_TO"] >= row["last"] + 1)
                        & ~bio_keys["BBREF_ID"].isin(taken)]
        if len(cand) == 1:
            ids[pid] = cand["BBREF_ID"].iloc[0]
            how[pid] = "name"
            taken.add(ids[pid])
    for pid, bid in MANUAL_IDS.items():
        ids[pid], how[pid] = bid, "manual"
    out = pd.DataFrame({"PLAYER_ID": list(ids), "BBREF_ID": list(ids.values())})
    out["MATCHED_BY"] = out["PLAYER_ID"].map(how)
    return out, {"wikidata_multi": multi[multi > 1].index.tolist()}


def team_map(positions: pd.DataFrame, games: pd.DataFrame, ids: pd.DataFrame) -> dict:
    """(SEASON, BBREF_TEAM) -> the game logs' TEAM_ABBREVIATION, read off
    players who played for one team all season: whatever team the logs
    have them on is what BBRef's abbreviation means that season."""
    one = positions[(positions["SEASON_TYPE"] == "regular") & ~positions["IS_TOTAL"]]
    one = one[~one.duplicated(["BBREF_ID", "SEASON"], keep=False)].merge(ids, on="BBREF_ID")
    logs = games[games["SEASON_TYPE"] == "regular"].groupby(["PLAYER_ID", "SEASON"])["TEAM_ABBREVIATION"].agg(lambda s: s.unique().tolist())
    logs = logs[logs.map(len) == 1].map(lambda t: t[0]).rename("NBA_TEAM").reset_index()
    pairs = one.merge(logs, on=["PLAYER_ID", "SEASON"])
    counts = pairs.groupby(["SEASON", "BBREF_TEAM"])["NBA_TEAM"].agg(lambda s: s.value_counts().index[0])
    return counts.to_dict()


# --------------------------------------------------------------------- main

def section(title: str, rows) -> None:
    print(f"\n== {title} ({len(rows)})")
    if len(rows):
        print(rows.to_string(index=False) if isinstance(rows, pd.DataFrame) else "\n".join(map(str, rows)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-fetch the latest season's play-by-play page")
    args = ap.parse_args()

    games = log_players()
    last_season = int(games["SEASON"].max())
    players = games.groupby("PLAYER_ID").agg(
        name=("PLAYER_NAME", "last"), first=("SEASON", "min"), last=("SEASON", "max"), mins=("MIN", "sum"))

    print("BBRef player index...", file=sys.stderr)
    bio = bbref_players(args.refresh)
    print("BBRef play-by-play positions...", file=sys.stderr)
    positions = pd.concat([bbref_listed_positions(args.refresh),
                           bbref_positions(last_season + 1, args.refresh)], ignore_index=True)
    print("Wikidata crosswalk...", file=sys.stderr)
    wd = wikidata_crosswalk()

    ids, notes = match_ids(players, bio, wd)

    # ---- players file
    out = (players.reset_index()[["PLAYER_ID", "name"]].rename(columns={"name": "PLAYER_NAME"})
           .merge(ids, on="PLAYER_ID", how="left")
           .merge(bio, on="BBREF_ID", how="left"))
    for pid, fields in MANUAL_BIO.items():
        row = out["PLAYER_ID"] == pid
        for col, value in fields.items():
            out.loc[row & out[col].isna(), col] = value
    out = out[["PLAYER_ID", "PLAYER_NAME", "BBREF_ID", "BBREF_NAME", "MATCHED_BY", "BIRTHDATE", "HEIGHT_IN",
               "WEIGHT_LB", "POS", "COLLEGES", "HALL_OF_FAME", "BBREF_FROM", "BBREF_TO"]]

    # ---- positions file
    tmap = team_map(positions, games, ids)
    pos = positions.merge(ids[["PLAYER_ID", "BBREF_ID"]], on="BBREF_ID", how="left")
    pos["PLAYER_ID"] = pos["PLAYER_ID"].astype("Int64")   # blank for a BBRef player not in the logs
    pos["TEAM_ABBREVIATION"] = [None if tot else tmap.get((s, t))
                                for s, t, tot in zip(pos["SEASON"], pos["BBREF_TEAM"], pos["IS_TOTAL"])]
    pos = pos[["PLAYER_ID", "BBREF_ID", "SEASON", "SEASON_TYPE", "SOURCE", "TEAM_ABBREVIATION", "BBREF_TEAM", "IS_TOTAL",
               "SEASON_POS", "G", "MP"] + [f"{p}_PCT" for p in POSITIONS]]

    # ---- report
    print(f"\nGame-log players: {len(players)}   matched: {out['BBREF_ID'].notna().sum()} "
          f"({out['MATCHED_BY'].value_counts().to_dict()})")
    unmatched = players[~players.index.isin(ids["PLAYER_ID"])].reset_index()
    section("Unmatched game-log players (add to MANUAL_IDS)",
            unmatched[["PLAYER_ID", "name", "first", "last", "mins"]].sort_values("mins", ascending=False))
    section("PLAYER_IDs Wikidata links to more than one BBRef ID (left to the name match)",
            notes["wikidata_multi"])
    dup = out.dropna(subset=["BBREF_ID"])
    section("BBRef IDs matched to more than one PLAYER_ID",
            dup[dup.duplicated("BBREF_ID", keep=False)][["PLAYER_ID", "PLAYER_NAME", "BBREF_ID", "MATCHED_BY"]])

    # BBRef's career span counts regular seasons only, so a playoffs-only
    # season (McGrady's 2012-13 Spurs) isn't held against it.
    reg = games[games["SEASON_TYPE"] == "regular"].groupby("PLAYER_ID")["SEASON"].agg(["min", "max"])
    m = out.merge(reg.rename(columns={"min": "first", "max": "last"}), left_on="PLAYER_ID", right_index=True)
    names = out
    outside = m[(m["first"] + 1 < m["BBREF_FROM"]) | (m["last"] + 1 > m["BBREF_TO"])]
    section("Matched players whose logged seasons fall outside BBRef's career span",
            outside[["PLAYER_ID", "PLAYER_NAME", "BBREF_ID", "first", "last", "BBREF_FROM", "BBREF_TO"]])
    names = names[names["PLAYER_NAME"].map(norm_name) != names["BBREF_NAME"].map(norm_name)]
    section("Name differs between game logs and BBRef (usually fine: nicknames, accents)",
            names[["PLAYER_ID", "PLAYER_NAME", "BBREF_NAME", "MATCHED_BY"]].dropna(subset=["BBREF_NAME"]))

    for col, label in (("BIRTHDATE", "birthdate"), ("HEIGHT_IN", "height"), ("WEIGHT_LB", "weight"),
                       ("POS", "listed position")):
        miss = out[out["BBREF_ID"].notna() & out[col].isna()]
        section(f"Matched players with no {label}", miss[["PLAYER_ID", "PLAYER_NAME", "BBREF_ID"]])

    dob = out.merge(wd.dropna(subset=["WD_BIRTHDATE"]).drop_duplicates("PLAYER_ID")[["PLAYER_ID", "WD_BIRTHDATE"]],
                    on="PLAYER_ID")
    diff = dob[dob["BIRTHDATE"].notna() & (dob["BIRTHDATE"] != dob["WD_BIRTHDATE"])]
    section("Birthdate: BBRef vs Wikidata disagree (BBRef is kept)",
            diff[["PLAYER_ID", "PLAYER_NAME", "BIRTHDATE", "WD_BIRTHDATE"]])

    section("Position rows with no PLAYER_ID (BBRef player not in the game logs)",
            pos[pos["PLAYER_ID"].isna()][["BBREF_ID", "SEASON", "SEASON_TYPE", "BBREF_TEAM", "MP"]])
    section("Team rows whose BBRef team didn't map to a game-log team",
            pos[~pos["IS_TOTAL"] & pos["TEAM_ABBREVIATION"].isna()][["BBREF_ID", "SEASON", "BBREF_TEAM"]]
            .drop_duplicates(["SEASON", "BBREF_TEAM"]))
    keys = ["PLAYER_ID", "SEASON", "SEASON_TYPE", "TEAM_ABBREVIATION"]
    played = games.groupby(keys)["MIN"].agg(["sum", "size"]).reset_index().rename(columns={"sum": "MIN", "size": "GP"})
    have = pos[~pos["IS_TOTAL"]][keys + ["SOURCE"]].drop_duplicates(keys)
    cov = played.merge(have, how="left", on=keys)
    for era, mask in (("before 1996-97 (listed position)", cov["SEASON"] < FIRST_PBP_SEASON - 1),
                      ("since 1996-97 (position estimate)", cov["SEASON"] >= FIRST_PBP_SEASON - 1)):
        part = cov[mask]
        gap = part[part["SOURCE"].isna()]
        print(f"\n== Logged player-season-team stints {era} with no position row: {len(gap)} of {len(part)} "
              f"({gap['GP'].sum() / max(part['GP'].sum(), 1):.2%} of games)")
        if len(gap):
            print(gap.drop(columns="SOURCE").sort_values("GP", ascending=False).head(15).to_string(index=False))
    listed = pos[pos["SOURCE"] == "listed"]
    print(f"\n== Pre-1996-97 position rows with no listed position: "
          f"{listed['SEASON_POS'].replace('', None).isna().sum()} of {len(listed)}")
    est = pos[pos["SOURCE"] == "pbp"]
    sums = est[[f"{p}_PCT" for p in POSITIONS]].sum(axis=1)
    off = est[(sums - 1).abs() > 0.02]
    print(f"\n== Position rows whose percentages don't sum to 100% (±2): {len(off)}, "
          f"of which all-zero: {(sums[off.index] == 0).sum()}")
    if len(off):
        print(off.assign(SUM=sums[off.index]).sort_values("MP", ascending=False).head(15).to_string(index=False))

    out.to_parquet(OUT_PLAYERS, index=False)
    pos.to_parquet(OUT_POSITIONS, index=False)
    print(f"\nWrote {OUT_PLAYERS.name} ({len(out)} rows) and {OUT_POSITIONS.name} ({len(pos)} rows).")


if __name__ == "__main__":
    main()
