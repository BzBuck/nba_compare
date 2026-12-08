"""
Central place for pointing nba_compare at the basketball encyclopedia's
parquet files, so they stay a single source of truth instead of being
copied/duplicated here.

The default source is the Hugging Face dataset
https://huggingface.co/datasets/BBuckz/basketball-encyclopedia -- each file
is downloaded once and served out of the local Hugging Face cache
(~/.cache/huggingface by default) on every run after that. Nothing needs to
sit next to this project on disk, so the app runs the same on a laptop and
on a deployed host.

Two optional environment overrides:

  NBA_COMPARE_DATA_DIR    read the parquet files straight out of this local
                          folder instead of the Hub -- for working offline,
                          or testing a rebuild of the data before it's
                          pushed. It can hold the dataset's nba/ and wnba/
                          folders, or one league's files loose (the NBA
                          Encyclopedia project's data/ folder works as-is).
  NBA_COMPARE_HF_REVISION branch, tag, or commit sha to pull instead of
                          "main" -- pin it to a sha if you ever need a run
                          to be reproducible against one version of the data.

A file can also be STAGED: dropped in the project root while it's being
checked and before it's pushed, under its dataset filename or its
STAGED_NAMES name (the award voting is staged as award_voting.parquet). A
staged file is read instead of the Hub's copy, so remove it once it's
uploaded -- otherwise the app keeps reading the local one.

Games not in the dataset at all yet -- a season in progress -- can be
IMPORTED from play-by-play (pbp_import.py); they're kept in IMPORT_DIR and
added to whatever the source above holds, never replacing a game it has.

HF_TOKEN / HF_HOME are read by huggingface_hub itself; a token is only
needed if the dataset is ever made private.
"""
from __future__ import annotations

import os
from pathlib import Path

HF_REPO_ID = "BBuckz/basketball-encyclopedia"
HF_REPO_TYPE = "dataset"
DEFAULT_HF_REVISION = "main"

# Every league the dataset carries. Each lives in its own folder (nba/,
# wnba/) with the same four files under a league-prefixed name, and the
# same NBA stats API schema -- player, team and game IDs never collide
# across leagues, so rows from both can sit side by side.
LEAGUES = ("NBA", "WNBA")
DEFAULT_LEAGUE = "NBA"

# Regulation game length in minutes -- what pace is normalized to.
GAME_MINUTES = {"NBA": 48, "WNBA": 40}

LOCAL_DIR_ENV = "NBA_COMPARE_DATA_DIR"
# Where staged files sit (see the module docstring): the project root.
STAGING_DIR = Path(__file__).resolve().parent.parent
# Local names a staged file may go by besides its dataset filename.
STAGED_NAMES = {"awards": "award_voting.parquet"}
REVISION_ENV = "NBA_COMPARE_HF_REVISION"

# Logical dataset key -> filename (with {league} = "nba"/"wnba"), shared by
# both sources: the local override folder is expected to use the same names
# the Hub repo does.
FILENAMES = {
    "regular": "{league}_gamelogs.parquet",
    "playoffs": "{league}_playoffs_gamelogs.parquet",
    "team_regular": "{league}_team_gamelogs.parquet",
    "team_playoffs": "{league}_team_playoffs_gamelogs.parquet",
    "awards": "{league}_award_voting.parquet",
    # Built from Basketball-Reference by scripts/build_player_bio.py.
    "players": "{league}_players.parquet",
    "player_positions": "{league}_player_positions.parquet",
}

# Datasets only some leagues have; every other key is in every league.
# Award voting is NBA-only for now -- a WNBA store has no awards, and its
# award stats show blank rather than zero.
# Player bios (birthdate, height, weight) and positions are NBA-only too:
# a WNBA row's age, height, weight and position stats are blank, and any
# condition on them fails.
LEAGUE_ONLY = {"awards": {"NBA"}, "players": {"NBA"}, "player_positions": {"NBA"}}


def has_dataset(key: str, league: str) -> bool:
    return league in LEAGUE_ONLY.get(key, LEAGUES)


# Game logs rebuilt from play-by-play (see pbp_import.py) are kept here, one
# folder per league under the dataset's filenames, and merged into each
# store on load -- for games the dataset doesn't have yet.
IMPORT_DIR = STAGING_DIR / "imported"
IMPORTABLE = ("regular", "playoffs", "team_regular", "team_playoffs")


def imported_path(key: str, league: str, import_dir: Path | None = None) -> Path:
    """Where imported games for one dataset are kept (whether or not any are)."""
    return (import_dir or IMPORT_DIR) / league.lower() / FILENAMES[key].format(league=league.lower())


def local_data_dir() -> Path | None:
    """The NBA_COMPARE_DATA_DIR override, or None when it isn't set."""
    raw = os.environ.get(LOCAL_DIR_ENV, "").strip()
    return Path(raw).expanduser() if raw else None


def hf_revision() -> str:
    return os.environ.get(REVISION_ENV, "").strip() or DEFAULT_HF_REVISION


def resolve(key: str, league: str = DEFAULT_LEAGUE) -> str:
    """
    Local filesystem path for one dataset, downloading it from the Hub on
    first use if it isn't cached yet. Call this lazily -- it's a network
    round trip the first time, and the point of NBADataStore's per-file
    caching is that a session only ever pays for the files it touches.
    """
    try:
        filename = FILENAMES[key].format(league=league.lower())
    except KeyError:
        raise KeyError(
            f"unknown dataset {key!r}; expected one of {sorted(FILENAMES)}"
        ) from None
    if league not in LEAGUES:
        raise KeyError(f"unknown league {league!r}; expected one of {LEAGUES}")

    override = local_data_dir()
    if override is not None:
        # Either the whole dataset (nba/, wnba/ folders) or, as before, one
        # league's files sitting loose in the folder.
        path = override / league.lower() / filename
        if not path.exists():
            path = override / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{LOCAL_DIR_ENV} is set to {override}, but {filename} isn't "
                f"there. Unset {LOCAL_DIR_ENV} to pull from "
                f"https://huggingface.co/datasets/{HF_REPO_ID} instead."
            )
        return str(path)

    for name in (filename, STAGED_NAMES.get(key)):
        if name and (STAGING_DIR / name).exists():
            return str(STAGING_DIR / name)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required to load the data from the Hub "
            "(pip install -r requirements.txt), or set "
            f"{LOCAL_DIR_ENV} to a folder holding the parquet files."
        ) from None

    return hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        revision=hf_revision(),
        filename=f"{league.lower()}/{filename}",
    )


def describe_source() -> str:
    """One-line human-readable description of where data is coming from."""
    override = local_data_dir()
    if override is not None:
        return f"local folder {override}"
    return f"hf://datasets/{HF_REPO_ID}@{hf_revision()}"
