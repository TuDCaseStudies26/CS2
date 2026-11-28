"""Download historical Euro tournament squads for teams in original Euro CSVs.

Requirements: pip install pandas requests
Input files (in current working directory): EuroTraining.csv, EuroTest.csv
Run: python download_euro_squads.py

Requires YOUR Zafronix API key: https://api.zafronix.com/signup
- Reads it from the ZAFRONIX_API_KEY environment variable or
  a PRIVATE zafronix_api_key.txt file next to this script; otherwise prompts.
- Do not publish the private key file or upload it to GitHub.
- Attempts six full-tournament downloads first (the provider documents full squads).
- Uses individual roster endpoints only when a squad is missing from those responses.
- Caches successful downloads on disk, so the program can be rerun on later days.
- Never overwrites the original datasets.
- Does not use match/tournament outcomes as predictive features.

The precise Euro API JSON schema may differ from the World Cup examples in the
provider's documentation. The script validates the downloaded payload and fails
clearly, rather than silently inventing player records or match data.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
API = "https://api.zafronix.com/uefa/euro/v1"
CACHE = ROOT / "zafronix_euro_cache"
CACHE.mkdir(parents=True, exist_ok=True)
TRAIN_PATH = ROOT / "EuroTraining.csv"
TEST_PATH = ROOT / "EuroTest.csv"
API_KEY_FILE = ROOT / "zafronix_api_key.txt"
START_DATES = {
    2004: "2004-06-12", 2008: "2008-06-07", 2012: "2012-06-08",
    2016: "2016-06-10", 2020: "2021-06-11", 2024: "2024-06-14",
}

ALIASES = {
    "czechia": "czech republic",
    "republic of ireland": "ireland",
    "macedonia": "north macedonia",
    "fyrom": "north macedonia",
    "f y r macedonia": "north macedonia",
    "turkiye": "turkey",
    "holland": "netherlands",
    "russian federation": "russia",
    "slovak republic": "slovakia",
}


def canon(name):
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s).strip().lower()
    return ALIASES.get(s, s)


def slug(value):
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def read_inputs():
    for p in (TRAIN_PATH, TEST_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Missing original file: {p}")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    required = {"Team", "Opponent", "Year", "Goals"}
    for filename, frame in ((TRAIN_PATH, train), (TEST_PATH, test)):
        if not required.issubset(frame.columns):
            raise ValueError(f"{filename} missing {required - set(frame.columns)}")
    combined = pd.concat([train, test], ignore_index=True)
    by_year = combined[["Year", "Team"]].drop_duplicates().copy()
    opponents = combined[["Year", "Opponent"]].rename(columns={"Opponent": "Team"})
    target = (pd.concat([by_year, opponents], ignore_index=True)
                .drop_duplicates().sort_values(["Year", "Team"]).reset_index(drop=True))
    if target.duplicated(["Year", "Team"]).any():
        raise ValueError("Duplicate team/year targets")
    return train, test, target


def fetch(session, url, path, params=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    response = session.get(url, params=params, timeout=45)
    if response.status_code == 429:
        raise RuntimeError(
            "Zafronix API rate limit reached (HTTP 429). Run this script again after "
            "your quota resets; successful responses are cached, so no work is lost."
        )
    if response.status_code in (401, 403):
        raise RuntimeError(
            f"Zafronix authentication/access failed (HTTP {response.status_code}). "
            "Check that the API key is valid and covers UEFA Euro data."
        )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    result = response.json()
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def unwrap(payload):
    if isinstance(payload, dict) and isinstance(payload.get("data"), (dict, list)):
        return payload["data"]
    return payload


def team_name(team):
    for key in ("name", "country", "team", "nation", "teamName", "countryName"):
        v = team.get(key)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, dict):
            for k in ("name", "country", "teamName"):
                if isinstance(v.get(k), str):
                    return v[k]
    return ""


def extract_roster(team):
    # Prefer an explicit list of players; do not confuse match participation records with squads.
    for key in ("squad", "roster", "players"):
        obj = team.get(key)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for nested in ("players", "squad", "roster"):
                if isinstance(obj.get(nested), list):
                    return obj[nested]
    return []


def extract_tournament_squads(payload):
    payload = unwrap(payload)
    if not isinstance(payload, dict):
        return {}
    teams = payload.get("teams")
    if not isinstance(teams, list):
        for key in ("tournament", "competition"):
            nested = payload.get(key)
            if isinstance(nested, dict) and isinstance(nested.get("teams"), list):
                teams = nested["teams"]
                break
    if not isinstance(teams, list):
        return {}
    found = {}
    for item in teams:
        if not isinstance(item, dict):
            continue
        name = team_name(item)
        roster = extract_roster(item)
        if name and roster:
            found[canon(name)] = roster
    return found


def extract_single_roster(payload):
    payload = unwrap(payload)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("roster", "squad", "players"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
            if isinstance(val, dict):
                for inner in ("players", "squad"):
                    if isinstance(val.get(inner), list):
                        return val[inner]
    return []


def normalize_position(value):
    v = str(value or "").strip().lower()
    if v in {"gk", "goalkeeper", "goalie"}:
        return "GK"
    if v in {"df", "d", "defender", "defence", "defense", "back"}:
        return "DF"
    if v in {"mf", "m", "midfielder", "midfield"}:
        return "MF"
    if v in {"fw", "f", "forward", "attacker", "striker", "attack"}:
        return "FW"
    return None


def player_record(obj, year, team, source_url):
    if not isinstance(obj, dict):
        return None
    player_name = obj.get("name") or obj.get("fullName") or obj.get("player")
    if isinstance(player_name, dict):
        player_name = player_name.get("name") or player_name.get("fullName")
    if not player_name:
        return None
    club = obj.get("club")
    club_name = club.get("name") if isinstance(club, dict) else club
    club_country = club.get("country") if isinstance(club, dict) else obj.get("clubCountry")
    raw_position = obj.get("position")
    if isinstance(raw_position, dict):
        raw_position = raw_position.get("name") or raw_position.get("code")
    return {
        "Year": int(year), "Team": team,
        "Player": str(player_name), "FullName": obj.get("fullName"),
        "Jersey": obj.get("jersey"), "Position": normalize_position(raw_position),
        "PositionRaw": raw_position, "Born": obj.get("born") or obj.get("dateOfBirth"),
        "AgeAtTournamentProvided": obj.get("ageAtTournament"),
        "Club": club_name, "ClubCountry": club_country,
        "PreTournamentCaps": obj.get("caps"),
        "PreTournamentNationalGoals": obj.get("nationalGoals"),
        "SourceURL": source_url,
    }


def summarize_players(players, target):
    df = players.copy()
    if df.empty:
        raise ValueError("No player records to summarize")
    date_map = pd.to_datetime(df["Year"].map(START_DATES))
    born = pd.to_datetime(df["Born"], errors="coerce")
    calc_age = (date_map - born).dt.days / 365.2425
    supplied_age = pd.to_numeric(df["AgeAtTournamentProvided"], errors="coerce")
    df["Age"] = calc_age.where(calc_age.between(15, 60), supplied_age)
    df.loc[~df["Age"].between(15, 60), "Age"] = np.nan
    df["Caps"] = pd.to_numeric(df["PreTournamentCaps"], errors="coerce")
    df.loc[df["Caps"] < 0, "Caps"] = np.nan
    rows = []
    for (year, team), g in df.groupby(["Year", "Team"], sort=True):
        n = len(g)
        rows.append({
            "Year": year,
            "Team": team,
            "SquadSize": n,
            "AvgSquadAge": g["Age"].mean(),
            "AgeCoverage": g["Age"].notna().mean(),
            "ForwardShare": (g["Position"] == "FW").sum() / g["Position"].notna().sum() if g["Position"].notna().any() else np.nan,
            "DefenderShare": (g["Position"] == "DF").sum() / g["Position"].notna().sum() if g["Position"].notna().any() else np.nan,
            "PositionCoverage": g["Position"].notna().mean(),
            "AvgPreTournamentCaps": g["Caps"].mean(),
            "CapsCoverage": g["Caps"].notna().mean(),
        })
    result = target.merge(pd.DataFrame(rows), how="left", on=["Year", "Team"], validate="one_to_one")
    return result


def merge_features(original, summary, filename):
    a = summary.rename(columns={c: f"Team{c}" for c in summary.columns if c not in ("Year", "Team")})
    b = summary.rename(columns={"Team": "Opponent", **{
        c: f"Opponent{c}" for c in summary.columns if c not in ("Year", "Team")
    }})
    out = original.merge(a, on=["Year", "Team"], how="left", validate="many_to_one")
    out = out.merge(b, on=["Year", "Opponent"], how="left", validate="many_to_one")
    for new_name, base in (
        ("AvgSquadAgeDiff", "AvgSquadAge"),
        ("ForwardShareDiff", "ForwardShare"),
        ("AvgPreTournamentCapsDiff", "AvgPreTournamentCaps"),
    ):
        out[new_name] = out[f"Team{base}"] - out[f"Opponent{base}"]
    if len(out) != len(original):
        raise RuntimeError("Unexpected number of rows after merge")
    # Retain only engineered differences and the original columns in the model-ready output.
    diff_cols = ["AvgSquadAgeDiff", "ForwardShareDiff", "AvgPreTournamentCapsDiff"]
    out = out[list(original.columns) + diff_cols]
    out.to_csv(ROOT / filename, index=False)


def read_api_key():
    """Never store credentials in this shareable Python source file."""
    key = os.environ.get("ZAFRONIX_API_KEY", "").strip()
    if key:
        return key
    if API_KEY_FILE.is_file():
        key = API_KEY_FILE.read_text(encoding="utf-8-sig").strip()
        if key:
            return key
    return getpass("Zafronix API key: ").strip()


def main():
    train, test, target = read_inputs()
    target.to_csv(ROOT / "Euro_required_team_years.csv", index=False)
    print(f"Requested: {target.Team.nunique()} countries, {len(target)} team-year squads, years {sorted(target.Year.unique())}")

    key = read_api_key()
    if not key:
        print("No API key supplied; only the team-year inventory CSV has been generated.")
        return
    session = requests.Session()
    session.headers.update({"X-API-Key": key, "Accept": "application/json"})

    all_players = []
    missing = []
    for year, year_target in target.groupby("Year", sort=True):
        url = f"{API}/tournaments/{year}"
        full = fetch(session, url, CACHE / f"tournament_{year}.json")
        bulk = extract_tournament_squads(full)
        print(f"{year}: full tournament response has {len(bulk)} squad records")
        for team in year_target.Team.tolist():
            roster = bulk.get(canon(team), [])
            source_url = url
            if not roster:
                # Useful if a full-tournament response has no squads, or a country's name differs.
                names = [team]
                if team == "Czech Republic": names += ["Czechia"]
                if team == "North Macedonia": names += ["Macedonia"]
                if team == "Ireland": names += ["Republic of Ireland"]
                if team == "Turkey": names += ["Türkiye"]
                for api_name in names:
                    url_roster = f"{API}/teams/{quote(api_name, safe='')}/roster"
                    path = CACHE / f"roster_{year}_{slug(api_name)}.json"
                    resp = fetch(session, url_roster, path, params={"year": int(year)})
                    roster = extract_single_roster(resp)
                    if roster:
                        source_url = f"{url_roster}?year={year}"
                        break
            if not roster:
                missing.append({"Year": int(year), "Team": team, "Reason": "No roster returned"})
                print(f"  MISSING: {team} {year}")
                continue
            records = [player_record(item, year, team, source_url) for item in roster]
            records = [rec for rec in records if rec is not None]
            if not records:
                missing.append({"Year": int(year), "Team": team, "Reason": "Roster has no identifiable player names"})
                continue
            all_players.extend(records)
            print(f"  {team}: {len(records)} players")

    missing_df = pd.DataFrame(missing, columns=["Year", "Team", "Reason"])
    missing_df.to_csv(ROOT / "Euro_missing_squads.csv", index=False)
    if not all_players:
        raise RuntimeError("No usable rosters were returned; inspect the API's JSON schema and cached files.")
    players = pd.DataFrame(all_players).drop_duplicates(subset=["Year", "Team", "Player"])
    players.to_csv(ROOT / "Euro_all_players.csv", index=False)
    summary = summarize_players(players, target)
    summary.to_csv(ROOT / "Euro_squad_summary.csv", index=False)
    print(f"Saved {len(players)} players and {summary.SquadSize.notna().sum()}/{len(target)} team/year summaries")

    if missing:
        print(f"WARNING: {len(missing)} team/year squads are missing. "
              "Model-ready merged files were NOT created; check Euro_missing_squads.csv")
    else:
        merge_features(train, summary, "EuroTraining_with_squad_features.csv")
        merge_features(test, summary, "EuroTest_with_squad_features.csv")
        print("Saved enriched train/test files, preserving all original observations and columns.")

    print("Important: missing DOB/caps/position values produce missing summary features. "
          "Check coverage before modeling. Never use post-tournament goals or tournament honors as input features.")


if __name__ == "__main__":
    main()
