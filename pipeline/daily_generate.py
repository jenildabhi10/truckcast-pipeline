#!/usr/bin/env python3
"""Daily feed: generate one new day of raw food truck data.

The 2024-2025 history in data/ is the backfill. This script plays the same
simulated world forward one day at a time, the way a real point-of-sale export,
weather feed, event calendar and traffic feed would land each morning.

Each run writes one raw (bronze) partition:

    raw/date=YYYY-MM-DD/
        daily_sales.csv   same columns as data/daily_sales.csv
        weather.csv       same columns as data/weather.csv (one row)
        events.csv        same columns as data/events.csv (0 or more rows)
        traffic.csv       same columns as data/traffic.csv (18 rows)
        holidays.csv      same columns as data/holidays.csv (0 or 1 row)

and the matching truth for scoring to answer_key/daily/date=YYYY-MM-DD/true_demand.csv.

Usage (from anywhere):
    python pipeline/daily_generate.py                     # next missing day
    python pipeline/daily_generate.py --date 2026-01-15   # one given day
    python pipeline/daily_generate.py --through 2026-03-31  # every missing day up to that date

Rules it follows:
- Same hidden patterns (P1-P7, P9-P11), noise and parking habits as generate_data.py,
  because it calls that file's own functions (simulate_day, make_weather, ...).
- Deterministic per date: a day's files depend only on --seed and the date, so a
  rerun rewrites identical bytes (idempotent) and days can be made in any order.
- Weather carries over from the day before (warm spells and rain spells continue).
- Planted data-quality issues at the history's rates: POS outages (missing orders
  and revenue), duplicate rows, messy location codes, weather gaps, and one month a
  year where one truck's revenue is logged in cents instead of dollars.
- Plain files only: no database or cloud code.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import generate_data as gd  # noqa: E402  (the world's rules live there)

HISTORY_END = pd.Timestamp(gd.END)
FEED_START = HISTORY_END + pd.Timedelta(days=1)

# Data-quality rates, matched to the history (see answer_key/ANSWER_KEY.md, D1-D5)
P_POS_OUTAGE = 0.015      # D1 orders and revenue missing
P_DUPLICATE = 0.006       # D2 row sent twice by a POS re-sync
P_TEMP_GAP = 0.02         # D3 temperatures missing
P_RAIN_GAP = 0.01         # D3 rainfall missing
P_MESSY_CODE = 0.004      # D5 lowercase or trailing-space location code

# Separate random streams per date, so changing one part never shifts another
WEATHER, EVENTS, TRAFFIC, SALES, QUALITY = range(1, 6)


def day_rng(seed: int, d: pd.Timestamp, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, int(d.strftime("%Y%m%d")), stream])


# --------------------------------------------------------------------------
# US public holidays, by rule (reproduces the 2024-2025 list in generate_data.py)
# --------------------------------------------------------------------------
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = (date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1))
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def us_holidays(year: int) -> dict[str, tuple[str, bool]]:
    """date -> (holiday_name, fleet_closed). The fleet closes on Thanksgiving and Christmas."""
    h = {
        date(year, 1, 1): ("New Year's Day", False),
        _nth_weekday(year, 1, 0, 3): ("MLK Day", False),
        _nth_weekday(year, 2, 0, 3): ("Presidents Day", False),
        _last_weekday(year, 5, 0): ("Memorial Day", False),
        date(year, 7, 4): ("Independence Day", False),
        _nth_weekday(year, 9, 0, 1): ("Labor Day", False),
        _nth_weekday(year, 11, 3, 4): ("Thanksgiving", True),
        date(year, 12, 25): ("Christmas", True),
    }
    return {d.isoformat(): v for d, v in sorted(h.items())}


# --------------------------------------------------------------------------
# The world: fixed tables, hidden truck traits, weather state at history end
# --------------------------------------------------------------------------
class World:
    def __init__(self, seed: int):
        """Replays generate_data.py's random draws (same order, same seed) to get
        the exact truck traits and the weather state on the last history day."""
        self.seed = seed
        self.trucks, self.locs = gd.base_tables()
        self.loc_by_id = self.locs.set_index("location_id")
        self.all_locs = self.locs.location_id.tolist()
        rng = np.random.default_rng(seed)
        dates = pd.date_range(gd.START, gd.END, freq="D")
        weather = gd.make_weather(dates, rng)
        events = gd.make_events(dates, rng)
        gd.make_traffic(dates, self.locs, weather, events, rng)
        self.traits = gd.make_traits(self.trucks, self.locs, rng)
        self.history_weather_state = weather.attrs["end_state"]
        self._weather: dict[pd.Timestamp, pd.DataFrame] = {}
        self._state: dict[pd.Timestamp, tuple[float, bool]] = {HISTORY_END: self.history_weather_state}

    def weather(self, d: pd.Timestamp) -> pd.DataFrame:
        """Clean weather for day d, continuing the weather chain from the history."""
        if d not in self._weather:
            # walk forward from the last day whose end-of-day state is known
            known = max(k for k in self._state if k < d)
            for day in pd.date_range(known + pd.Timedelta(days=1), d, freq="D"):
                w = gd.make_weather(pd.DatetimeIndex([day]), day_rng(self.seed, day, WEATHER),
                                    self._state[day - pd.Timedelta(days=1)])
                self._state[day], self._weather[day] = w.attrs["end_state"], w
        return self._weather[d]


# --------------------------------------------------------------------------
# One day
# --------------------------------------------------------------------------
def make_day(world: World, d: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    ymd, ds = d.strftime("%Y%m%d"), d.strftime("%Y-%m-%d")
    days = pd.DatetimeIndex([d])

    weather = world.weather(d)
    events = gd.make_events(days, day_rng(world.seed, d, EVENTS))
    events["event_id"] = [f"E{ymd}{i:02d}" for i in range(1, len(events) + 1)]
    traffic = gd.make_traffic(days, world.locs, weather, events, day_rng(world.seed, d, TRAFFIC))
    hol = us_holidays(d.year).get(ds)

    cong = traffic.set_index(["date", "location_id"]).congestion_index
    evs = events if len(events) else None
    rows = gd.simulate_day(d, world.trucks, world.loc_by_id, world.all_locs, world.traits,
                           weather.high_temp_f.iat[0], weather.precip_mm.iat[0], evs, cong, hol,
                           day_rng(world.seed, d, SALES))
    cols = ["date", "truck_id", "location_id", "orders", "revenue_usd", "sold_out",
            "expected_demand", "true_demand", "event_type", "same_cuisine_neighbors", "other_neighbors"]
    full = pd.DataFrame(rows, columns=cols)
    full.insert(0, "sale_id", [f"S{ymd}{i:03d}" for i in range(1, len(full) + 1)])
    full["date"] = ds
    truth = full[["sale_id", "date", "truck_id", "location_id", "expected_demand", "true_demand",
                  "orders", "sold_out"]].copy()

    # ---------------- raw export with data-quality issues ----------------
    q = day_rng(world.seed, d, QUALITY)
    sales = full[["sale_id", "date", "truck_id", "location_id", "orders", "revenue_usd", "sold_out"]].copy()
    sales["orders"] = sales.orders.astype("Int64")
    sales["revenue_usd"] = sales.revenue_usd.astype(float)
    sales["location_id"] = sales.location_id.astype(object)
    n = len(sales)
    if n:
        out = q.random(n) < P_POS_OUTAGE                                     # D1
        sales.loc[out, "orders"] = pd.NA
        sales.loc[out, "revenue_usd"] = np.nan
        year_rng = np.random.default_rng([world.seed, d.year, 99])            # D4
        bad_month = 1 + year_rng.integers(12)
        bad_truck = world.trucks.truck_id.iloc[year_rng.integers(len(world.trucks))]
        if d.month == bad_month:
            m = sales.truck_id == bad_truck
            sales.loc[m, "revenue_usd"] = (sales.loc[m, "revenue_usd"] * 100).round(0)
        for i in np.flatnonzero(q.random(n) < P_MESSY_CODE):                 # D5
            code = sales.at[i, "location_id"]
            sales.at[i, "location_id"] = code.lower() if q.random() < 0.5 else code + " "
        dup = sales.iloc[np.flatnonzero(q.random(n) < P_DUPLICATE)]          # D2
        sales = pd.concat([sales, dup]).sort_values(["date", "truck_id"], kind="stable").reset_index(drop=True)

    weather_raw = weather.copy()
    weather_raw["date"] = ds
    if q.random() < P_TEMP_GAP:                                              # D3
        weather_raw[["high_temp_f", "low_temp_f"]] = np.nan
    if q.random() < P_RAIN_GAP:
        weather_raw["precip_mm"] = np.nan

    tables = {
        "daily_sales.csv": sales,
        "weather.csv": weather_raw,
        "events.csv": events.assign(date=ds),
        "traffic.csv": traffic.assign(date=ds),
        "holidays.csv": pd.DataFrame([(ds, *hol)] if hol else [],
                                     columns=["date", "holiday_name", "fleet_closed"]),
    }
    return tables, truth


def _write_partition(folder: Path, files: dict[str, pd.DataFrame]) -> None:
    """Write all files to a temp folder, then swap it in, so a partition is never half-written."""
    tmp = folder.with_name("." + folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, df in files.items():
        df.to_csv(tmp / name, index=False)
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(tmp, folder)


def write_day(world: World, d: pd.Timestamp, raw_dir: Path, key_dir: Path) -> dict:
    tables, truth = make_day(world, d)
    part = f"date={d:%Y-%m-%d}"
    _write_partition(raw_dir / part, tables)
    _write_partition(key_dir / part, {"true_demand.csv": truth})
    w = tables["weather.csv"].iloc[0]
    return {"date": f"{d:%Y-%m-%d}", "trucks_out": len(truth), "sales_rows": len(tables["daily_sales.csv"]),
            "events": len(tables["events.csv"]), "precip_mm": w.precip_mm, "high_f": w.high_temp_f}


def existing_days(raw_dir: Path) -> set[pd.Timestamp]:
    if not raw_dir.exists():
        return set()
    return {pd.Timestamp(p.name[5:]) for p in raw_dir.glob("date=*") if p.is_dir()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--date", help="make this one day (YYYY-MM-DD); rewrites it if it exists")
    g.add_argument("--through", help="make every missing day from the next one up to this date")
    ap.add_argument("--seed", type=int, default=42, help="world seed; must match generate_data.py (default 42)")
    ap.add_argument("--raw-dir", type=Path, default=PROJECT / "raw")
    ap.add_argument("--answer-dir", type=Path, default=PROJECT / "answer_key" / "daily")
    args = ap.parse_args(argv)

    have = existing_days(args.raw_dir)
    nxt = max(have | {HISTORY_END}) + pd.Timedelta(days=1)
    if args.date:
        todo = [pd.Timestamp(args.date)]
    elif args.through:
        todo = [d for d in pd.date_range(FEED_START, args.through, freq="D") if d not in have]
    else:
        todo = [nxt]
    if any(d < FEED_START for d in todo):
        ap.error(f"the daily feed starts on {FEED_START:%Y-%m-%d}; earlier days come from generate_data.py")
    if not todo:
        print("Nothing to do: every day up to that date already exists.")
        return 0

    world = World(args.seed)
    for d in todo:
        s = write_day(world, d, args.raw_dir, args.answer_dir)
        print(f"{s['date']}: {s['trucks_out']} trucks out, {s['sales_rows']} sales rows, "
              f"{s['events']} events, high {s['high_f']}F, rain {s['precip_mm']} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
