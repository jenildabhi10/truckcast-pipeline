#!/usr/bin/env python3
"""Load TruckCast data into Postgres (Supabase): bronze -> silver -> gold.

Reads the connection string from the DATABASE_URL environment variable, or
from a .env file in the project folder (food-truck-project/.env). The .env
file is git-ignored; never commit it.

Usage (from anywhere):
    python pipeline/load.py --backfill            # first load: history + every raw/date=* folder
    python pipeline/load.py --date 2026-12-27     # one day (the daily run)
    python pipeline/load.py                       # today's date in Los Angeles time
    python pipeline/load.py --date 2026-12-27 --generate   # make the day's raw files first if missing

What one run does, inside a single transaction (all or nothing):
  1. Creates the schemas and tables if they don't exist (pipeline/sql/01_schema.sql).
  2. Loads bronze: the files exactly as written, every value as text. Each source
     is a batch ('reference', 'history' or one date); its old rows are deleted
     before it is reloaded, so rerunning a day never duplicates anything.
  3. Rebuilds silver (02_silver.sql) and gold (03_gold.sql) for the dates loaded.

Every date is a calendar day in America/Los_Angeles.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import psycopg

PROJECT = Path(__file__).resolve().parents[1]
SQL_DIR = Path(__file__).resolve().parent / "sql"
TZ = ZoneInfo("America/Los_Angeles")

# bronze table -> columns, in the same order as the CSV files
TABLES = {
    "trucks": ["truck_id", "truck_name", "cuisine", "avg_ticket_usd", "daily_capacity_orders",
               "launch_date", "weekly_day_off"],
    "locations": ["location_id", "location_name", "neighborhood", "zone", "latitude", "longitude",
                  "foot_traffic_index", "daily_permit_fee_usd"],
    "daily_sales": ["sale_id", "date", "truck_id", "location_id", "orders", "revenue_usd", "sold_out"],
    "weather": ["date", "high_temp_f", "low_temp_f", "precip_mm"],
    "events": ["event_id", "date", "location_id", "event_type", "event_name", "expected_attendance"],
    "traffic": ["date", "location_id", "congestion_index"],
    "holidays": ["date", "holiday_name", "fleet_closed"],
}
REFERENCE = ["trucks", "locations"]
DAILY = ["daily_sales", "weather", "events", "traffic", "holidays"]


# --------------------------------------------------------------------------
# Connection
# --------------------------------------------------------------------------
def read_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env reader: KEY=value lines, # comments, optional quotes."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        out[key] = val
    return out


def database_url(env_file: Path) -> str:
    url = os.environ.get("DATABASE_URL") or read_dotenv(env_file).get("DATABASE_URL")
    if not url or "YOUR-PASSWORD" in url:
        sys.exit(f"No DATABASE_URL found. Set it as an environment variable or put it in {env_file} "
                 "(copy .env.example). See README, 'Database'.")
    return url


# --------------------------------------------------------------------------
# Bronze: files -> text rows
# --------------------------------------------------------------------------
def read_csv(path: Path, table: str) -> list[list[str]]:
    """Rows of a CSV as text, checked against the expected header."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return []
        if header != TABLES[table]:
            raise ValueError(f"{path}: expected columns {TABLES[table]}, got {header}")
        return [row for row in reader if row]


def collect_batches(mode_dates: list[date] | None, include_history: bool,
                    raw_dir: Path) -> tuple[dict[str, list[tuple]], list[str]]:
    """Return {table: [rows with _batch, _row, _source_file]} and the batch names."""
    rows: dict[str, list[tuple]] = {t: [] for t in TABLES}
    batches = ["reference"]

    def add(table: str, path: Path, batch: str) -> None:
        rel = str(path.relative_to(PROJECT))
        for i, r in enumerate(read_csv(path, table), start=1):
            rows[table].append((*r, batch, i, rel))

    for t in REFERENCE:
        add(t, PROJECT / "data" / f"{t}.csv", "reference")
    if include_history:
        batches.append("history")
        for t in DAILY:
            add(t, PROJECT / "data" / f"{t}.csv", "history")
    for d in mode_dates or []:
        folder = raw_dir / f"date={d.isoformat()}"
        if not folder.is_dir():
            raise FileNotFoundError(
                f"{folder} doesn't exist. Make it first: python pipeline/daily_generate.py --date {d}"
                " (or add --generate).")
        batches.append(d.isoformat())
        for t in DAILY:
            add(t, folder / f"{t}.csv", d.isoformat())
    return rows, batches


def load_bronze(cur: psycopg.Cursor, rows: dict[str, list[tuple]], batches: list[str]) -> int:
    total = 0
    for table, cols in TABLES.items():
        cur.execute(f"DELETE FROM bronze.{table} WHERE _batch = ANY(%s)", (batches,))
        if not rows[table]:
            continue
        all_cols = ", ".join(cols + ["_batch", "_row", "_source_file"])
        with cur.copy(f"COPY bronze.{table} ({all_cols}) FROM STDIN") as cp:
            for r in rows[table]:
                cp.write_row(r)
        total += len(rows[table])
    return total


# --------------------------------------------------------------------------
# Silver and gold
# --------------------------------------------------------------------------
def run_sql(conn: psycopg.Connection, name: str, params: dict | None = None) -> None:
    sql = (SQL_DIR / name).read_text()
    # ClientCursor binds parameters on the client, so one file can hold many statements
    with psycopg.ClientCursor(conn) as cur:
        cur.execute(sql, params)


def short_batches(batches: list[str]) -> list[str]:
    """For the run log: list named batches, and squeeze many daily ones into 'first..last'."""
    named = [b for b in batches if not b[:1].isdigit()]
    days = [b for b in batches if b[:1].isdigit()]
    return named + (days if len(days) <= 3 else [f"{days[0]}..{days[-1]} ({len(days)} days)"])


def la_today() -> date:
    return datetime.now(TZ).date()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--backfill", action="store_true",
                   help="load the 2024-2025 history and every raw/date=* folder, then rebuild silver and gold")
    g.add_argument("--date", help="load one day (YYYY-MM-DD, or 'today' / 'yesterday' in LA time)")
    ap.add_argument("--generate", action="store_true",
                    help="with --date: make the day's raw files first if they're missing")
    ap.add_argument("--raw-dir", type=Path, default=PROJECT / "raw")
    ap.add_argument("--env-file", type=Path, default=PROJECT / ".env")
    args = ap.parse_args(argv)

    started = datetime.now(TZ)
    if args.backfill:
        dates = sorted(date.fromisoformat(p.name[5:]) for p in args.raw_dir.glob("date=*") if p.is_dir())
        include_history, mode = True, "backfill"
        date_from = date(2024, 1, 1)
        date_to = max(dates) if dates else date(2025, 12, 31)
    else:
        d = (args.date or "today").strip().lower()
        if d == "today":
            day = la_today()
        elif d == "yesterday":
            day = date.fromordinal(la_today().toordinal() - 1)
        else:
            day = date.fromisoformat(d)
        if args.generate and not (args.raw_dir / f"date={day}").is_dir():
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import daily_generate
            daily_generate.main(["--date", day.isoformat(), "--raw-dir", str(args.raw_dir)])
        dates, include_history, mode = [day], False, "date"
        date_from = date_to = day

    try:
        rows, batches = collect_batches(dates, include_history, args.raw_dir)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    url = database_url(args.env_file)

    with psycopg.connect(url, connect_timeout=20) as conn:   # one transaction; commits on success
        run_sql(conn, "01_schema.sql")
        with conn.cursor() as cur:
            n = load_bronze(cur, rows, batches)
        params = {"date_from": date_from, "date_to": date_to}
        run_sql(conn, "02_silver.sql", params)
        run_sql(conn, "03_gold.sql", params)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO bronze.load_runs (mode, batches, date_from, date_to, rows_loaded, started_at)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (mode, short_batches(batches), date_from, date_to, n, started))
            cur.execute("SELECT count(*) FROM silver.daily_sales WHERE date BETWEEN %s AND %s",
                        (date_from, date_to))
            silver_n = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM gold.truck_day WHERE date BETWEEN %s AND %s",
                        (date_from, date_to))
            gold_n = cur.fetchone()[0]

    span = f"{date_from}" if date_from == date_to else f"{date_from} to {date_to}"
    print(f"{mode}: {n:,} bronze rows from {len(batches)} batches; "
          f"{span}: {silver_n:,} clean sales, {gold_n:,} model-ready rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
