#!/usr/bin/env python3
"""Forecast tomorrow's sales and plan where each truck parks.

Reads gold.truck_day from Postgres (Supabase), trains a LightGBM model on every
day before the plan date, then assigns each available truck to a spot with a
greedy planner, and writes the plan to gold.recommendations.

Usage (from anywhere, after pipeline/load.py has loaded the latest day):
    python pipeline/predict.py                     # plan tomorrow (Los Angeles time)
    python pipeline/predict.py --date 2026-06-13   # plan any date (backtest a past day)
    python pipeline/predict.py --date 2026-06-13 --dry-run   # print the plan, write nothing

What one run does:
  1. Creates gold.predict_runs and gold.recommendations if they don't exist
     (pipeline/sql/04_predictions.sql).
  2. Holdout check: trains on everything before the last 28 days of data, scores
     those 28 days, and compares the error with a simple baseline (the truck's
     7-day average). Both numbers go into gold.predict_runs.
  3. Trains the final model on every day before the plan date (POS outage rows
     left out, since their orders are unknown).
  4. Works out which trucks go out using only what is known the evening before:
     launched, not their weekly day off, fleet not closed for the holiday.
  5. Gets the plan date's weather, events and traffic from the forecast feed
     (see README, "Forecast and plan") and plans spots greedily:
     profit = min(predicted orders, capacity) x average ticket - permit fee,
     re-predicting every truck at a spot when another truck joins it.
  6. Replaces the plan date's rows in gold.recommendations and logs the run,
     in one transaction (all or nothing). Rerunning a date gives the same plan.

Every date is a calendar day in America/Los_Angeles.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

PIPELINE = Path(__file__).resolve().parent
PROJECT = PIPELINE.parent
sys.path.insert(0, str(PIPELINE))
from load import TZ, database_url, la_today, run_sql  # noqa: E402  (same connection rules as the loader)

MODEL_VERSION = "lgbm-v1"
HOLDOUT_DAYS = 28
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42,
              deterministic=True, force_col_wise=True, verbose=-1)

CAT = ["truck_id", "location_id", "cuisine", "zone"]
NUM = ["day_of_week", "is_weekend", "month", "is_holiday", "high_temp_f", "precip_mm", "is_rainy",
       "congestion_index", "event_count", "event_attendance", "has_concert", "has_sports_game",
       "has_farmers_market", "has_festival", "same_cuisine_neighbors", "other_neighbors",
       "foot_traffic_index", "truck_age_days", "truck_orders_avg_7", "truck_orders_avg_28",
       "truck_spot_orders_avg", "truck_spot_visits_before"]
EVENT_TYPES = ["concert", "sports_game", "farmers_market", "festival"]
FEED_FILES = ["weather", "events", "traffic", "holidays"]   # never daily_sales


# --------------------------------------------------------------------------
# Reading from Postgres
# --------------------------------------------------------------------------
def to_float(v) -> float:
    """Decimal, bool, int or empty -> float (empty -> NaN)."""
    return np.nan if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else float(v)


def query(conn: psycopg.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def read_inputs(conn: psycopg.Connection, plan_date: date) -> dict[str, pd.DataFrame]:
    gold = query(conn, "SELECT * FROM gold.truck_day WHERE date < %s ORDER BY date, truck_id", (plan_date,))
    trucks = query(conn, "SELECT * FROM silver.trucks ORDER BY truck_id")
    spots = query(conn, "SELECT * FROM silver.locations ORDER BY location_id")
    weather = query(conn, "SELECT * FROM silver.weather WHERE date < %s ORDER BY date", (plan_date,))
    for df in (gold, trucks, spots, weather):     # Postgres numeric arrives as Decimal
        for c in df.columns:
            if df[c].map(lambda v: isinstance(v, Decimal)).any():
                df[c] = df[c].map(to_float)
    gold["date"] = pd.to_datetime(gold["date"])
    return {"gold": gold, "trucks": trucks.set_index("truck_id"), "spots": spots.set_index("location_id"),
            "weather": weather}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class Features:
    """Turns rows into the model's input, with fixed category lists so training
    and planning always agree on what each truck, spot, cuisine and zone is."""

    def __init__(self, trucks: pd.DataFrame, spots: pd.DataFrame):
        self.cats = {"truck_id": sorted(trucks.index), "location_id": sorted(spots.index),
                     "cuisine": sorted(trucks["cuisine"].unique()), "zone": sorted(spots["zone"].unique())}

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(index=frame.index)
        for c in CAT:
            x[c] = pd.Categorical(frame[c], categories=self.cats[c])
        for c in NUM:
            x[c] = frame[c].astype(object).map(to_float).astype(float)
        return x


def train(rows: pd.DataFrame, feats: Features) -> lgb.LGBMRegressor:
    rows = rows[rows["orders"].notna()]
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(feats(rows), rows["orders"].astype(float))
    return model


def holdout_check(gold: pd.DataFrame, feats: Features) -> dict:
    """Train on everything before the last 28 days of data, score those 28 days."""
    last = gold["date"].max()
    start = last - pd.Timedelta(days=HOLDOUT_DAYS - 1)
    tr, te = gold[gold["date"] < start], gold[(gold["date"] >= start) & gold["orders"].notna()]
    if tr["orders"].notna().sum() < 1000 or te.empty:
        return {"holdout_from": None, "holdout_to": None, "holdout_rows": None,
                "mae_model": None, "mae_baseline": None}
    pred = train(tr, feats).predict(feats(te)).clip(min=0)
    y = te["orders"].astype(float).to_numpy()
    # baseline: the truck's last-7-working-days average, falling back to its 28-day average
    base = te["truck_orders_avg_7"].astype(float).fillna(te["truck_orders_avg_28"].astype(float))
    base = base.fillna(float(tr["orders"].astype(float).mean())).to_numpy()
    return {"holdout_from": start.date(), "holdout_to": last.date(), "holdout_rows": len(te),
            "mae_model": round(float(np.abs(pred - y).mean()), 2),
            "mae_baseline": round(float(np.abs(base - y).mean()), 2)}


# --------------------------------------------------------------------------
# What is known the evening before the plan date
# --------------------------------------------------------------------------
def read_feed(plan_date: date, raw_dir: Path, seed: int) -> tuple[dict[str, pd.DataFrame], str]:
    """The plan date's weather, events, traffic and holiday.

    This synthetic world has no separate forecast service, so the day's own
    weather/events/traffic files act as the forecast that would arrive the
    evening before. If raw/date=D already exists we read those four files
    (never its daily_sales.csv). Otherwise we build them in memory with
    daily_generate.py's own functions and throw that day's sales away unseen;
    nothing is written to raw/ or answer_key/."""
    folder = raw_dir / f"date={plan_date.isoformat()}"
    if folder.is_dir():
        feed = {t: pd.read_csv(folder / f"{t}.csv") for t in FEED_FILES}
        source = f"raw/date={plan_date} (weather, events, traffic, holidays)"
    else:
        import daily_generate as dg
        tables, _ = dg.make_day(dg.World(seed), pd.Timestamp(plan_date))   # sales and truth discarded
        feed = {t: tables[f"{t}.csv"].reset_index(drop=True) for t in FEED_FILES}
        source = "simulated forecast feed (daily_generate, sales discarded)"
    for t in ("events", "traffic"):
        if len(feed[t]):
            feed[t]["location_id"] = feed[t]["location_id"].astype(str).str.strip().str.upper()
    return feed, source


def day_features(plan_date: date, feed: dict[str, pd.DataFrame], past_weather: pd.DataFrame) -> dict:
    w = feed["weather"].iloc[0] if len(feed["weather"]) else pd.Series(dtype=float)

    def known(col: str) -> float:
        v = pd.to_numeric(w.get(col), errors="coerce")
        if pd.notna(v):
            return float(v)
        prev = pd.to_numeric(past_weather[col], errors="coerce").dropna()   # gap: use the last known day
        return float(prev.iloc[-1]) if len(prev) else np.nan

    high, precip = known("high_temp_f"), known("precip_mm")
    hol = feed["holidays"]
    return {"day_of_week": plan_date.weekday(), "is_weekend": plan_date.weekday() >= 5,
            "month": plan_date.month, "is_holiday": len(hol) > 0,
            "fleet_closed": bool(len(hol) and str(hol["fleet_closed"].iloc[0]).strip().lower() == "true"),
            "high_temp_f": high, "precip_mm": precip,
            "is_rainy": (precip >= 1) if pd.notna(precip) else np.nan}


def spot_features(spots: pd.DataFrame, feed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = pd.DataFrame(index=spots.index)
    out["zone"] = spots["zone"]
    out["foot_traffic_index"] = spots["foot_traffic_index"].astype(float)
    out["permit_fee"] = spots["daily_permit_fee_usd"].astype(float)
    tr = feed["traffic"]
    out["congestion_index"] = (tr.groupby("location_id")["congestion_index"].mean()
                               if len(tr) else pd.Series(dtype=float))
    ev = feed["events"]
    if len(ev):
        g = ev.groupby("location_id")
        out["event_count"] = g.size()
        out["event_attendance"] = g["expected_attendance"].sum()
        for t in EVENT_TYPES:
            out["has_" + t] = ev["event_type"].eq(t).groupby(ev["location_id"]).any()
    else:
        for c in ["event_count", "event_attendance"] + ["has_" + t for t in EVENT_TYPES]:
            out[c] = 0
    cols = ["event_count", "event_attendance"] + ["has_" + t for t in EVENT_TYPES]
    out[cols] = out[cols].fillna(0).astype(float)
    return out


def available_trucks(trucks: pd.DataFrame, plan_date: date, fleet_closed: bool) -> list[str]:
    if fleet_closed:
        return []
    dow = plan_date.strftime("%a")      # Mon, Tue, ...
    launched = pd.to_datetime(trucks["launch_date"]).dt.date <= plan_date
    off = trucks["weekly_day_off"].astype(str).str.strip().str[:3].str.title() == dow
    return trucks.index[launched & ~off].tolist()


def history_features(gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same definitions as gold.truck_day, computed as of the plan date:
    average orders over the truck's last 7 / 28 working days, and its average
    orders and number of visits at each spot (outage days count as visits)."""
    g = gold.sort_values(["truck_id", "date"])
    by_truck = g.groupby("truck_id")["orders"]
    truck = pd.DataFrame({
        "truck_orders_avg_7": by_truck.apply(lambda s: s.tail(7).astype(float).mean()),
        "truck_orders_avg_28": by_truck.apply(lambda s: s.tail(28).astype(float).mean())}).round(1)
    pair = g.assign(o=g["orders"].astype(float)).groupby(["truck_id", "location_id"])["o"]
    spot = pd.DataFrame({"truck_spot_orders_avg": pair.mean().round(1),
                         "truck_spot_visits_before": pair.size()})
    return truck, spot


# --------------------------------------------------------------------------
# Greedy planner
# --------------------------------------------------------------------------
class Planner:
    def __init__(self, model, feats, plan_date, day, trucks, spot_feats, truck_hist, pair_hist):
        self.model, self.feats, self.day = model, feats, day
        self.trucks, self.spot_feats = trucks, spot_feats
        self.truck_hist, self.pair_hist = truck_hist, pair_hist
        self.age = {t: (plan_date - pd.Timestamp(d).date()).days for t, d in trucks["launch_date"].items()}

    def rows(self, groups: list[tuple[str, list[str]]]) -> pd.DataFrame:
        """Feature rows for every truck in each (spot, trucks at that spot) group."""
        recs = []
        for g, (s, members) in enumerate(groups):
            cuisines = [self.trucks.at[u, "cuisine"] for u in members]
            for t, c in zip(members, cuisines):
                same = sum(x == c for x in cuisines) - 1
                recs.append((g, t, s, c, same, len(members) - 1 - same))
        f = pd.DataFrame(recs, columns=["group", "truck_id", "location_id", "cuisine",
                                        "same_cuisine_neighbors", "other_neighbors"])
        for k, v in self.day.items():
            f[k] = v
        f = f.join(self.spot_feats, on="location_id").join(self.truck_hist, on="truck_id")
        f = f.join(self.pair_hist, on=["truck_id", "location_id"])
        f["truck_spot_visits_before"] = f["truck_spot_visits_before"].fillna(0)
        f["truck_age_days"] = f["truck_id"].map(self.age)
        f["pred"] = self.model.predict(self.feats(f)).clip(min=0)
        cap = f["truck_id"].map(self.trucks["daily_capacity_orders"]).astype(float)
        ticket = f["truck_id"].map(self.trucks["avg_ticket_usd"]).astype(float)
        f["capped"] = np.minimum(f["pred"], cap)
        f["revenue"] = f["capped"] * ticket
        f["profit"] = f["revenue"] - f["permit_fee"]
        return f

    def plan(self, working: list[str]) -> tuple[pd.DataFrame, list[str]]:
        """Add the truck + spot that raises the day's total profit most, repeat.
        Only trucks at the chosen spot change, so each option is scored by the
        profit it adds there (same choice as re-scoring the whole plan)."""
        at = {s: [] for s in self.spot_feats.index}
        spot_profit = {s: 0.0 for s in at}
        free, order = list(working), []
        while free:
            options = [(t, s) for t in free for s in at]
            f = self.rows([(s, at[s] + [t]) for t, s in options])
            gain = f.groupby("group")["profit"].sum().to_numpy() - np.array([spot_profit[s] for _, s in options])
            i = int(np.argmax(gain))
            t, s = options[i]
            at[s].append(t)
            spot_profit[s] = float(f.loc[f["group"] == i, "profit"].sum())
            free.remove(t)
            order.append(t)
        final = self.rows([(s, m) for s, m in at.items() if m])
        final["pick_order"] = final["truck_id"].map({t: k + 1 for k, t in enumerate(order)})
        return final.sort_values("pick_order").reset_index(drop=True), order


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def write_plan(conn: psycopg.Connection, plan_date: date, run: dict, plan: pd.DataFrame) -> int:
    with conn.cursor() as cur:
        cols = list(run)
        cur.execute(f"INSERT INTO gold.predict_runs ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
                    " RETURNING run_id", [run[c] for c in cols])
        run_id = cur.fetchone()[0]
        cur.execute("DELETE FROM gold.recommendations WHERE plan_date = %s", (plan_date,))
        rows = [(plan_date, r.truck_id, r.location_id, int(r.pick_order), r.cuisine, r.zone,
                 int(r.same_cuisine_neighbors), int(r.other_neighbors),
                 round(float(r.pred), 1), round(float(r.capped), 1), round(float(r.revenue), 2),
                 round(float(r.permit_fee), 2), round(float(r.profit), 2), MODEL_VERSION, run_id)
                for r in plan.itertuples()]
        if rows:
            cur.executemany(
                "INSERT INTO gold.recommendations (plan_date, truck_id, location_id, pick_order, cuisine, zone,"
                " same_cuisine_neighbors, other_neighbors, predicted_orders, capped_orders,"
                " predicted_revenue_usd, permit_fee_usd, predicted_profit_usd, model_version, run_id)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", rows)
    return run_id


def parse_date(text: str | None) -> date:
    t = (text or "tomorrow").strip().lower()
    today = la_today()
    return {"today": today, "tomorrow": today + timedelta(days=1)}.get(t) or date.fromisoformat(t)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="plan date: YYYY-MM-DD, 'today' or 'tomorrow' (default, LA time)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan but write nothing")
    ap.add_argument("--seed", type=int, default=42, help="world seed for the forecast feed (default 42)")
    ap.add_argument("--raw-dir", type=Path, default=PROJECT / "raw")
    ap.add_argument("--env-file", type=Path, default=PROJECT / ".env")
    args = ap.parse_args(argv)

    plan_date = parse_date(args.date)
    started, t0 = datetime.now(TZ), time.perf_counter()
    timings = {}

    with psycopg.connect(database_url(args.env_file), connect_timeout=20) as conn:   # one transaction
        if not args.dry_run:
            run_sql(conn, "04_predictions.sql")
        data = read_inputs(conn, plan_date)
        gold, trucks, spots = data["gold"], data["trucks"], data["spots"]
        if gold["orders"].notna().sum() < 1000:
            sys.exit(f"Not enough history before {plan_date} to train on. Run pipeline/load.py first.")
        last_day = gold["date"].max().date()
        if (plan_date - last_day).days > 1:
            print(f"Note: the latest loaded day is {last_day}, so the history features are "
                  f"{(plan_date - last_day).days - 1} day(s) old.")
        timings["read"] = time.perf_counter() - t0

        feats = Features(trucks, spots)
        check = holdout_check(gold, feats)
        timings["holdout"] = time.perf_counter() - t0 - sum(timings.values())

        feed, source = read_feed(plan_date, args.raw_dir, args.seed)
        day = day_features(plan_date, feed, data["weather"])
        fleet_closed = day.pop("fleet_closed")
        working = available_trucks(trucks, plan_date, fleet_closed)
        timings["feed"] = time.perf_counter() - t0 - sum(timings.values())

        plan = pd.DataFrame(columns=["truck_id", "location_id", "pick_order", "cuisine", "zone",
                                     "same_cuisine_neighbors", "other_neighbors", "pred", "capped",
                                     "revenue", "permit_fee", "profit"])
        if working:
            model = train(gold, feats)
            timings["train"] = time.perf_counter() - t0 - sum(timings.values())
            truck_hist, pair_hist = history_features(gold)
            planner = Planner(model, feats, plan_date, day, trucks, spot_features(spots, feed),
                              truck_hist, pair_hist)
            plan, _ = planner.plan(working)
            timings["plan"] = time.perf_counter() - t0 - sum(timings.values())

        run = {"plan_date": plan_date, "model_version": MODEL_VERSION,
               "trained_through": last_day if working else None,
               "train_rows": int(gold["orders"].notna().sum()) if working else 0,
               **check, "trucks_available": len(working), "fleet_closed": fleet_closed,
               "feed_source": source,
               "predicted_orders": int(round(plan["capped"].sum())) if len(plan) else 0,
               "predicted_revenue_usd": round(float(plan["revenue"].sum()), 2) if len(plan) else 0,
               "predicted_profit_usd": round(float(plan["profit"].sum()), 2) if len(plan) else 0,
               "started_at": started}
        run_id = None if args.dry_run else write_plan(conn, plan_date, run, plan)
        if args.dry_run:
            conn.rollback()

    # ---------------- report ----------------
    rain = "rain" if day.get("is_rainy") is True else "dry"
    print(f"Plan for {plan_date} ({plan_date:%A}), {day['high_temp_f']:.0f}F, {rain}; feed: {source}")
    if check["mae_model"] is not None:
        better = (1 - check["mae_model"] / check["mae_baseline"]) * 100
        print(f"Holdout {check['holdout_from']} to {check['holdout_to']} ({check['holdout_rows']} rows): "
              f"MAE {check['mae_model']:.1f} orders vs 7-day-average baseline {check['mae_baseline']:.1f} "
              f"({better:.0f}% lower)")
    if fleet_closed:
        print("Fleet closed (holiday): no trucks go out, empty plan saved.")
    elif not working:
        print("No trucks available on this date.")
    else:
        show = plan[["pick_order", "truck_id", "cuisine", "location_id", "zone", "pred", "capped", "profit"]]
        print(show.rename(columns={"pred": "pred_orders", "capped": "capped", "profit": "profit_usd"})
              .round(0).to_string(index=False))
        print(f"{len(plan)} trucks, {run['predicted_orders']:,} orders, "
              f"${run['predicted_revenue_usd']:,.0f} revenue, ${run['predicted_profit_usd']:,.0f} after permit fees "
              "(model's own estimate)")
    print("Timings: " + ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())
          + f", total {time.perf_counter() - t0:.1f}s")
    print("Dry run: nothing written." if args.dry_run else f"Saved to gold.recommendations (run {run_id}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
