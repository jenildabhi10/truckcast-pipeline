"""Score the parking planner against the simulator's true demand (2026 backtest).

For a sample of 2026 days it compares three plans for the same trucks that
actually went out that day:
  historical  where the operators really parked
  model       what pipeline/predict.py's planner picks, trained only on days
              before the plan date (same code as the nightly run)
  oracle      the same greedy planner, but fed the simulator's true demand
              (a ceiling for this planner, not the true optimum)

Each plan is scored with the generator's noise-free demand formula
(generate_data.py, the `mu = ...` line): min(expected orders, capacity) x ticket
minus permit fee. The script checks that its formula matches the answer key's
expected_demand for the historical plan before trusting it.

Needs: gold loaded through 2026 (pipeline/load.py --backfill), the answer key
(python generate_data.py and pipeline/daily_generate.py write it to
answer_key/), and DATABASE_URL. Read-only: it writes nothing to the database.

    python scripts/score_plans.py                  # every 5th day of 2026
    python scripts/score_plans.py --step 1         # every day (about 1 hour)
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--answer-key", type=Path, default=PROJ / "answer_key")
ap.add_argument("--step", type=int, default=5, help="score every Nth day (default 5)")
ap.add_argument("--out", type=Path, default=PROJ / "results" / "plan_backtest_2026.csv")
args = ap.parse_args()
AK, STEP = args.answer_key, args.step
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(PROJ / "pipeline"))
import predict as P
import psycopg
from load import database_url

import generate_data as G

trucks_t, locs_t = G.base_tables()
TR = trucks_t.set_index("truck_id"); LO = locs_t.set_index("location_id")
quality = pd.read_csv(AK / "truck_hidden_traits.csv").set_index("truck_id")["hidden_quality_multiplier"].to_dict()


def true_mu(d, plan, feed):
    """plan: list of (truck, loc). Noise-free demand per truck, generator formula."""
    w = feed["weather"].iloc[0]; temp, precip = float(w.high_temp_f), float(w.precip_mm)
    hol = len(feed["holidays"]) > 0
    dow = 5 if hol else d.day_of_week
    ev = feed["events"]; cong = feed["traffic"].set_index("location_id")["congestion_index"]
    ds = d.strftime("%Y-%m-%d"); years = (d - pd.Timestamp(G.START)).days / 365.25
    out = []
    for t, loc in plan:
        T, L = TR.loc[t], LO.loc[loc]
        same = sum(1 for o, l in plan if l == loc and TR.at[o, "cuisine"] == T.cuisine) - 1
        other = sum(1 for o, l in plan if l == loc) - 1 - same
        ev_mult = 1.0
        if len(ev) and (ev.location_id == loc).any():
            special, default = G.EVENT_BOOST[ev.loc[ev.location_id == loc, "event_type"].iloc[0]]
            ev_mult = special.get(T.cuisine, default)
        ramp = min(1.0, 0.55 + 0.45 * (d - T.launch_date).days / 60)
        mu = (G.BASE_DEMAND * L.foot_traffic_index * G.ZONE_DOW[L.zone][dow] * G.season_mult(L.zone, d)
              * G.FIT.get(T.cuisine, {}).get(L.zone, 1.0) * G.CUISINE_SCALE.get(T.cuisine, 1.0)
              * quality[t] * G.weather_mult(T.cuisine, temp, precip >= 2) * ev_mult
              * (0.80 if cong.get(loc, 0) > 0.75 else 1.0) * 0.70 ** same * 0.92 ** other
              * (1.10 if L.zone == "office" and d.day in (1, 15) else 1.0)
              * (1.30 if ds.endswith("07-04") and L.zone in ("beach", "park") else 1.0)
              * (1 + 0.10 * years) * ramp)
        out.append(mu)
    return np.array(out)


def profit(d, plan, feed):
    mu = true_mu(d, plan, feed)
    cap = np.array([TR.at[t, "daily_capacity_orders"] for t, _ in plan], float)
    tick = np.array([TR.at[t, "avg_ticket_usd"] for t, _ in plan], float)
    fee = np.array([LO.at[l, "daily_permit_fee_usd"] for _, l in plan], float)
    return float((np.minimum(mu, cap) * tick - fee).sum()), mu


def oracle(d, trucks, feed):
    """Greedy on true demand: base demand per (truck, spot) without crowding,
    then crowding from the plan, scoring only the spot that changes."""
    base = {}
    for t in trucks:
        for l in LO.index:
            base[(t, l)] = true_mu(d, [(t, l)], feed)[0]   # alone at the spot
    cap = {t: TR.at[t, "daily_capacity_orders"] for t in trucks}
    tick = {t: TR.at[t, "avg_ticket_usd"] for t in trucks}
    cui = {t: TR.at[t, "cuisine"] for t in trucks}

    def spot_value(l, members):
        v = 0.0
        for t in members:
            same = sum(cui[o] == cui[t] for o in members) - 1
            other = len(members) - 1 - same
            v += min(base[(t, l)] * 0.70 ** same * 0.92 ** other, cap[t]) * tick[t] - LO.at[l, "daily_permit_fee_usd"]
        return v

    at = {l: [] for l in LO.index}; val = {l: 0.0 for l in LO.index}; free = list(trucks)
    while free:
        best = None
        for t in free:
            for l in LO.index:
                g = spot_value(l, at[l] + [t]) - val[l]
                if best is None or g > best[0]:
                    best = (g, t, l)
        _, t, l = best
        at[l].append(t); val[l] = spot_value(l, at[l]); free.remove(t)
    return [(t, l) for l, m in at.items() for t in m]


rows, check = [], []
with psycopg.connect(database_url(PROJ / ".env")) as conn:
    d0 = date(2026, 1, 3)
    while d0 <= date(2026, 12, 26):
        d = pd.Timestamp(d0)
        feed, _ = P.read_feed(d0, PROJ / "raw", 42)
        w = feed["weather"]
        hol = feed["holidays"]
        closed = len(hol) and str(hol["fleet_closed"].iloc[0]).lower() == "true"
        tdf = pd.read_csv(AK / "daily" / f"date={d0}" / "true_demand.csv") if (AK / "daily" / f"date={d0}").exists() else None
        if closed or tdf is None or w[["high_temp_f", "precip_mm"]].isna().any(axis=1).iloc[0]:
            d0 += timedelta(days=STEP); continue
        tdf = tdf.drop_duplicates("sale_id")
        tdf["location_id"] = tdf.location_id.str.strip().str.upper()
        hist = list(zip(tdf.truck_id, tdf.location_id))
        hist_p, hist_mu = profit(d, hist, feed)
        gap = np.abs(hist_mu - tdf.expected_demand.to_numpy()).max()
        if gap > 0.05:
            sys.exit(f"{d0}: scoring formula is off from the answer key by {gap:.3f} orders; stopping.")
        check.append(gap)
        working = [t for t, _ in hist]
        data = P.read_inputs(conn, d0)
        gold, trucks, spots = data["gold"], data["trucks"], data["spots"]
        feats = P.Features(trucks, spots)
        model = P.train(gold, feats)
        th, ph = P.history_features(gold)
        day = P.day_features(d0, feed, data["weather"]); day.pop("fleet_closed")
        planner = P.Planner(model, feats, d0, day, trucks, P.spot_features(spots, feed), th, ph)
        plan, _ = planner.plan(working)
        mplan = list(zip(plan.truck_id, plan.location_id))
        model_p, _ = profit(d, mplan, feed)
        model_claim = float(plan["profit"].sum())
        orc_p, _ = profit(d, oracle(d, working, feed), feed)
        rows.append(dict(date=d0, trucks=len(working), hist=hist_p, model=model_p, oracle=orc_p, model_claim=model_claim))
        print(d0, len(working), round(hist_p), round(model_p), round(orc_p), round(model_claim), flush=True)
        d0 += timedelta(days=STEP)

r = pd.DataFrame(rows).round(2); args.out.parent.mkdir(parents=True, exist_ok=True); r.to_csv(args.out, index=False)
print("max |my mu - answer key expected_demand|:", max(check))
print("days:", len(r))
print("historical total:", round(r["hist"].sum()), "model plan total:", round(r["model"].sum()), "oracle:", round(r["oracle"].sum()))
print("model vs historical: %+.1f%%" % (100 * (r["model"].sum() / r["hist"].sum() - 1)))
print("oracle vs historical: %+.1f%%" % (100 * (r["oracle"].sum() / r["hist"].sum() - 1)))
print("share of possible gain captured: %.0f%%" % (100 * (r["model"].sum() - r["hist"].sum()) / (r["oracle"].sum() - r["hist"].sum())))
print("days model beat historical: %d of %d" % ((r["model"] > r["hist"]).sum(), len(r)))
print("model's own claim vs true value of its plan: %+.1f%%" % (100 * (r["model_claim"].sum() / r["model"].sum() - 1)))
