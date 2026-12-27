#!/usr/bin/env python3
"""Generate the synthetic LA food truck network dataset.

Usage:
    python generate_data.py              # writes ./data and ./answer_key
    python generate_data.py --seed 7     # a different but equally valid world

Everything is driven by one seeded numpy Generator, so the same seed
always produces byte-identical files.

The raw tables in data/ are what an analyst would receive from the business.
answer_key/ holds the noise-free expected demand for every truck-day, so a
model (or a routing policy) can be scored against the truth.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START, END = "2024-01-01", "2025-12-31"
BASE_DEMAND = 170  # orders per day for an average truck at an average spot

# --------------------------------------------------------------------------
# Trucks: id, name, cuisine, avg_ticket_usd, capacity (max orders/day),
#         launch_date, weekly day off (0=Mon .. 6=Sun)
# --------------------------------------------------------------------------
TRUCKS = [
    ("T01", "Taco Loco", "tacos", 14.0, 380, "2021-05-01", 0),
    ("T02", "El Gordo Tacos", "tacos", 13.0, 380, "2019-08-15", 1),
    ("T03", "La Reina Birria", "tacos", 15.5, 360, "2022-02-01", 0),
    ("T04", "Paleta Paradise", "ice_cream", 7.5, 460, "2020-04-01", 1),
    ("T05", "Scoops on Wheels", "ice_cream", 8.5, 400, "2021-06-01", 0),
    ("T06", "Shaved Ice Shack", "ice_cream", 7.0, 420, "2022-05-15", 2),
    ("T07", "Smoke Signal BBQ", "bbq", 19.0, 320, "2018-03-01", 0),
    ("T08", "Brisket Bros", "bbq", 20.5, 300, "2021-09-01", 1),
    ("T09", "Burger Barn", "burgers", 16.0, 360, "2020-01-15", 0),
    ("T10", "The Grilled Cheese Lab", "sandwiches", 12.5, 340, "2019-11-01", 1),
    ("T11", "Bean There Coffee", "coffee", 6.5, 520, "2020-09-01", 6),
    ("T12", "Daily Grind Cart", "coffee", 6.0, 520, "2022-03-01", 6),
    ("T13", "Seoul Street", "korean", 15.0, 360, "2019-06-01", 0),
    ("T14", "K-Town Bulgogi", "korean", 14.5, 360, "2021-01-10", 1),
    ("T15", "Green Machine", "vegan", 14.0, 380, "2022-07-01", 0),
    ("T16", "Ramen Roll", "ramen", 16.0, 360, "2021-10-01", 1),
    ("T17", "Lobster Dock", "seafood", 24.0, 260, "2020-06-01", 0),
    ("T18", "Pizza Pronto", "pizza", 13.0, 380, "2019-02-01", 1),
    ("T19", "Olive & Pita", "mediterranean", 14.0, 340, "2024-06-01", 0),
    ("T20", "Bombay Bites", "indian", 15.0, 340, "2025-03-01", 1),
]

# --------------------------------------------------------------------------
# Locations: id, name, neighborhood, zone, lat, lon, foot_traffic_index,
#            daily_permit_fee_usd
# --------------------------------------------------------------------------
LOCATIONS = [
    ("L01", "Bunker Hill Plaza", "Downtown", "office", 34.0522, -118.2500, 1.25, 85),
    ("L02", "Avenue of the Stars", "Century City", "office", 34.0577, -118.4170, 1.10, 90),
    ("L03", "Santa Monica Pier Lot", "Santa Monica", "beach", 34.0094, -118.4973, 1.30, 110),
    ("L04", "Venice Boardwalk", "Venice", "beach", 33.9850, -118.4695, 1.20, 95),
    ("L05", "Westwood Village", "Westwood (UCLA)", "university", 34.0631, -118.4468, 1.05, 70),
    ("L06", "Exposition Park", "University Park (USC)", "university", 34.0141, -118.2879, 1.00, 70),
    ("L07", "Hollywood & Highland", "Hollywood", "nightlife", 34.1016, -118.3387, 1.15, 100),
    ("L08", "Hollywood Bowl Lot", "Hollywood Hills", "venue", 34.1122, -118.3391, 0.55, 120),
    ("L09", "LA Live Plaza", "South Park", "venue", 34.0430, -118.2673, 0.90, 125),
    ("L10", "Sunset & Elysian Park", "Echo Park", "venue", 34.0739, -118.2400, 0.60, 115),
    ("L11", "Sunset Junction", "Silver Lake", "nightlife", 34.0910, -118.2790, 0.95, 75),
    ("L12", "Arts District Corner", "Arts District", "nightlife", 34.0400, -118.2330, 0.95, 80),
    ("L13", "Grand Park", "Civic Center", "park", 34.0560, -118.2460, 0.85, 60),
    ("L14", "Larchmont Blvd", "Larchmont Village", "neighborhood", 34.0770, -118.3230, 0.75, 55),
    ("L15", "Media District", "Burbank", "office", 34.1560, -118.3290, 0.95, 65),
    ("L16", "Griffith Observatory Rd", "Los Feliz", "park", 34.1184, -118.3004, 0.80, 60),
    ("L17", "Wilshire & Western", "Koreatown", "nightlife", 34.0618, -118.3089, 1.05, 80),
    ("L18", "Culver Steps", "Culver City", "office", 34.0230, -118.3960, 0.95, 70),
]

# Day-of-week demand factor by zone (Mon..Sun)  [hidden pattern P4]
ZONE_DOW = {
    "office":       [1.00, 1.00, 1.00, 1.00, 1.00, 0.35, 0.30],
    "beach":        [0.85, 0.85, 0.85, 0.85, 1.00, 1.60, 1.60],
    "university":   [1.00, 1.00, 1.00, 1.00, 0.85, 0.50, 0.50],
    "nightlife":    [0.80, 0.80, 0.80, 1.00, 1.30, 1.40, 1.00],
    "venue":        [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    "park":         [0.80, 0.80, 0.80, 0.80, 0.90, 1.40, 1.40],
    "neighborhood": [0.90, 0.90, 0.90, 0.90, 1.00, 1.20, 1.20],
}

# Cuisine fit by zone (missing = 1.0)  [hidden pattern P12]
FIT = {
    "coffee":    {"office": 1.40, "university": 1.25, "nightlife": 0.55, "venue": 0.60, "beach": 0.80},
    "ice_cream": {"beach": 1.50, "park": 1.30, "office": 0.70, "neighborhood": 1.15},
    "bbq":       {"venue": 1.20, "office": 0.85},
    "ramen":     {"nightlife": 1.25, "beach": 0.75},
    "vegan":     {"university": 1.20, "beach": 1.20, "venue": 0.75},
    "seafood":   {"beach": 1.35, "university": 0.70},
    "korean":    {"nightlife": 1.20},
    "tacos":     {"nightlife": 1.15},
    "pizza":     {"university": 1.25},
}
CUISINE_SCALE = {"coffee": 1.70}  # cheap tickets, many more orders

# Event boost by event type and cuisine  [hidden pattern P3]
EVENT_BOOST = {
    "concert":        ({"tacos": 2.00}, 1.30),
    "sports_game":    ({"bbq": 1.80, "burgers": 1.80}, 1.35),
    "farmers_market": ({"coffee": 1.60, "vegan": 1.60}, 1.10),
    "festival":       ({}, 1.50),
}
# Which cuisines operators believe do well at each event type (they chase a bit more)
EVENT_FAVORED = {"concert": {"tacos"}, "sports_game": {"bbq", "burgers"},
                 "farmers_market": {"coffee", "vegan"}, "festival": set()}

HOLIDAYS = {
    # date: (name, closed?)
    "2024-01-01": ("New Year's Day", False), "2024-01-15": ("MLK Day", False),
    "2024-02-19": ("Presidents Day", False), "2024-05-27": ("Memorial Day", False),
    "2024-07-04": ("Independence Day", False), "2024-09-02": ("Labor Day", False),
    "2024-11-28": ("Thanksgiving", True), "2024-12-25": ("Christmas", True),
    "2025-01-01": ("New Year's Day", False), "2025-01-20": ("MLK Day", False),
    "2025-02-17": ("Presidents Day", False), "2025-05-26": ("Memorial Day", False),
    "2025-07-04": ("Independence Day", False), "2025-09-01": ("Labor Day", False),
    "2025-11-27": ("Thanksgiving", True), "2025-12-25": ("Christmas", True),
}

# LA climate normals by month: mean daily high (F), chance a day starts a rain spell
MONTH_HIGH = [68, 68, 70, 72, 74, 78, 83, 84, 83, 79, 73, 68]
MONTH_RAIN = [0.15, 0.16, 0.11, 0.05, 0.015, 0.006, 0.003, 0.003, 0.010, 0.035, 0.07, 0.12]

ANOMALY_TRUCK = "T07"                      # [hidden pattern P8]
ANOMALY_WINDOW = ("2025-08-04", "2025-09-14")
CENTS_TRUCK, CENTS_MONTH = "T12", "2025-03"  # [data quality issue D4]


def make_weather(dates: pd.DatetimeIndex, rng: np.random.Generator,
                 start_state: tuple[float, bool] = (0.0, False)) -> pd.DataFrame:
    """Daily LA weather. start_state = (temperature anomaly, raining) of the day
    before dates[0]; the state after the last day is kept in df.attrs["end_state"]
    so pipeline/daily_generate.py can continue the same weather one day at a time."""
    n = len(dates)
    anom = np.zeros(n)
    rain = np.zeros(n)
    raining = bool(start_state[1])
    for i, d in enumerate(dates):
        m = d.month - 1
        prev = anom[i - 1] if i else float(start_state[0])
        anom[i] = 0.7 * prev + rng.normal(0, 3.2)
        # occasional Santa Ana heat event
        if rng.random() < 0.012 and m in (8, 9, 10):
            anom[i] += rng.uniform(10, 16)
        raining = (rng.random() < 0.45) if raining else (rng.random() < MONTH_RAIN[m])
        if raining:
            rain[i] = round(float(rng.gamma(1.3, 7.0)), 1)
    high = np.array([MONTH_HIGH[d.month - 1] for d in dates]) + anom
    high = high - np.where(rain > 0, rng.uniform(4, 9, n), 0)
    low = high - rng.uniform(13, 20, n)
    df = pd.DataFrame({"date": dates, "high_temp_f": high.round(1),
                       "low_temp_f": low.round(1), "precip_mm": rain})
    df.attrs["end_state"] = (float(anom[-1]), bool(raining))
    return df


def make_events(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for d in dates:
        m, dow = d.month, d.dayofweek
        day = []
        # Dodger home games
        if 4 <= m <= 9 and rng.random() < 0.45:
            day.append(("L10", "sports_game", "Baseball home game", rng.normal(42000, 5000)))
        # LA Live: basketball / hockey season, else concerts
        if (m >= 10 or m <= 4) and rng.random() < 0.40:
            day.append(("L09", "sports_game", "Arena basketball/hockey game", rng.normal(18000, 1200)))
        elif rng.random() < 0.06:
            day.append(("L09", "concert", "Arena concert", rng.normal(15000, 2000)))
        # Hollywood Bowl summer concerts
        p_bowl = 0.60 if 6 <= m <= 9 else (0.15 if m in (5, 10) else 0.0)
        if rng.random() < p_bowl:
            day.append(("L08", "concert", "Amphitheater concert", rng.normal(15000, 1800)))
        # Coliseum: college football Saturdays in fall, rare summer stadium concerts
        if 9 <= m <= 11 and dow == 5 and rng.random() < 0.55:
            day.append(("L06", "sports_game", "College football game", rng.normal(62000, 6000)))
        elif 6 <= m <= 8 and rng.random() < 0.03:
            day.append(("L06", "concert", "Stadium concert", rng.normal(50000, 5000)))
        # Weekly farmers markets
        if dow == 6:
            day.append(("L14", "farmers_market", "Sunday farmers market", rng.normal(4000, 500)))
            day.append(("L07", "farmers_market", "Sunday farmers market", rng.normal(6000, 700)))
        if dow == 2:
            day.append(("L03", "farmers_market", "Wednesday farmers market", rng.normal(5000, 600)))
        # Festivals
        if (m, d.day) in ((7, 4), (12, 31)):
            day.append(("L13", "festival", "City celebration", rng.normal(30000, 3000)))
        elif rng.random() < 0.03:
            day.append(("L13", "festival", "Park festival", rng.normal(15000, 3000)))
        if dow == 3 and 8 <= d.day <= 14:
            day.append(("L12", "festival", "Monthly art walk", rng.normal(8000, 1000)))
        for loc, etype, ename, att in day:
            rows.append((d, loc, etype, ename, int(max(1500, att))))
    ev = pd.DataFrame(rows, columns=["date", "location_id", "event_type", "event_name", "expected_attendance"])
    ev.insert(0, "event_id", [f"E{i:04d}" for i in range(1, len(ev) + 1)])
    return ev


def make_traffic(dates, locs, weather, events, rng) -> pd.DataFrame:
    big = set(zip(events.loc[events.expected_attendance >= 10000, "date"],
                  events.loc[events.expected_attendance >= 10000, "location_id"]))
    any_ev = set(zip(events.date, events.location_id))
    rain_by_date = dict(zip(weather.date, weather.precip_mm))
    rows = []
    for d in dates:
        weekend = d.dayofweek >= 5
        for loc in locs.itertuples():
            base = {"office": 0.62 if not weekend else 0.30,
                    "nightlife": 0.55 if weekend or d.dayofweek == 4 else 0.42,
                    "beach": 0.55 if weekend else 0.38}.get(loc.zone, 0.40)
            c = base + rng.normal(0, 0.08)
            if (d, loc.location_id) in big:
                c += 0.25
            elif (d, loc.location_id) in any_ev:
                c += 0.05
            if rain_by_date[d] >= 2:
                c += 0.12
            rows.append((d, loc.location_id, round(float(np.clip(c, 0, 1)), 3)))
    return pd.DataFrame(rows, columns=["date", "location_id", "congestion_index"])


def weather_mult(cuisine: str, temp: float, rainy: bool) -> float:
    m = 1.0
    if cuisine == "ice_cream":
        m *= 0.40 if rainy else 1.0                         # P1
        m *= 1 + 0.03 * np.clip(temp - 75, 0, 20)          # P2
        m *= 0.85 if temp < 65 else 1.0
    elif cuisine == "coffee":
        m *= 1.15 if rainy else 1.0
        m *= 1 - 0.015 * np.clip(temp - 80, 0, 20)
    elif cuisine == "ramen":
        m *= 1.20 if rainy else 1.0
        m *= 0.85 if temp > 85 else 1.0
    else:
        m *= 0.85 if rainy else 1.0
    return m


def season_mult(zone: str, d: pd.Timestamp) -> float:
    md = (d.month, d.day)
    if zone == "beach":
        return 1.40 if d.month in (6, 7, 8) else (0.75 if d.month in (12, 1, 2) else 1.0)
    if zone == "park":
        return 1.15 if d.month in (6, 7, 8) else 1.0
    if zone == "university":
        on_break = ((6, 15) <= md <= (9, 20)) or md >= (12, 15) or md <= (1, 5)
        return 0.45 if on_break else 1.0
    return 1.0


def base_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fixed truck and location tables (launch_date parsed as a Timestamp)."""
    trucks = pd.DataFrame(TRUCKS, columns=["truck_id", "truck_name", "cuisine", "avg_ticket_usd",
                                           "daily_capacity_orders", "launch_date", "weekly_day_off"])
    trucks["launch_date"] = pd.to_datetime(trucks.launch_date)
    locs = pd.DataFrame(LOCATIONS, columns=["location_id", "location_name", "neighborhood", "zone",
                                            "latitude", "longitude", "foot_traffic_index", "daily_permit_fee_usd"])
    return trucks, locs


def make_traits(trucks: pd.DataFrame, locs: pd.DataFrame, rng: np.random.Generator):
    """Hidden truck traits: quality multiplier, event-chasing probability and
    the usual weekday / weekend spots each operator prefers."""
    quality = dict(zip(trucks.truck_id, np.exp(rng.normal(0, 0.12, len(trucks))).round(3)))
    chase = dict(zip(trucks.truck_id, rng.uniform(0.15, 0.40, len(trucks)).round(3)))
    nonvenue = locs[locs.zone != "venue"].reset_index(drop=True)
    habits = {}
    for t in trucks.itertuples():
        habits[t.truck_id] = {}
        for kind, dow in (("weekday", 1), ("weekend", 5)):
            w = np.array([l.foot_traffic_index * FIT.get(t.cuisine, {}).get(l.zone, 1.0) * ZONE_DOW[l.zone][dow]
                          for l in nonvenue.itertuples()]) ** 2
            picks = rng.choice(len(nonvenue), size=3, replace=False, p=w / w.sum())
            habits[t.truck_id][kind] = (nonvenue.location_id[picks].tolist(), rng.dirichlet([3, 2, 1]))
    return quality, chase, habits


def simulate_day(d, trucks, loc_by_id, all_locs, traits, temp, precip, evs, cong, hol, rng) -> list:
    """Where every truck parks on day d and what it sells. evs = that day's events
    (DataFrame or None), cong = congestion Series indexed by (date, location_id),
    hol = (holiday_name, fleet_closed) or None. Returns one tuple per truck-day."""
    quality, chase, habits = traits
    rows = []
    ds = d.strftime("%Y-%m-%d")
    if hol and hol[1]:
        return []  # everyone closed
    rainy = precip >= 2
    dow = 5 if hol else d.dayofweek  # public holidays behave like Saturdays
    weekend = dow >= 5
    # 1) Who opens and where do they park (the historical, human policy)
    plan = []
    for t in trucks.itertuples():
        if d < t.launch_date or d.dayofweek == t.weekly_day_off or rng.random() < 0.03:
            continue
        if precip >= 5 and rng.random() < (0.50 if t.cuisine == "ice_cream" else 0.15):
            continue
        loc = None
        if evs is not None:
            p = chase[t.truck_id] + (0.20 if any(t.cuisine in EVENT_FAVORED[e] for e in evs.event_type) else 0)
            if rng.random() < p:
                w = np.sqrt(evs.expected_attendance.to_numpy(float))
                loc = evs.location_id.iloc[rng.choice(len(evs), p=w / w.sum())]
        if loc is None and rng.random() < 0.08:
            loc = all_locs[rng.integers(len(all_locs))]
        if loc is None:
            spots, w = habits[t.truck_id]["weekend" if weekend else "weekday"]
            loc = spots[rng.choice(3, p=w)]
        plan.append((t, loc))
    # 2) Demand given where everyone parked
    for t, loc in plan:
        L = loc_by_id.loc[loc]
        same = sum(1 for o, l in plan if l == loc and o.cuisine == t.cuisine) - 1
        other = sum(1 for o, l in plan if l == loc) - 1 - same
        ev_mult, ev_type = 1.0, None
        if evs is not None and (evs.location_id == loc).any():
            ev_type = evs.loc[evs.location_id == loc, "event_type"].iloc[0]
            special, default = EVENT_BOOST[ev_type]
            ev_mult = special.get(t.cuisine, default)
        c = cong.at[(d, loc)]
        years = (d - pd.Timestamp(START)).days / 365.25
        ramp = min(1.0, 0.55 + 0.45 * (d - t.launch_date).days / 60)
        mu = (BASE_DEMAND * L.foot_traffic_index
              * ZONE_DOW[L.zone][dow] * season_mult(L.zone, d)
              * FIT.get(t.cuisine, {}).get(L.zone, 1.0) * CUISINE_SCALE.get(t.cuisine, 1.0)
              * quality[t.truck_id]
              * weather_mult(t.cuisine, temp, rainy)
              * ev_mult
              * (0.80 if c > 0.75 else 1.0)                                   # P6
              * 0.70 ** same * 0.92 ** other                                  # P5
              * (1.10 if L.zone == "office" and d.day in (1, 15) else 1.0)   # P7
              * (1.30 if ds.endswith("07-04") and L.zone in ("beach", "park") else 1.0)
              * (1 + 0.10 * years)                                            # P10
              * ramp
              * (0.70 if t.truck_id == ANOMALY_TRUCK and ANOMALY_WINDOW[0] <= ds <= ANOMALY_WINDOW[1] else 1.0))
        demand = rng.poisson(mu * np.exp(rng.normal(0, 0.15)))
        orders = min(demand, t.daily_capacity_orders)                         # P9
        revenue = orders * t.avg_ticket_usd * rng.normal(1, 0.04)
        rows.append((d, t.truck_id, loc, orders, round(revenue, 2), demand >= t.daily_capacity_orders,
                     round(mu, 2), demand, ev_type, same, other))
    return rows


def generate(seed: int, out: Path) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    trucks, locs = base_tables()
    loc_by_id = locs.set_index("location_id")
    weather = make_weather(dates, rng)
    events = make_events(dates, rng)
    traffic = make_traffic(dates, locs, weather, events, rng)

    quality, chase, habits = make_traits(trucks, locs, rng)
    w_by_date = weather.set_index("date")
    cong = traffic.set_index(["date", "location_id"]).congestion_index
    ev_by_date = {d: g for d, g in events.groupby("date")}
    all_locs = locs.location_id.tolist()
    traits = (quality, chase, habits)
    rows = []
    for d in dates:
        rows += simulate_day(d, trucks, loc_by_id, all_locs, traits, w_by_date.at[d, "high_temp_f"],
                             w_by_date.at[d, "precip_mm"], ev_by_date.get(d), cong,
                             HOLIDAYS.get(d.strftime("%Y-%m-%d")), rng)

    cols = ["date", "truck_id", "location_id", "orders", "revenue_usd", "sold_out",
            "expected_demand", "true_demand", "event_type", "same_cuisine_neighbors", "other_neighbors"]
    full = pd.DataFrame(rows, columns=cols)
    full.insert(0, "sale_id", [f"S{i:06d}" for i in range(1, len(full) + 1)])

    # ---------------- answer key (clean, before data-quality damage) -------
    ak = out / "answer_key"
    ak.mkdir(parents=True, exist_ok=True)
    full[["sale_id", "date", "truck_id", "location_id", "expected_demand", "true_demand",
          "orders", "sold_out"]].to_csv(ak / "true_demand.csv", index=False, date_format="%Y-%m-%d")
    pd.DataFrame({"truck_id": list(quality), "hidden_quality_multiplier": list(quality.values()),
                  "event_chasing_probability": [chase[k] for k in quality]}).to_csv(
        ak / "truck_hidden_traits.csv", index=False)

    # ---------------- raw data with realistic data-quality issues ----------
    sales = full[["sale_id", "date", "truck_id", "location_id", "orders", "revenue_usd", "sold_out"]].copy()
    sales["date"] = sales.date.dt.strftime("%Y-%m-%d")
    n = len(sales)
    # D1: POS outages -> orders and revenue missing
    idx = rng.choice(n, size=int(0.015 * n), replace=False)
    sales.loc[idx, ["orders", "revenue_usd"]] = np.nan
    sales["orders"] = sales.orders.astype("Int64")
    # D4: one truck's POS logged cents instead of dollars for a month
    m = (sales.truck_id == CENTS_TRUCK) & sales.date.str.startswith(CENTS_MONTH)
    sales.loc[m, "revenue_usd"] = (sales.loc[m, "revenue_usd"] * 100).round(0)
    # D5: inconsistent location codes typed by hand
    idx = rng.choice(n, size=int(0.004 * n), replace=False)
    sales["location_id"] = sales.location_id.astype(object)
    for i in idx:
        sales.at[i, "location_id"] = rng.choice([sales.at[i, "location_id"].lower(),
                                                 sales.at[i, "location_id"] + " "])
    # D2: duplicated rows from a POS re-sync
    dup = sales.iloc[rng.choice(n, size=int(0.006 * n), replace=False)]
    sales = pd.concat([sales, dup]).sort_values(["date", "truck_id"], kind="stable").reset_index(drop=True)

    # D3: weather station gaps
    weather_raw = weather.copy()
    weather_raw["date"] = weather_raw.date.dt.strftime("%Y-%m-%d")
    gap = rng.choice(len(weather_raw), size=int(0.02 * len(weather_raw)), replace=False)
    weather_raw.loc[gap, ["high_temp_f", "low_temp_f"]] = np.nan
    gap = rng.choice(len(weather_raw), size=int(0.01 * len(weather_raw)), replace=False)
    weather_raw.loc[gap, "precip_mm"] = np.nan

    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    trucks_out = trucks.copy()
    trucks_out["launch_date"] = trucks_out.launch_date.dt.strftime("%Y-%m-%d")
    trucks_out["weekly_day_off"] = trucks_out.weekly_day_off.map(
        dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    trucks_out.to_csv(data / "trucks.csv", index=False)
    locs.to_csv(data / "locations.csv", index=False)
    weather_raw.to_csv(data / "weather.csv", index=False)
    ev = events.copy()
    ev["date"] = ev.date.dt.strftime("%Y-%m-%d")
    ev.to_csv(data / "events.csv", index=False)
    traffic.assign(date=traffic.date.dt.strftime("%Y-%m-%d")).to_csv(data / "traffic.csv", index=False)
    pd.DataFrame([(k, v[0], v[1]) for k, v in HOLIDAYS.items()],
                 columns=["date", "holiday_name", "fleet_closed"]).to_csv(data / "holidays.csv", index=False)
    sales.to_csv(data / "daily_sales.csv", index=False)

    print(f"daily_sales: {len(sales):,} rows ({len(full):,} real truck-days)")
    print(f"events: {len(events):,}  traffic: {len(traffic):,}  weather: {len(weather):,} days")
    print(f"sold-out rate: {full.sold_out.mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    generate(args.seed, args.out)
