"""TruckCast dashboard: tomorrow's parking plan, how past plans did, model health
and sales history, read straight from the Supabase gold/silver tables.

Run locally from the project folder:
    streamlit run dashboard/app.py

The database connection string is read from, in order:
    1. Streamlit secrets   (.streamlit/secrets.toml locally, or the Secrets box on
                            Streamlit Community Cloud)  ->  DATABASE_URL = "..."
    2. an environment variable DATABASE_URL
    3. the project's git-ignored .env file (DATABASE_URL=...)

The app only runs SELECT queries. It never writes to the database.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import psycopg
import pydeck as pdk
import streamlit as st
from psycopg.types.numeric import FloatLoader

PROJECT = Path(__file__).resolve().parents[1]
CACHE_TTL = 600  # seconds; the data changes once a day, so 10 minutes is plenty

st.set_page_config(page_title="TruckCast", page_icon=":material/local_shipping:", layout="wide")


# --------------------------------------------------------------------------- #
# Database access
# --------------------------------------------------------------------------- #
def database_url() -> str | None:
    """Find DATABASE_URL without ever printing it."""
    try:
        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"])
    except Exception:  # no secrets.toml at all
        pass
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env_file = PROJECT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run one read-only query and return a DataFrame (numerics as floats)."""
    with psycopg.connect(database_url(), connect_timeout=15) as conn:
        conn.read_only = True
        conn.adapters.register_loader("numeric", FloatLoader)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [c.name for c in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)


def money(x: float) -> str:
    return f"${x:,.0f}"


# --------------------------------------------------------------------------- #
# Shared lookups
# --------------------------------------------------------------------------- #
def trucks() -> pd.DataFrame:
    return query("select truck_id, truck_name, cuisine, avg_ticket_usd, daily_capacity_orders from silver.trucks")


def locations() -> pd.DataFrame:
    return query(
        "select location_id, location_name, neighborhood, zone, latitude, longitude, "
        "daily_permit_fee_usd from silver.locations"
    )


def latest_runs() -> pd.DataFrame:
    """The latest predict.py run for each plan date (matches what's in gold.recommendations)."""
    return query(
        """
        select distinct on (plan_date) *
        from gold.predict_runs
        order by plan_date, run_id desc
        """
    )


def last_actual_date():
    df = query("select max(date) as d from gold.truck_day")
    return df["d"].iloc[0]


# --------------------------------------------------------------------------- #
# Page 1: the plan
# --------------------------------------------------------------------------- #
def page_plan() -> None:
    st.title("Parking plan")
    st.caption("Where each truck should park, from the LightGBM forecast and the greedy spot planner.")

    runs = latest_runs()
    if runs.empty:
        st.info("No plan saved yet. Run `python pipeline/predict.py` to make one.")
        return

    dates = sorted(runs["plan_date"], reverse=True)
    plan_date = st.selectbox("Plan date", dates, format_func=lambda d: d.strftime("%a %b %d, %Y"))
    run = runs.loc[runs["plan_date"] == plan_date].iloc[0]

    if run["fleet_closed"]:
        st.info("The fleet is closed this day (holiday), so no truck goes out.")
        return

    plan = query(
        """
        select r.*, t.truck_name, t.daily_capacity_orders,
               l.location_name, l.neighborhood, l.latitude, l.longitude
        from gold.recommendations r
        join silver.trucks t using (truck_id)
        join silver.locations l using (location_id)
        where r.plan_date = %s
        order by r.pick_order
        """,
        (plan_date,),
    )

    c = st.columns(4)
    c[0].metric("Trucks out", f"{len(plan)} of {len(trucks())}")
    c[1].metric("Predicted orders", f"{plan['capped_orders'].sum():,.0f}")
    c[2].metric("Predicted revenue", money(plan["predicted_revenue_usd"].sum()))
    c[3].metric("Predicted profit", money(plan["predicted_profit_usd"].sum()), help="Revenue minus permit fees")

    st.caption(
        f"Model {run['model_version']}, trained through {run['trained_through']:%b %d, %Y} "
        f"on {run['train_rows']:,} truck-days. Recent error: {run['mae_model']:.1f} orders "
        f"(7-day-average baseline: {run['mae_baseline']:.1f}). "
        f"Weather, events and traffic from: {run['feed_source']}."
    )

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Map")
        spots = (
            plan.groupby(["location_id", "location_name", "neighborhood", "latitude", "longitude"])
            .agg(
                trucks=("truck_id", "count"),
                names=("truck_name", lambda s: ", ".join(s)),
                profit=("predicted_profit_usd", "sum"),
            )
            .reset_index()
        )
        spots["radius"] = 350 + 250 * spots["trucks"]
        spots["profit_txt"] = spots["profit"].map(money)
        all_spots = locations()
        empty = all_spots[~all_spots["location_id"].isin(spots["location_id"])].copy()
        empty["names"] = "no truck planned"
        empty["profit_txt"] = "$0"
        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                data=empty,
                get_position="[longitude, latitude]",
                get_radius=300,
                get_fill_color=[150, 150, 150, 110],
                pickable=True,
            ),
            pdk.Layer(
                "ScatterplotLayer",
                data=spots,
                get_position="[longitude, latitude]",
                get_radius="radius",
                get_fill_color=[230, 100, 40, 190],
                pickable=True,
            ),
        ]
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=pdk.ViewState(latitude=34.04, longitude=-118.35, zoom=9.3),
                tooltip={"text": "{location_name}\n{names}\nPredicted profit: {profit_txt}"},
            ),
            height=430,
        )
        st.caption("Orange = planned spot (bigger = more trucks). Grey = spot left empty.")

    with right:
        st.subheader("Profit by truck")
        chart = (
            alt.Chart(plan)
            .mark_bar()
            .encode(
                x=alt.X("predicted_profit_usd:Q", title="Predicted profit ($)"),
                y=alt.Y("truck_name:N", sort="-x", title=None),
                color=alt.Color("zone:N", title="Zone"),
                tooltip=["truck_name", "location_name", "zone",
                         alt.Tooltip("predicted_profit_usd:Q", format="$,.0f")],
            )
            .properties(height=430)
        )
        st.altair_chart(chart, width="stretch")

    st.subheader("The plan, truck by truck")
    table = plan.assign(
        capacity_limited=plan["predicted_orders"] > plan["capped_orders"],
    )[[
        "pick_order", "truck_name", "cuisine", "location_name", "zone",
        "predicted_orders", "daily_capacity_orders", "capacity_limited",
        "same_cuisine_neighbors", "other_neighbors",
        "predicted_revenue_usd", "permit_fee_usd", "predicted_profit_usd",
    ]]
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "pick_order": st.column_config.NumberColumn("Pick", help="1 = placed first by the planner"),
            "truck_name": "Truck",
            "cuisine": "Cuisine",
            "location_name": "Spot",
            "zone": "Zone",
            "predicted_orders": st.column_config.NumberColumn("Forecast orders", format="%.0f"),
            "daily_capacity_orders": st.column_config.NumberColumn("Capacity"),
            "capacity_limited": st.column_config.CheckboxColumn(
                "Sells out?", help="Forecast demand is above what the truck can serve"
            ),
            "same_cuisine_neighbors": st.column_config.NumberColumn("Same-cuisine trucks", help="Other planned trucks at the spot with the same cuisine"),
            "other_neighbors": st.column_config.NumberColumn("Other trucks"),
            "predicted_revenue_usd": st.column_config.NumberColumn("Revenue", format="$%.0f"),
            "permit_fee_usd": st.column_config.NumberColumn("Permit", format="$%.0f"),
            "predicted_profit_usd": st.column_config.NumberColumn("Profit", format="$%.0f"),
        },
    )


# --------------------------------------------------------------------------- #
# Page 2: past plans vs what happened
# --------------------------------------------------------------------------- #
def page_scorecard() -> None:
    st.title("Plans vs what happened")
    st.caption("Every saved plan for a day that now has real sales, checked against those sales.")

    rows = query(
        """
        select r.plan_date, r.truck_id, t.truck_name,
               r.location_id  as planned_spot,
               lp.location_name as planned_spot_name,
               r.capped_orders, r.predicted_profit_usd,
               a.location_id  as actual_spot,
               la.location_name as actual_spot_name,
               a.orders       as actual_orders,
               a.revenue_usd  as actual_revenue_usd,
               a.daily_permit_fee_usd as actual_permit_fee_usd,
               a.sold_out, a.is_pos_outage
        from gold.recommendations r
        join silver.trucks t using (truck_id)
        join silver.locations lp on lp.location_id = r.location_id
        left join gold.truck_day a on a.date = r.plan_date and a.truck_id = r.truck_id
        left join silver.locations la on la.location_id = a.location_id
        where r.plan_date <= (select max(date) from gold.truck_day)
        order by r.plan_date, r.pick_order
        """
    )
    if rows.empty:
        st.info("No saved plan has real sales to compare with yet. Check back after the next daily load.")
        return

    rows["went_out"] = rows["actual_spot"].notna()
    rows["followed"] = rows["went_out"] & (rows["actual_spot"] == rows["planned_spot"])
    rows["actual_profit_usd"] = rows["actual_revenue_usd"] - rows["actual_permit_fee_usd"]
    # The forecast can only be checked where the truck parked at the planned spot
    # and the point-of-sale system recorded the day.
    rows["checkable"] = rows["followed"] & ~rows["is_pos_outage"].fillna(True)
    rows["abs_error"] = (rows["capped_orders"] - rows["actual_orders"]).abs().where(rows["checkable"])

    by_day = (
        rows.groupby("plan_date")
        .agg(
            planned=("truck_id", "count"),
            went_out=("went_out", "sum"),
            followed=("followed", "sum"),
            checked=("checkable", "sum"),
            mae=("abs_error", "mean"),
            plan_profit=("predicted_profit_usd", "sum"),
            actual_profit=("actual_profit_usd", "sum"),
        )
        .reset_index()
    )
    by_day["follow_rate"] = by_day["followed"] / by_day["went_out"].where(by_day["went_out"] > 0)

    checked = rows[rows["checkable"]]
    c = st.columns(4)
    c[0].metric("Plans scored", len(by_day))
    c[1].metric("Trucks at the planned spot", f"{rows['followed'].sum() / max(rows['went_out'].sum(), 1):.0%}",
                help="Of trucks that went out on a planned day, the share that parked where the plan said")
    c[2].metric("Forecast error where checkable",
                f"{checked['abs_error'].mean():.1f} orders" if len(checked) else "n/a",
                help="Mean absolute error, capped forecast vs real orders, only for trucks that parked at the planned spot")
    c[3].metric("Plan's predicted profit vs actual",
                f"{money(by_day['plan_profit'].sum())} vs {money(by_day['actual_profit'].sum())}")

    with st.expander("How to read this page"):
        st.markdown(
            """
- **Trucks at the planned spot.** In this synthetic world the trucks don't see the plan, so most
  park at their usual spots. In a real business this number is the first thing to watch:
  a plan nobody follows can't pay off.
- **Forecast error.** A forecast for one spot can only be checked if the truck actually parked
  there, so it uses only those truck-days (point-of-sale outages left out).
- **Predicted vs actual profit.** The plan's profit is the model's own estimate for spots
  the trucks mostly didn't go to, and actual profit is what they earned where they really parked.
  The gap is a hint of the plan's value, not proof. Proving it needs trucks to follow the plan
  (an A/B test), or a known true demand to score against.
            """
        )

    long = by_day.melt(
        id_vars="plan_date", value_vars=["plan_profit", "actual_profit"], var_name="kind", value_name="profit"
    )
    long["kind"] = long["kind"].map({"plan_profit": "Plan (predicted)", "actual_profit": "Actual"})
    long["plan_date"] = pd.to_datetime(long["plan_date"])
    st.subheader("Profit by day")
    st.altair_chart(
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("yearmonthdate(plan_date):O", title=None),
            xOffset="kind:N",
            y=alt.Y("profit:Q", title="Profit ($)"),
            color=alt.Color("kind:N", title=None),
            tooltip=[alt.Tooltip("plan_date:T"), "kind", alt.Tooltip("profit:Q", format="$,.0f")],
        )
        .properties(height=300),
        width="stretch",
    )

    st.subheader("Each plan")
    st.dataframe(
        by_day.sort_values("plan_date", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "plan_date": st.column_config.DateColumn("Plan date"),
            "planned": "Trucks planned",
            "went_out": "Went out",
            "followed": "At planned spot",
            "follow_rate": st.column_config.ProgressColumn("Share at planned spot", format="percent", min_value=0, max_value=1),
            "checked": "Forecasts checked",
            "mae": st.column_config.NumberColumn("Forecast error (orders)", format="%.1f"),
            "plan_profit": st.column_config.NumberColumn("Plan profit", format="$%.0f"),
            "actual_profit": st.column_config.NumberColumn("Actual profit", format="$%.0f"),
        },
    )

    st.subheader("One day, truck by truck")
    day = st.selectbox("Plan date", sorted(by_day["plan_date"], reverse=True),
                       format_func=lambda d: d.strftime("%a %b %d, %Y"))
    detail = rows[rows["plan_date"] == day].copy()
    detail["status"] = detail.apply(
        lambda r: "did not go out" if not r["went_out"]
        else ("at planned spot" if r["followed"] else "parked elsewhere"),
        axis=1,
    )
    st.dataframe(
        detail[[
            "truck_name", "status", "planned_spot_name", "actual_spot_name",
            "capped_orders", "actual_orders", "sold_out", "predicted_profit_usd", "actual_profit_usd",
        ]],
        hide_index=True,
        width="stretch",
        column_config={
            "truck_name": "Truck",
            "status": "Status",
            "planned_spot_name": "Planned spot",
            "actual_spot_name": "Actual spot",
            "capped_orders": st.column_config.NumberColumn("Forecast orders", format="%.0f"),
            "actual_orders": st.column_config.NumberColumn("Actual orders", format="%.0f"),
            "sold_out": "Sold out",
            "predicted_profit_usd": st.column_config.NumberColumn("Plan profit", format="$%.0f"),
            "actual_profit_usd": st.column_config.NumberColumn("Actual profit", format="$%.0f"),
        },
    )


# --------------------------------------------------------------------------- #
# Page 3: model health
# --------------------------------------------------------------------------- #
def page_model() -> None:
    st.title("Model health")
    st.caption(
        "Each run of predict.py scores the model on the 28 days before its plan date, "
        "against a simple baseline (each truck's 7-day average orders)."
    )
    runs = latest_runs()
    if runs.empty:
        st.info("No runs logged yet.")
        return

    last = runs.iloc[-1]
    gain = 1 - last["mae_model"] / last["mae_baseline"]
    c = st.columns(4)
    c[0].metric("Latest model error", f"{last['mae_model']:.1f} orders",
                delta=(f"{last['mae_model'] - runs.iloc[-2]['mae_model']:+.1f} vs previous run" if len(runs) > 1 else None),
                delta_color="inverse")
    c[1].metric("Baseline error", f"{last['mae_baseline']:.1f} orders")
    c[2].metric("Error cut vs baseline", f"{gain:.0%}")
    c[3].metric("Training rows", f"{last['train_rows']:,}")

    long = runs.melt(id_vars="plan_date", value_vars=["mae_model", "mae_baseline"], var_name="model", value_name="mae")
    long["model"] = long["model"].map({"mae_model": "LightGBM", "mae_baseline": "7-day average"})
    long["plan_date"] = pd.to_datetime(long["plan_date"])
    st.subheader("Error over time (lower is better)")
    st.altair_chart(
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("plan_date:T", title="Plan date"),
            y=alt.Y("mae:Q", title="Mean absolute error (orders)", scale=alt.Scale(zero=True)),
            color=alt.Color("model:N", title=None),
            tooltip=[alt.Tooltip("plan_date:T"), "model", alt.Tooltip("mae:Q", format=".1f")],
        )
        .properties(height=320),
        width="stretch",
    )

    st.subheader("Run log")
    all_runs = query("select * from gold.predict_runs order by run_id desc")
    all_runs["seconds"] = (all_runs["finished_at"] - all_runs["started_at"]).dt.total_seconds().round(1)
    st.dataframe(
        all_runs[[
            "run_id", "plan_date", "model_version", "trained_through", "train_rows",
            "holdout_from", "holdout_to", "mae_model", "mae_baseline",
            "trucks_available", "predicted_orders", "predicted_profit_usd", "feed_source", "seconds",
        ]],
        hide_index=True,
        width="stretch",
        column_config={
            "predicted_profit_usd": st.column_config.NumberColumn("predicted_profit_usd", format="$%.0f"),
        },
    )


# --------------------------------------------------------------------------- #
# Page 4: sales history and data quality
# --------------------------------------------------------------------------- #
def page_history() -> None:
    st.title("Sales history")
    st.caption("What the trucks actually sold, from gold.truck_day.")

    bounds = query("select min(date) as lo, max(date) as hi from gold.truck_day").iloc[0]
    lo, hi = bounds["lo"], bounds["hi"]
    default_start = max(lo, hi - timedelta(days=180))
    start, end = st.slider("Dates", min_value=lo, max_value=hi, value=(default_start, hi), format="MMM D, YYYY")

    daily = query(
        """
        select date, count(*) as trucks_out, sum(orders) as orders, sum(revenue_usd) as revenue
        from gold.truck_day
        where date between %s and %s
        group by date order by date
        """,
        (start, end),
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily["revenue_7d"] = daily["revenue"].rolling(7, min_periods=1).mean()

    c = st.columns(4)
    c[0].metric("Days", f"{len(daily):,}")
    c[1].metric("Orders", f"{daily['orders'].sum():,.0f}")
    c[2].metric("Revenue", money(daily["revenue"].sum()))
    c[3].metric("Avg trucks out per day", f"{daily['trucks_out'].mean():.1f}")

    st.subheader("Daily revenue")
    base = alt.Chart(daily).encode(x=alt.X("date:T", title=None))
    st.altair_chart(
        (
            base.mark_line(opacity=0.3).encode(y=alt.Y("revenue:Q", title="Revenue ($)"))
            + base.mark_line(strokeWidth=2.5).encode(y="revenue_7d:Q",
                                                      tooltip=[alt.Tooltip("date:T"),
                                                               alt.Tooltip("revenue_7d:Q", title="7-day average", format="$,.0f")])
        ).properties(height=280),
        width="stretch",
    )
    st.caption("Thin line: each day. Thick line: 7-day average.")

    left, right = st.columns(2)
    spots = query(
        """
        select l.location_name, d.zone, count(*) as visits,
               avg(d.orders) as avg_orders, sum(d.revenue_usd) as revenue
        from gold.truck_day d join silver.locations l using (location_id)
        where d.date between %s and %s
        group by 1, 2
        """,
        (start, end),
    )
    with left:
        st.subheader("Revenue by spot")
        st.altair_chart(
            alt.Chart(spots)
            .mark_bar()
            .encode(
                x=alt.X("revenue:Q", title="Revenue ($)"),
                y=alt.Y("location_name:N", sort="-x", title=None),
                color=alt.Color("zone:N", title="Zone"),
                tooltip=["location_name", "zone", "visits",
                         alt.Tooltip("avg_orders:Q", format=".0f", title="Avg orders per visit"),
                         alt.Tooltip("revenue:Q", format="$,.0f")],
            )
            .properties(height=420),
            width="stretch",
        )
    by_truck = query(
        """
        select t.truck_name, d.cuisine, count(*) as days_out,
               avg(d.orders) as avg_orders, avg(d.sold_out::int) as sellout_rate
        from gold.truck_day d join silver.trucks t using (truck_id)
        where d.date between %s and %s
        group by 1, 2
        """,
        (start, end),
    )
    with right:
        st.subheader("Average orders by truck")
        st.altair_chart(
            alt.Chart(by_truck)
            .mark_bar()
            .encode(
                x=alt.X("avg_orders:Q", title="Average orders per day out"),
                y=alt.Y("truck_name:N", sort="-x", title=None),
                color=alt.Color("cuisine:N", title="Cuisine"),
                tooltip=["truck_name", "cuisine", "days_out",
                         alt.Tooltip("avg_orders:Q", format=".0f"),
                         alt.Tooltip("sellout_rate:Q", format=".0%", title="Sold out")],
            )
            .properties(height=420),
            width="stretch",
        )

    st.subheader("Data cleaning, from silver")
    dq = query(
        """
        select count(*) as rows,
               sum(was_duplicated::int)       as duplicated,
               sum(location_code_fixed::int)  as location_fixed,
               sum(revenue_cents_fixed::int)  as cents_fixed,
               sum(is_pos_outage::int)        as pos_outage
        from silver.daily_sales
        where date between %s and %s
        """,
        (start, end),
    ).iloc[0]
    c = st.columns(5)
    c[0].metric("Clean sales rows", f"{int(dq['rows'] or 0):,}")
    c[1].metric("Arrived more than once", f"{int(dq['duplicated'] or 0):,}")
    c[2].metric("Messy spot codes fixed", f"{int(dq['location_fixed'] or 0):,}")
    c[3].metric("Revenue in cents fixed", f"{int(dq['cents_fixed'] or 0):,}")
    c[4].metric("Point-of-sale outages", f"{int(dq['pos_outage'] or 0):,}")


# --------------------------------------------------------------------------- #
# App shell
# --------------------------------------------------------------------------- #
def sidebar_status() -> None:
    with st.sidebar:
        st.markdown("### Pipeline status")
        load = query("select max(finished_at) as t from bronze.load_runs").iloc[0]["t"]
        pred = query("select max(finished_at) as t from gold.predict_runs").iloc[0]["t"]
        fmt = lambda t: t.tz_convert("America/Los_Angeles").strftime("%b %d, %I:%M %p PT") if pd.notna(t) else "never"
        st.caption(f"Data loaded through **{last_actual_date():%b %d, %Y}**")
        st.caption(f"Last data load: {fmt(pd.Timestamp(load)) if load else 'never'}")
        st.caption(f"Last forecast run: {fmt(pd.Timestamp(pred)) if pred else 'never'}")
        if st.button("Refresh data"):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.caption(
            "TruckCast: a synthetic network of 20 LA food trucks and 18 spots. "
            "Daily pipeline: synthetic feed → Postgres bronze/silver/gold → LightGBM forecast → "
            "greedy spot planner → this dashboard."
        )


def main() -> None:
    if not database_url():
        st.error(
            "No database connection found. Set DATABASE_URL in `.streamlit/secrets.toml`, "
            "as an environment variable, or in the project's `.env` file."
        )
        st.stop()
    try:
        sidebar_status()
    except psycopg.Error as e:
        st.error(f"Couldn't reach the database ({type(e).__name__}). Check DATABASE_URL and that the project is awake.")
        st.stop()

    nav = st.navigation(
        [
            st.Page(page_plan, title="Parking plan", icon=":material/map:", url_path="plan", default=True),
            st.Page(page_scorecard, title="Plans vs actual", icon=":material/fact_check:", url_path="scorecard"),
            st.Page(page_model, title="Model health", icon=":material/monitor_heart:", url_path="model"),
            st.Page(page_history, title="Sales history", icon=":material/insights:", url_path="history"),
        ]
    )
    nav.run()


main()
