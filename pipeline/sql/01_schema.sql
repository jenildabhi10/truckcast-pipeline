-- TruckCast database: schemas and tables for the three layers.
-- Safe to run any number of times (everything is CREATE ... IF NOT EXISTS).
--
--   bronze  raw rows exactly as the files gave them (all text), never edited
--   silver  typed, deduplicated, codes cleaned, bad rows flagged (not dropped)
--   gold    one model-ready row per truck per operating day, with features

CREATE SCHEMA IF NOT EXISTS bronze;
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;

-- =====================================================================
-- BRONZE
-- Every value is stored as the text that was in the CSV, so nothing is
-- lost (trailing spaces, lowercase codes, empty cells, duplicate rows).
-- _batch is where the row came from: 'reference' (trucks, locations),
-- 'history' (the 2024-2025 files) or a date like '2026-01-15' (one raw
-- daily folder). _row is the line number in that file. Reloading a batch
-- deletes its old rows first, so a rerun never duplicates anything.
-- =====================================================================

CREATE TABLE IF NOT EXISTS bronze.trucks (
    truck_id text, truck_name text, cuisine text, avg_ticket_usd text,
    daily_capacity_orders text, launch_date text, weekly_day_off text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.locations (
    location_id text, location_name text, neighborhood text, zone text,
    latitude text, longitude text, foot_traffic_index text, daily_permit_fee_usd text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.daily_sales (
    sale_id text, date text, truck_id text, location_id text,
    orders text, revenue_usd text, sold_out text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.weather (
    date text, high_temp_f text, low_temp_f text, precip_mm text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.events (
    event_id text, date text, location_id text, event_type text,
    event_name text, expected_attendance text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.traffic (
    date text, location_id text, congestion_index text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

CREATE TABLE IF NOT EXISTS bronze.holidays (
    date text, holiday_name text, fleet_closed text,
    _batch text NOT NULL, _row integer NOT NULL, _source_file text NOT NULL,
    _loaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (_batch, _row)
);

-- One row per loader run, so you can see what was loaded and when.
CREATE TABLE IF NOT EXISTS bronze.load_runs (
    run_id        bigserial PRIMARY KEY,
    mode          text NOT NULL,          -- 'backfill' or 'date'
    batches       text[] NOT NULL,        -- which batches were (re)loaded
    date_from     date,                   -- silver/gold rebuilt for this range
    date_to       date,
    rows_loaded   integer NOT NULL,
    started_at    timestamptz NOT NULL,
    finished_at   timestamptz NOT NULL DEFAULT now()
);

-- =====================================================================
-- SILVER
-- =====================================================================

CREATE TABLE IF NOT EXISTS silver.trucks (
    truck_id              text PRIMARY KEY,
    truck_name            text NOT NULL,
    cuisine               text NOT NULL,
    avg_ticket_usd        numeric(8,2) NOT NULL,
    daily_capacity_orders integer NOT NULL,
    launch_date           date NOT NULL,
    weekly_day_off        text NOT NULL
);

CREATE TABLE IF NOT EXISTS silver.locations (
    location_id          text PRIMARY KEY,
    location_name        text NOT NULL,
    neighborhood         text NOT NULL,
    zone                 text NOT NULL,
    latitude             double precision NOT NULL,
    longitude            double precision NOT NULL,
    foot_traffic_index   numeric(6,3) NOT NULL,
    daily_permit_fee_usd numeric(8,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS silver.daily_sales (
    sale_id               text PRIMARY KEY,
    date                  date NOT NULL,
    truck_id              text NOT NULL,
    location_id           text NOT NULL,      -- trimmed and uppercased
    orders                integer,            -- NULL during a POS outage
    revenue_usd           numeric(12,2),      -- in dollars (cents rows fixed)
    sold_out              boolean NOT NULL,
    -- flags for what cleaning found; rows are kept, not dropped
    is_pos_outage         boolean NOT NULL,   -- orders and revenue missing
    was_duplicated        boolean NOT NULL,   -- arrived more than once
    location_code_fixed   boolean NOT NULL,   -- code was lowercase or padded
    revenue_cents_fixed   boolean NOT NULL,   -- revenue looked 100x too high, divided by 100
    is_unknown_truck      boolean NOT NULL,
    is_unknown_location   boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS silver_daily_sales_date ON silver.daily_sales (date);

CREATE TABLE IF NOT EXISTS silver.weather (
    date            date PRIMARY KEY,
    high_temp_f     numeric(5,1),       -- NULL when the feed had a gap
    low_temp_f      numeric(5,1),
    precip_mm       numeric(6,1),
    is_temp_missing boolean NOT NULL,
    is_precip_missing boolean NOT NULL
);

CREATE TABLE IF NOT EXISTS silver.events (
    event_id            text PRIMARY KEY,
    date                date NOT NULL,
    location_id         text NOT NULL,
    event_type          text NOT NULL,
    event_name          text,
    expected_attendance integer
);
CREATE INDEX IF NOT EXISTS silver_events_date ON silver.events (date);

CREATE TABLE IF NOT EXISTS silver.traffic (
    date             date NOT NULL,
    location_id      text NOT NULL,
    congestion_index numeric(5,3),
    PRIMARY KEY (date, location_id)
);

CREATE TABLE IF NOT EXISTS silver.holidays (
    date         date PRIMARY KEY,
    holiday_name text NOT NULL,
    fleet_closed boolean NOT NULL
);

-- =====================================================================
-- GOLD
-- One row per truck per day it went out. Target columns are orders and
-- revenue_usd (NULL on outage days, so filter them out for training).
-- Every lag feature uses only days before the row's date, so nothing
-- leaks from the future.
-- =====================================================================

CREATE TABLE IF NOT EXISTS gold.truck_day (
    date                      date NOT NULL,
    truck_id                  text NOT NULL,
    location_id               text NOT NULL,
    sale_id                   text NOT NULL,
    -- targets
    orders                    integer,
    revenue_usd               numeric(12,2),
    sold_out                  boolean NOT NULL,
    is_pos_outage             boolean NOT NULL,
    -- truck
    cuisine                   text NOT NULL,
    avg_ticket_usd            numeric(8,2) NOT NULL,
    daily_capacity_orders     integer NOT NULL,
    truck_age_days            integer NOT NULL,
    -- spot
    zone                      text NOT NULL,
    neighborhood              text NOT NULL,
    foot_traffic_index        numeric(6,3) NOT NULL,
    daily_permit_fee_usd      numeric(8,2) NOT NULL,
    -- calendar
    day_of_week               smallint NOT NULL,  -- 0 = Monday
    is_weekend                boolean NOT NULL,
    month                     smallint NOT NULL,
    day_of_year               smallint NOT NULL,
    is_holiday                boolean NOT NULL,
    -- weather (gaps filled from the nearest days before and after)
    high_temp_f               numeric(5,1),
    low_temp_f                numeric(5,1),
    precip_mm                 numeric(6,1),
    is_rainy                  boolean,            -- precip_mm >= 1
    weather_was_filled        boolean NOT NULL,
    -- traffic and events at the spot that day
    congestion_index          numeric(5,3),
    event_count               smallint NOT NULL,
    event_attendance          integer NOT NULL,
    has_concert               boolean NOT NULL,
    has_sports_game           boolean NOT NULL,
    has_farmers_market        boolean NOT NULL,
    has_festival              boolean NOT NULL,
    -- competition at the same spot that day
    same_cuisine_neighbors    smallint NOT NULL,
    other_neighbors           smallint NOT NULL,
    -- history (only earlier days)
    truck_orders_avg_7        numeric(8,1),       -- mean orders over the truck's last 7 working days
    truck_orders_avg_28       numeric(8,1),
    truck_spot_orders_avg     numeric(8,1),       -- mean orders this truck has done at this spot before
    truck_spot_visits_before  integer NOT NULL,
    truck_sellout_rate_28     numeric(5,3),
    built_at                  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (date, truck_id)
);
CREATE INDEX IF NOT EXISTS gold_truck_day_loc ON gold.truck_day (location_id, date);
