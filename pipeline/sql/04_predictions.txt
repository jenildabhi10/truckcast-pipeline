-- TruckCast forecast and parking plan: tables written by pipeline/predict.py.
-- Safe to run any number of times (everything is CREATE ... IF NOT EXISTS).
--
--   gold.predict_runs     one row per predict.py run: what the model was trained
--                         on and how it scored on a recent holdout
--   gold.recommendations  the parking plan: one row per truck for each plan date.
--                         Rerunning a date deletes that date's rows and writes
--                         them again, so a date never has two plans.

CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.predict_runs (
    run_id                bigserial PRIMARY KEY,
    plan_date             date NOT NULL,          -- the day the plan is for
    model_version         text NOT NULL,
    trained_through       date,                   -- last day of training data (plan_date - 1 or earlier)
    train_rows            integer NOT NULL,
    -- holdout: the 28 days before plan_date, scored by a model trained on the days before them
    holdout_from          date,
    holdout_to            date,
    holdout_rows          integer,
    mae_model             numeric(8,2),           -- mean absolute error in orders, LightGBM
    mae_baseline          numeric(8,2),           -- same rows, the truck's 7-day average
    trucks_available      integer NOT NULL,       -- launched, not their day off, fleet open
    fleet_closed          boolean NOT NULL,
    feed_source           text NOT NULL,          -- where the plan date's weather/events/traffic came from
    predicted_orders      integer,                -- plan totals (capped at each truck's capacity)
    predicted_revenue_usd numeric(12,2),
    predicted_profit_usd  numeric(12,2),
    started_at            timestamptz NOT NULL,
    finished_at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS gold_predict_runs_plan_date ON gold.predict_runs (plan_date);

CREATE TABLE IF NOT EXISTS gold.recommendations (
    plan_date              date NOT NULL,
    truck_id               text NOT NULL,
    location_id            text NOT NULL,         -- the spot the plan sends this truck to
    pick_order             smallint NOT NULL,     -- 1 = placed first by the greedy planner
    cuisine                text NOT NULL,
    zone                   text NOT NULL,
    same_cuisine_neighbors smallint NOT NULL,     -- other planned trucks at the spot, same cuisine
    other_neighbors        smallint NOT NULL,     -- other planned trucks at the spot, other cuisines
    predicted_orders       numeric(8,1) NOT NULL, -- model forecast (demand, before the capacity cap)
    capped_orders          numeric(8,1) NOT NULL, -- min(forecast, the truck's daily capacity)
    predicted_revenue_usd  numeric(10,2) NOT NULL,-- capped_orders x average ticket
    permit_fee_usd         numeric(8,2) NOT NULL,
    predicted_profit_usd   numeric(10,2) NOT NULL,-- revenue - permit fee
    model_version          text NOT NULL,
    run_id                 bigint NOT NULL REFERENCES gold.predict_runs (run_id),
    created_at             timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (plan_date, truck_id)
);
CREATE INDEX IF NOT EXISTS gold_recommendations_spot ON gold.recommendations (location_id, plan_date);
