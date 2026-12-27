-- Build the silver (clean) layer from bronze for one date range.
-- Run by pipeline/load.py with two parameters, %(date_from)s and %(date_to)s.
-- Idempotent: rows for the range are deleted and rebuilt, so a rerun gives
-- the same result. Reference tables (trucks, locations) are always rebuilt.
--
-- Cleaning rules (each one leaves a flag so you can see what changed):
--   duplicates      same sale_id arrived twice      -> keep one, was_duplicated
--   messy codes     ' l03', 'L03 '                   -> 'L03', location_code_fixed
--   POS outage      orders and revenue empty         -> kept as NULL, is_pos_outage
--   cents           revenue per order > 10x the truck's usual ticket
--                                                    -> divided by 100, revenue_cents_fixed
--   unknown ids     truck or spot not in the reference tables -> flagged
--   weather gaps    empty temperature or rainfall    -> kept as NULL, flagged
--                                                      (gold fills them)

-- ---------- reference tables ----------
DELETE FROM silver.trucks;
INSERT INTO silver.trucks
SELECT DISTINCT ON (upper(trim(truck_id)))
       upper(trim(truck_id)), trim(truck_name), lower(trim(cuisine)),
       NULLIF(trim(avg_ticket_usd), '')::numeric,
       NULLIF(trim(daily_capacity_orders), '')::numeric::integer,
       NULLIF(trim(launch_date), '')::date,
       trim(weekly_day_off)
FROM bronze.trucks
ORDER BY upper(trim(truck_id)), _loaded_at DESC, _row;

DELETE FROM silver.locations;
INSERT INTO silver.locations
SELECT DISTINCT ON (upper(trim(location_id)))
       upper(trim(location_id)), trim(location_name), trim(neighborhood), lower(trim(zone)),
       NULLIF(trim(latitude), '')::double precision,
       NULLIF(trim(longitude), '')::double precision,
       NULLIF(trim(foot_traffic_index), '')::numeric,
       NULLIF(trim(daily_permit_fee_usd), '')::numeric
FROM bronze.locations
ORDER BY upper(trim(location_id)), _loaded_at DESC, _row;

-- ---------- daily sales ----------
DELETE FROM silver.daily_sales WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO silver.daily_sales
WITH raw AS (
    SELECT b.*,
           count(*) OVER (PARTITION BY trim(b.sale_id)) AS copies,
           row_number() OVER (PARTITION BY trim(b.sale_id) ORDER BY b._batch, b._row) AS pick
    FROM bronze.daily_sales b
    WHERE NULLIF(trim(b.date), '')::date BETWEEN %(date_from)s AND %(date_to)s
),
typed AS (
    SELECT trim(sale_id)                               AS sale_id,
           trim(date)::date                            AS date,
           upper(trim(truck_id))                       AS truck_id,
           upper(trim(location_id))                    AS location_id,
           location_id <> upper(trim(location_id))     AS location_code_fixed,
           NULLIF(trim(orders), '')::numeric::integer  AS orders,
           NULLIF(trim(revenue_usd), '')::numeric      AS revenue_raw,
           lower(trim(sold_out)) IN ('true', 't', '1', 'yes') AS sold_out,
           copies > 1                                  AS was_duplicated
    FROM raw
    WHERE pick = 1
)
SELECT t.sale_id, t.date, t.truck_id, t.location_id, t.orders,
       CASE WHEN cents THEN round(t.revenue_raw / 100, 2) ELSE round(t.revenue_raw, 2) END,
       t.sold_out,
       (t.orders IS NULL OR t.revenue_raw IS NULL)    AS is_pos_outage,
       t.was_duplicated,
       t.location_code_fixed,
       cents                                          AS revenue_cents_fixed,
       tr.truck_id IS NULL                            AS is_unknown_truck,
       l.location_id IS NULL                          AS is_unknown_location
FROM typed t
LEFT JOIN silver.trucks tr ON tr.truck_id = t.truck_id
LEFT JOIN silver.locations l ON l.location_id = t.location_id
CROSS JOIN LATERAL (
    SELECT coalesce(t.revenue_raw / NULLIF(t.orders, 0) > 10 * tr.avg_ticket_usd, false) AS cents
) c;

-- ---------- weather ----------
DELETE FROM silver.weather WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO silver.weather
SELECT DISTINCT ON (trim(date)::date)
       trim(date)::date,
       NULLIF(trim(high_temp_f), '')::numeric,
       NULLIF(trim(low_temp_f), '')::numeric,
       NULLIF(trim(precip_mm), '')::numeric,
       NULLIF(trim(high_temp_f), '') IS NULL OR NULLIF(trim(low_temp_f), '') IS NULL,
       NULLIF(trim(precip_mm), '') IS NULL
FROM bronze.weather
WHERE NULLIF(trim(date), '')::date BETWEEN %(date_from)s AND %(date_to)s
ORDER BY trim(date)::date, _batch DESC, _row;

-- ---------- events ----------
DELETE FROM silver.events WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO silver.events
SELECT DISTINCT ON (trim(event_id))
       trim(event_id),
       trim(date)::date,
       upper(trim(location_id)),
       lower(trim(event_type)),
       trim(event_name),
       NULLIF(trim(expected_attendance), '')::numeric::integer
FROM bronze.events
WHERE NULLIF(trim(date), '')::date BETWEEN %(date_from)s AND %(date_to)s
ORDER BY trim(event_id), _batch DESC, _row;

-- ---------- traffic ----------
DELETE FROM silver.traffic WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO silver.traffic
SELECT DISTINCT ON (trim(date)::date, upper(trim(location_id)))
       trim(date)::date,
       upper(trim(location_id)),
       NULLIF(trim(congestion_index), '')::numeric
FROM bronze.traffic
WHERE NULLIF(trim(date), '')::date BETWEEN %(date_from)s AND %(date_to)s
ORDER BY trim(date)::date, upper(trim(location_id)), _batch DESC, _row;

-- ---------- holidays ----------
DELETE FROM silver.holidays WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO silver.holidays
SELECT DISTINCT ON (trim(date)::date)
       trim(date)::date,
       trim(holiday_name),
       lower(trim(fleet_closed)) IN ('true', 't', '1', 'yes')
FROM bronze.holidays
WHERE NULLIF(trim(date), '')::date BETWEEN %(date_from)s AND %(date_to)s
ORDER BY trim(date)::date, _batch DESC, _row;
