-- Build the gold (model-ready) layer from silver for one date range.
-- Run by pipeline/load.py with %(date_from)s and %(date_to)s.
-- Idempotent: rows for the range are deleted and rebuilt.
--
-- One row per truck per day it went out, with the spot, weather, traffic,
-- events, holiday and competition at that spot, plus history features that
-- only look at earlier days. Rows with an unknown truck or spot are left out.

DELETE FROM gold.truck_day WHERE date BETWEEN %(date_from)s AND %(date_to)s;

INSERT INTO gold.truck_day (
    date, truck_id, location_id, sale_id,
    orders, revenue_usd, sold_out, is_pos_outage,
    cuisine, avg_ticket_usd, daily_capacity_orders, truck_age_days,
    zone, neighborhood, foot_traffic_index, daily_permit_fee_usd,
    day_of_week, is_weekend, month, day_of_year, is_holiday,
    high_temp_f, low_temp_f, precip_mm, is_rainy, weather_was_filled,
    congestion_index, event_count, event_attendance,
    has_concert, has_sports_game, has_farmers_market, has_festival,
    same_cuisine_neighbors, other_neighbors,
    truck_orders_avg_7, truck_orders_avg_28, truck_spot_orders_avg,
    truck_spot_visits_before, truck_sellout_rate_28
)
WITH sales AS (
    -- every clean sale up to the end of the range (earlier days feed the lags)
    SELECT s.*, t.cuisine
    FROM silver.daily_sales s
    JOIN silver.trucks t USING (truck_id)
    WHERE NOT s.is_unknown_truck AND NOT s.is_unknown_location
      AND s.date <= %(date_to)s
),
history AS (
    SELECT s.*,
           avg(orders) OVER w7   AS truck_orders_avg_7,
           avg(orders) OVER w28  AS truck_orders_avg_28,
           avg(sold_out::int) FILTER (WHERE NOT is_pos_outage) OVER w28 AS truck_sellout_rate_28,
           avg(orders) OVER ws   AS truck_spot_orders_avg,
           count(*)    OVER ws   AS truck_spot_visits_before,
           -- trucks at the same spot that day (outage rows count: the truck was there)
           count(*) OVER (PARTITION BY date, location_id) - 1                      AS at_spot,
           count(*) OVER (PARTITION BY date, location_id, cuisine) - 1             AS same_cuisine
    FROM sales s
    WINDOW w7  AS (PARTITION BY truck_id ORDER BY date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING),
           w28 AS (PARTITION BY truck_id ORDER BY date ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING),
           ws  AS (PARTITION BY truck_id, location_id ORDER BY date
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
),
weather AS (
    -- fill a gap with the average of the nearest known days before and after
    SELECT w.date,
           coalesce(w.high_temp_f, round((pt.high_temp_f + nt.high_temp_f) / 2, 1), pt.high_temp_f, nt.high_temp_f) AS high_temp_f,
           coalesce(w.low_temp_f,  round((pt.low_temp_f  + nt.low_temp_f)  / 2, 1), pt.low_temp_f,  nt.low_temp_f)  AS low_temp_f,
           coalesce(w.precip_mm,   round((pp.precip_mm    + np.precip_mm)   / 2, 1), pp.precip_mm,    np.precip_mm)   AS precip_mm,
           w.is_temp_missing OR w.is_precip_missing AS was_filled
    FROM silver.weather w
    LEFT JOIN LATERAL (SELECT high_temp_f, low_temp_f FROM silver.weather x
                       WHERE x.date < w.date AND NOT x.is_temp_missing ORDER BY x.date DESC LIMIT 1) pt ON w.is_temp_missing
    LEFT JOIN LATERAL (SELECT high_temp_f, low_temp_f FROM silver.weather x
                       WHERE x.date > w.date AND NOT x.is_temp_missing ORDER BY x.date LIMIT 1) nt ON w.is_temp_missing
    LEFT JOIN LATERAL (SELECT precip_mm FROM silver.weather x
                       WHERE x.date < w.date AND NOT x.is_precip_missing ORDER BY x.date DESC LIMIT 1) pp ON w.is_precip_missing
    LEFT JOIN LATERAL (SELECT precip_mm FROM silver.weather x
                       WHERE x.date > w.date AND NOT x.is_precip_missing ORDER BY x.date LIMIT 1) np ON w.is_precip_missing
    WHERE w.date BETWEEN %(date_from)s AND %(date_to)s
),
ev AS (
    SELECT date, location_id,
           count(*)                                       AS event_count,
           coalesce(sum(expected_attendance), 0)          AS event_attendance,
           bool_or(event_type = 'concert')                AS has_concert,
           bool_or(event_type = 'sports_game')            AS has_sports_game,
           bool_or(event_type = 'farmers_market')         AS has_farmers_market,
           bool_or(event_type = 'festival')               AS has_festival
    FROM silver.events
    WHERE date BETWEEN %(date_from)s AND %(date_to)s
    GROUP BY date, location_id
)
SELECT h.date, h.truck_id, h.location_id, h.sale_id,
       h.orders, h.revenue_usd, h.sold_out, h.is_pos_outage,
       h.cuisine, t.avg_ticket_usd, t.daily_capacity_orders, (h.date - t.launch_date),
       l.zone, l.neighborhood, l.foot_traffic_index, l.daily_permit_fee_usd,
       (extract(isodow FROM h.date) - 1)::smallint,
       extract(isodow FROM h.date) >= 6,
       extract(month FROM h.date)::smallint,
       extract(doy FROM h.date)::smallint,
       hol.date IS NOT NULL,
       w.high_temp_f, w.low_temp_f, w.precip_mm, w.precip_mm >= 1, coalesce(w.was_filled, false),
       tf.congestion_index,
       coalesce(ev.event_count, 0), coalesce(ev.event_attendance, 0),
       coalesce(ev.has_concert, false), coalesce(ev.has_sports_game, false),
       coalesce(ev.has_farmers_market, false), coalesce(ev.has_festival, false),
       h.same_cuisine, h.at_spot - h.same_cuisine,
       round(h.truck_orders_avg_7, 1), round(h.truck_orders_avg_28, 1),
       round(h.truck_spot_orders_avg, 1), h.truck_spot_visits_before,
       round(h.truck_sellout_rate_28, 3)
FROM history h
JOIN silver.trucks t    USING (truck_id)
JOIN silver.locations l USING (location_id)
LEFT JOIN weather w     ON w.date = h.date
LEFT JOIN silver.traffic tf ON tf.date = h.date AND tf.location_id = h.location_id
LEFT JOIN silver.holidays hol ON hol.date = h.date
LEFT JOIN ev            ON ev.date = h.date AND ev.location_id = h.location_id
WHERE h.date BETWEEN %(date_from)s AND %(date_to)s;
