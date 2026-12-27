# LA Food Truck Network: synthetic dataset

A fleet of 20 food trucks works 18 spots around Los Angeles. For every day in
2024 and 2025 you know where each truck parked and how much it sold, plus the
weather, local events and street congestion. The business question:

> **Where should each truck park tomorrow to sell the most?**

That splits into two parts: forecast each truck's sales at each possible spot
(forecasting), then assign trucks to spots (optimization). The data is
synthetic but built with real structure hidden in it, so a good model should
find patterns that you can check against an answer key.

Regenerate everything with `python generate_data.py` (seed 42, numpy + pandas
only; the same seed always gives identical files).

## Tables (`data/`)

| File | Rows | Grain |
|---|---|---|
| `daily_sales.csv` | 11,565 | one truck on one day (the fact table) |
| `trucks.csv` | 20 | one truck |
| `locations.csv` | 18 | one parking spot |
| `weather.csv` | 731 | one day, city-wide |
| `events.csv` | 931 | one event at one spot on one day |
| `traffic.csv` | 13,158 | one spot on one day |
| `holidays.csv` | 16 | one US public holiday |

Date range: 2024-01-01 to 2025-12-31. Join keys: `date`, `truck_id`, `location_id`.

### daily_sales.csv
| Column | Meaning |
|---|---|
| sale_id | Row id from the point-of-sale export |
| date | YYYY-MM-DD |
| truck_id | T01 to T20 |
| location_id | L01 to L18, where the truck parked that day |
| orders | Number of orders served |
| revenue_usd | Gross sales in US dollars |
| sold_out | True if the truck ran out of food (orders hit its capacity, so real demand was higher) |

A truck with no row on a date did not operate (day off, maintenance, bad
weather, or fleet holiday).

### trucks.csv
truck_id, truck_name, cuisine (tacos, ice_cream, bbq, burgers, sandwiches,
coffee, korean, vegan, ramen, seafood, pizza, mediterranean, indian),
avg_ticket_usd, daily_capacity_orders (most orders it can serve in a day),
launch_date, weekly_day_off.

### locations.csv
location_id, location_name, neighborhood, zone (office, beach, university,
nightlife, venue, park, neighborhood), latitude, longitude,
foot_traffic_index (1.0 = average spot), daily_permit_fee_usd.

### weather.csv
date, high_temp_f, low_temp_f, precip_mm.

### events.csv
event_id, date, location_id, event_type (concert, sports_game,
farmers_market, festival), event_name, expected_attendance.

### traffic.csv
date, location_id, congestion_index (0 = empty streets, 1 = gridlock).

### holidays.csv
date, holiday_name, fleet_closed (True means no truck operated).

## Daily feed (`pipeline/daily_generate.py`)

The 2024-2025 tables are the history. In a real pipeline new data arrives every
morning, so `pipeline/daily_generate.py` plays the same world forward one day at
a time and drops each day into its own raw folder:

```
raw/date=2026-01-01/daily_sales.csv
raw/date=2026-01-01/weather.csv
raw/date=2026-01-01/events.csv
raw/date=2026-01-01/traffic.csv
raw/date=2026-01-01/holidays.csv
```

Each file has the same columns as its table in `data/` (trucks and locations
don't change, so they stay in `data/`). The history files are never edited.

```bash
python pipeline/daily_generate.py                      # the next missing day (first run: 2026-01-01)
python pipeline/daily_generate.py --date 2026-01-15    # one given day (rewrites it if it exists)
python pipeline/daily_generate.py --through 2026-12-27 # every missing day up to that date
```

What to expect:

- Same world: same trucks, spots, parking habits and demand rules as the
  history, with the weather carrying on from Dec 31, 2025. Fleet growth keeps
  going, so sell-outs slowly become more common.
- Same mess: duplicates, point-of-sale outages, messy location codes, weather
  gaps, and now and then a truck whose revenue is logged in cents.
- Idempotent: a day's files depend only on the date and `--seed` (42, matching
  `generate_data.py`), so rerunning a day rewrites identical files and days can
  be made in any order. A day is written to a temp folder and swapped in, so a
  crashed run never leaves half a day behind.
- New ids are date-based so they never collide: sales `S20260101001`, events
  `E2026010101`.
- On Thanksgiving and Christmas the fleet is closed, so that day's
  `daily_sales.csv` has only its header.
- Truth for scoring each new day goes to `answer_key/daily/date=.../true_demand.csv`.

Takes a second or two per run (most of it is rebuilding the world from the seed).
numpy and pandas only, no database or cloud code.

## Database (`pipeline/load.py`, `pipeline/sql/`)

The data lands in Postgres (Supabase) in three layers:

| Schema | What's in it |
|---|---|
| `bronze` | Every file exactly as written, every value as text, duplicates and all. Never edited. `bronze.load_runs` logs each run. |
| `silver` | Typed and cleaned: duplicates removed, location codes fixed, revenue logged in cents divided by 100, POS outages kept as NULL. Each fix leaves a flag column (`was_duplicated`, `location_code_fixed`, `revenue_cents_fixed`, `is_pos_outage`, ...). |
| `gold` | `gold.truck_day`: one row per truck per day it went out, with the spot, weather (gaps filled from neighboring days), traffic, events, holiday, competition at the spot, and history features (7- and 28-day average orders, past orders at this spot, recent sell-out rate) that only use earlier days. |

`pipeline/sql/01_schema.sql` creates the schemas and tables (safe to rerun),
`02_silver.sql` and `03_gold.sql` rebuild a date range. `load.py` runs all three
in one transaction, so a run either fully lands or changes nothing, and rerunning a
date replaces it instead of adding a second copy. Dates are calendar days in Los
Angeles time.

### Run it on your Mac against Supabase

1. Install the packages (once), from the `food-truck-project` folder:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Give the loader your connection string, without it ever going into git.
   Copy the example file and paste your Session pooler string into it:
   ```bash
   cp .env.example .env
   open -e .env      # replace the DATABASE_URL line with your string, password included
   ```
   `.env` is in `.gitignore`. Alternatively run `export DATABASE_URL='...'` in the
   terminal instead of using the file.
3. Load everything once (history 2024-2025 plus every `raw/date=*` folder):
   ```bash
   python pipeline/load.py --backfill
   ```
   It prints the counts. With the data as shipped, expect about 39,700 bronze
   rows and 17,381 clean sales / model-ready rows for 2024-01-01 to 2026-12-26.
4. Each new day after that (this is what GitHub Actions will run):
   ```bash
   python pipeline/daily_generate.py --date 2026-12-27
   python pipeline/load.py --date 2026-12-27
   # or both in one go, for today in LA time:
   python pipeline/load.py --date today --generate
   ```
5. Check it in Supabase's SQL editor, for example:
   ```sql
   select * from bronze.load_runs order by run_id desc;
   select date, count(*), sum(revenue_usd) from gold.truck_day group by date order by date desc limit 7;
   ```

Before step 3, make sure the 2026 raw folders are on your Mac. If you copied
the project without `raw/`, rebuild them (about a minute; the files come out
identical every time):
```bash
python pipeline/daily_generate.py --through 2026-12-26
```

## Known data issues

The raw export behaves like real business data. Expect to clean:

- Duplicate rows from a point-of-sale re-sync
- Days where orders and revenue are missing (point-of-sale outage) even though the truck was out
- A month where one truck's revenue looks about 100 times too high
- Location codes that are lowercase or have trailing spaces
- Weather days with missing temperatures or rainfall
- Sold-out days, where `orders` understates true demand

## Suggested project path

1. Clean and join the tables; document every fix.
2. Explore: which effects can you see by eye (weather, events, weekdays)?
3. Forecast orders or revenue for any truck at any spot on a given day.
   Treat sold-out days carefully, since they hide real demand.
4. Optimize: given tomorrow's weather and events, assign trucks to spots to
   maximize revenue minus permit fees. Watch for trucks stealing each other's
   customers when they share a spot.
5. Score: compare your assignment with the historical one using
   `answer_key/true_demand.csv`.

`answer_key/` holds the hidden patterns and their true sizes. Open it only
after you've made your own findings.
