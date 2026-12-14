# Tampa repeat ridership: Tables 5 and 6

Code, data and results for two tables in a study of repeat ridership on two
on-demand ride services in downtown Tampa, Florida:

- the **Downtowner**, a door-to-door service (records from 2016 to 2019)
- **DASH**, a stop-based service (records from June 2025 to January 2026)

Both tables are about one question: can we tell early on which new riders will
keep riding? A new rider "continued" if they rode in at least four of the eight
weeks from week 5 to week 12 after their first ride.

| Table | What it shows |
|---|---|
| Table 5 | Logistic regression models for continuation, fitted separately on each service. Model 1 uses the first ride only. Model 2 adds the first four weeks. |
| Table 6 | How well those models rank riders they were not fitted on: Downtowner models tested on DASH, and earlier Downtowner riders tested on 2019 riders. |

## What is in this repository

```
src/tables_5_and_6.py                       the script that produces both tables
data/interim/downtowner_trips.parquet       Downtowner rides
data/interim/dash_requests.parquet          DASH ride requests
reports/tables/table5_regressions.csv       Table 5 results
reports/tables/table6_prediction_tests.csv  Table 6 results
requirements.txt                            package versions
```

## How to run it

```
pip install -r requirements.txt
python src/tables_5_and_6.py
```

The script prints both tables and rewrites the two CSV files in
`reports/tables`. It takes about a minute. The random seed is fixed, so the
confidence intervals come out the same on every run.

## The data

The data files hold only the columns the script reads. Locations, addresses,
vehicles and trip details are not included.

`downtowner_trips.parquet`, one row per completed ride:

| Column | Meaning |
|---|---|
| `rider_id` | anonymized account identifier |
| `pickup_ts` | pickup date and time |
| `wait_min` | minutes between the request and the pickup |
| `passengers` | number of passengers on the booking |

`dash_requests.parquet`, one row per ride request:

| Column | Meaning |
|---|---|
| `rider_id` | anonymized account identifier (a code made for this repository) |
| `created_ts` | date and time of the request |
| `status` | how the request ended, for example `Completed` |
| `season` | service season, `S2025` for every row |
| `passengers` | number of passengers on the booking |

## How the script works

1. **Load the rides.** One Downtowner account holds 5,957 rides, far more than
   any other, so it is treated as a shared account and removed.
2. **Pick the new riders.** A rider is new if first seen on or after January 1,
   2017 (Downtowner) or July 1, 2025 (DASH), with 12 full weeks of records
   after the first ride. That gives 19,001 Downtowner riders and 1,315 DASH
   riders.
3. **Build one row per rider** with the predictors and the outcome.
4. **Table 5.** Fit Model 1 and Model 2 on each service, with robust standard
   errors.
5. **Table 6.** Fit on one group, predict for another group without changing
   the coefficients, then measure how well the predictions rank riders. The 95%
   confidence intervals come from 2,000 resamples of riders.

## Predictors

| Name in the code | Meaning |
|---|---|
| `single_passenger` | the first ride was booked for one passenger |
| `weekday_morning` | the first ride was on a weekday between 7:00 and 9:59 a.m. |
| `weekday_evening` | the first ride was on a weekday at 7:00 p.m. or later |
| `weekend` | the first ride was on a Saturday or Sunday |
| `active_weeks_2_to_4` | number of weeks 2 to 4 with at least one ride (0 to 3) |
| `log_rides_weeks_1_to_4` | natural log of the number of rides in weeks 1 to 4 |

## Measures in Table 6

- **AUC**: the chance that a rider who continued gets a higher score than one
  who did not. 0.5 is no better than guessing and 1.0 is perfect.
- **Continuers in the top 10%**: of all riders who continued, the share found
  among the 10% of riders with the highest scores.
- **Top 10% who continued**: of the 10% of riders with the highest scores, the
  share who continued.
- **Predicted and observed**: the average predicted chance of continuing next
  to the share who actually did.
