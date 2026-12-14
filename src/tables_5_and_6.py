"""Reproduce Table 5 and Table 6 of the repeat ridership paper.

Table 5 reports logistic regression models that predict whether a new rider
"continued", meaning the rider rode in at least four of weeks 5 to 12.

Table 6 reports how well those models rank riders they were not fitted on:
  1. Main test: fit on the Downtowner, evaluate on DASH.
  2. Temporal test: fit on earlier Downtowner riders, evaluate on 2019 riders.

Inputs (included in this repository with only the columns used here):
    data/interim/downtowner_trips.parquet    one row per completed Downtowner ride
    data/interim/dash_requests.parquet       one row per DASH ride request

Outputs:
    reports/tables/table5_regressions.csv
    reports/tables/table6_prediction_tests.csv

Run from the project root:
    python src/tables_5_and_6.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "interim"
TABLES = PROJECT / "reports" / "tables"

# A rider is "new" if first seen on or after these dates.
DOWNTOWNER_START = "2017-01-01"
DASH_START = "2025-07-01"

# Every rider needs 12 full weeks of records after the first ride.
FOLLOW_UP = pd.Timedelta(days=84)

# Temporal test: fit on riders who started before the first date and evaluate
# on riders who started on or after the second. The gap is 12 weeks, so every
# outcome used for fitting is known before the first test rider starts.
TEMPORAL_FIT_BEFORE = "2018-10-09"
TEMPORAL_TEST_FROM = "2019-01-01"

# Predictors. Model 1 uses the first ride only. Model 2 adds the first four weeks.
FIRST_RIDE = ["single_passenger", "weekday_morning", "weekday_evening", "weekend"]
FOUR_WEEKS = FIRST_RIDE + ["active_weeks_2_to_4", "log_rides_weeks_1_to_4"]
MODELS = {"Model 1: first ride": FIRST_RIDE, "Model 2: first four weeks": FOUR_WEEKS}
OUTCOME = "continued"

# Table 6 settings.
TOP_SHARE = 0.10          # the "top-scoring 10%" of riders
BOOTSTRAP_DRAWS = 2000    # resamples of riders for the confidence intervals
RANDOM_SEED = 20261206    # fixed so the intervals come out the same every run


# ---------------------------------------------------------------------------
# Step 1. Load the rides
# ---------------------------------------------------------------------------

def load_downtowner_rides():
    """Return completed Downtowner rides with a request time column, "time".

    One account holds 5,957 rides, several times more than any other. It cannot
    be one person, so it is removed.
    """
    rides = pd.read_parquet(DATA / "downtowner_trips.parquet")

    rides_per_account = rides["rider_id"].value_counts()
    shared_account = rides_per_account.index[0]
    assert rides_per_account.iloc[0] == 5957, "The shared account was not found."
    rides = rides[rides["rider_id"] != shared_account].copy()

    # The file stores the pickup time. DASH stores the request time, so the
    # Downtowner time is moved back by the wait to make the two comparable.
    rides["time"] = rides["pickup_ts"] - pd.to_timedelta(rides["wait_min"], unit="min")
    return rides


def load_dash_requests():
    """Return valid DASH requests and, separately, the completed rides among them."""
    requests = pd.read_parquet(DATA / "dash_requests.parquet")
    is_valid = ~requests["status"].isin(["Invalid", "Other Error"])
    requests = requests[(requests["season"] == "S2025") & is_valid]

    rides = requests[requests["status"] == "Completed"].copy()
    rides["time"] = rides["created_ts"]
    return requests, rides


# ---------------------------------------------------------------------------
# Step 2. Build one row per new rider
# ---------------------------------------------------------------------------

def count_rides_by_week(rides, first_ride_time):
    """Return a table of riders (rows) by weeks 1 to 12 (columns) holding ride counts.

    Week 1 is the seven days that begin at the rider's first ride, week 2 is the
    next seven days, and so on. Weeks without a ride are zero.
    """
    days_since_first = (rides["time"] - rides["rider_id"].map(first_ride_time)).dt.total_seconds() / 86400
    week = (days_since_first // 7).astype(int) + 1

    counts = pd.crosstab(rides["rider_id"], week)
    counts = counts.reindex(index=first_ride_time.index, columns=range(1, 13), fill_value=0)
    return counts


def build_rider_table(rides, first_ride_time):
    """Return one row per rider with the predictors and the outcome.

    rides            completed rides with columns rider_id, time and passengers
    first_ride_time  time of each selected rider's first completed ride
    """
    rides = rides[rides["rider_id"].isin(first_ride_time.index)]
    rides = rides.sort_values("time", kind="stable")
    weekly = count_rides_by_week(rides, first_ride_time)

    first_ride = rides.groupby("rider_id").head(1).set_index("rider_id").reindex(first_ride_time.index)
    is_weekday = first_ride["time"].dt.dayofweek < 5
    hour = first_ride["time"].dt.hour

    riders = pd.DataFrame({"first_ride_time": first_ride_time})

    # First-ride predictors (1 = yes, 0 = no). The comparison group for the
    # three time variables is a weekday ride at any other hour.
    riders["single_passenger"] = (first_ride["passengers"] == 1).astype(int)
    riders["weekday_morning"] = (is_weekday & hour.between(7, 9)).astype(int)    # 7:00 to 9:59 a.m.
    riders["weekday_evening"] = (is_weekday & (hour >= 19)).astype(int)          # 7:00 p.m. or later
    riders["weekend"] = (~is_weekday).astype(int)

    # Four-week predictors. Week 1 is left out of the active-week count because
    # every rider rides in week 1 by definition.
    riders["active_weeks_2_to_4"] = (weekly[[2, 3, 4]] > 0).sum(axis=1)
    riders["log_rides_weeks_1_to_4"] = np.log(weekly[[1, 2, 3, 4]].sum(axis=1))

    # Outcome: rode in at least four of the eight weeks from week 5 to week 12.
    active_weeks_5_to_12 = (weekly[list(range(5, 13))] > 0).sum(axis=1)
    riders[OUTCOME] = (active_weeks_5_to_12 >= 4).astype(int)
    return riders


def select_downtowner_riders(rides):
    """Return the rider table for new Downtowner riders with 12 weeks of follow-up."""
    first_ride_time = rides.groupby("rider_id")["time"].min()
    last_record = rides["time"].max()

    is_new = first_ride_time >= DOWNTOWNER_START
    has_follow_up = first_ride_time <= last_record - FOLLOW_UP
    return build_rider_table(rides, first_ride_time[is_new & has_follow_up])


def select_dash_riders(requests, rides):
    """Return the rider table for new DASH riders with 12 weeks of follow-up.

    A DASH rider is new if their first request of any kind was on or after the
    start date. Week 1 still begins at the first completed ride.
    """
    first_request_time = requests.groupby("rider_id")["created_ts"].min()
    first_ride_time = rides.groupby("rider_id")["time"].min()
    last_record = requests["created_ts"].max()

    is_new = first_request_time.reindex(first_ride_time.index) >= DASH_START
    has_follow_up = first_ride_time <= last_record - FOLLOW_UP
    return build_rider_table(rides, first_ride_time[is_new & has_follow_up])


# ---------------------------------------------------------------------------
# Step 3. Table 5: logistic regressions
# ---------------------------------------------------------------------------

def predictor_matrix(riders, predictors):
    """Return the predictor columns as numbers, with a constant term added."""
    return sm.add_constant(riders[predictors].astype(float), has_constant="add")


def fit_logit(riders, predictors):
    """Fit a logistic regression of the outcome on the predictors.

    Standard errors are heteroskedasticity-robust (type HC1).
    """
    model = sm.Logit(riders[OUTCOME], predictor_matrix(riders, predictors))
    return model.fit(disp=0, cov_type="HC1")


def make_table5(downtowner, dash):
    """Fit both models on each service and return one row per coefficient."""
    rows = []
    for service, riders in (("Downtowner", downtowner), ("DASH", dash)):
        for model_name, predictors in MODELS.items():
            fit = fit_logit(riders, predictors)
            odds_ratio_interval = np.exp(fit.conf_int())
            for term in fit.params.index:
                rows.append({
                    "service": service,
                    "model": model_name,
                    "term": term,
                    "coefficient": fit.params[term],
                    "standard_error": fit.bse[term],
                    "p_value": fit.pvalues[term],
                    "odds_ratio": np.exp(fit.params[term]),
                    "odds_ratio_low": odds_ratio_interval.loc[term, 0],
                    "odds_ratio_high": odds_ratio_interval.loc[term, 1],
                    "riders": int(fit.nobs),
                    "riders_who_continued": int(riders[OUTCOME].sum()),
                    "mcfadden_pseudo_r2": fit.prsquared,
                    "log_likelihood": fit.llf,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 4. Table 6: prediction on riders not used for fitting
# ---------------------------------------------------------------------------

def ranking_measures(continued, score):
    """Return the three measures reported in Table 6 for one set of scores.

    continued  1 if the rider continued, 0 if not
    score      any number where higher means "more likely to continue"

    Returns
      auc           chance that a rider who continued outranks one who did not
      pct_found     share of all continuers who fall in the top-scoring 10%
      pct_correct   share of the top-scoring 10% who continued
    """
    group_size = int(round(len(continued) * TOP_SHARE))
    cutoff = np.sort(score)[::-1][group_size - 1]   # score of the last rider in the group

    above_cutoff = score > cutoff
    tied_at_cutoff = score == cutoff

    # Riders above the cutoff are all in the group. The places left over go to
    # riders tied at the cutoff. Each of those places is credited with the
    # average outcome of the tied riders, so ties are shared evenly.
    places_left = group_size - above_cutoff.sum()
    continuers_in_group = continued[above_cutoff].sum() + places_left * continued[tied_at_cutoff].mean()

    auc = roc_auc_score(continued, score)
    pct_found = continuers_in_group / continued.sum() * 100
    pct_correct = continuers_in_group / group_size * 100
    return auc, pct_found, pct_correct


def measures_with_intervals(continued, score, rng):
    """Return the Table 6 measures with 95% bootstrap confidence intervals.

    The intervals come from resampling riders with replacement and taking the
    2.5th and 97.5th percentiles of each measure across the resamples.
    """
    continued = np.asarray(continued)
    score = np.asarray(score, dtype=float)
    n = len(continued)

    resampled = []
    for _ in range(BOOTSTRAP_DRAWS):
        picked = rng.integers(0, n, n)
        resampled.append(ranking_measures(continued[picked], score[picked]))
    low, high = np.percentile(np.array(resampled), [2.5, 97.5], axis=0)

    auc, pct_found, pct_correct = ranking_measures(continued, score)
    return {
        "riders": n,
        "riders_who_continued": int(continued.sum()),
        "auc": auc, "auc_low": low[0], "auc_high": high[0],
        "pct_found": pct_found, "pct_found_low": low[1], "pct_found_high": high[1],
        "pct_correct": pct_correct, "pct_correct_low": low[2], "pct_correct_high": high[2],
        "predicted_pct": score.mean() * 100,
        "observed_pct": continued.mean() * 100,
    }


def make_table6(downtowner, dash):
    """Run the main test and the temporal test and return one row per score."""
    rng = np.random.default_rng(RANDOM_SEED)

    started_early = downtowner[downtowner["first_ride_time"] < TEMPORAL_FIT_BEFORE]
    started_2019 = downtowner[downtowner["first_ride_time"] >= TEMPORAL_TEST_FROM]
    tests = (
        ("Main test: fit on Downtowner, evaluate on DASH", downtowner, dash),
        ("Temporal test: fit on earlier Downtowner, evaluate on 2019", started_early, started_2019),
    )

    rows = []
    for test_name, fit_group, test_group in tests:
        # The two regression models. Coefficients come from the fit group only
        # and are applied to the test group without any change.
        for model_name, predictors in MODELS.items():
            fit = fit_logit(fit_group, predictors)
            predicted = fit.predict(predictor_matrix(test_group, predictors))
            result = measures_with_intervals(test_group[OUTCOME], predicted, rng)
            rows.append({"test": test_name, "score": model_name, **result})

        # A plain count of active weeks, with no model at all. It ranks riders
        # but is not a probability, so it has no predicted share.
        result = measures_with_intervals(test_group[OUTCOME], test_group["active_weeks_2_to_4"], rng)
        result["predicted_pct"] = np.nan
        rows.append({"test": test_name, "score": "Active-week count (weeks 2 to 4)", **result})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def stars(p_value):
    """Return the significance stars used in Table 5."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def print_table5(table5):
    print("\nTable 5. Logistic regression models for continuation in weeks 5 to 12, by service")
    print("Coefficient with robust standard error in parentheses. * p<0.05, ** p<0.01, *** p<0.001\n")
    for (service, model), block in table5.groupby(["service", "model"], sort=False):
        print(f"{service}, {model}")
        for row in block.itertuples():
            estimate = f"{row.coefficient:.3f}{stars(row.p_value)}"
            print(f"    {row.term:<26}{estimate:>12}  ({row.standard_error:.3f})")
        first = block.iloc[0]
        print(f"    Riders {first.riders:,}, continued {first.riders_who_continued:,}, "
              f"McFadden pseudo-R2 {first.mcfadden_pseudo_r2:.3f}, log-likelihood {first.log_likelihood:,.1f}\n")


def print_table6(table6):
    print("Table 6. Predictive performance on riders not used for fitting")
    print("95% confidence intervals in parentheses\n")
    for test, block in table6.groupby("test", sort=False):
        print(f"{test} ({block.iloc[0].riders:,} riders)")
        for row in block.itertuples():
            predicted = "n/a" if np.isnan(row.predicted_pct) else f"{row.predicted_pct:.1f}%"
            print(f"    {row.score}")
            print(f"        AUC {row.auc:.2f} ({row.auc_low:.2f} to {row.auc_high:.2f})")
            print(f"        Continuers in top 10%: {row.pct_found:.0f}% ({row.pct_found_low:.0f} to {row.pct_found_high:.0f})")
            print(f"        Top 10% who continued: {row.pct_correct:.0f}% ({row.pct_correct_low:.0f} to {row.pct_correct_high:.0f})")
            print(f"        Predicted {predicted}, observed {row.observed_pct:.1f}%")
        print()


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def main():
    downtowner = select_downtowner_riders(load_downtowner_rides())
    dash = select_dash_riders(*load_dash_requests())

    # The samples must match the paper before any model is fitted.
    assert len(downtowner) == 19001, f"Expected 19,001 Downtowner riders, found {len(downtowner):,}."
    assert len(dash) == 1315, f"Expected 1,315 DASH riders, found {len(dash):,}."

    table5 = make_table5(downtowner, dash)
    table6 = make_table6(downtowner, dash)

    table5.to_csv(TABLES / "table5_regressions.csv", index=False)
    table6.to_csv(TABLES / "table6_prediction_tests.csv", index=False)

    print_table5(table5)
    print_table6(table6)
    print(f"Saved to {TABLES}")


if __name__ == "__main__":
    main()
