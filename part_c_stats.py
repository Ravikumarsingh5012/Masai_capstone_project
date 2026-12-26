import os
import pandas as pd
import numpy as np
from scipy import stats

def main():
    # Load clean datasets
    df_tickets = pd.read_csv('data/clean/tickets.csv')
    df_subs = pd.read_csv('data/clean/subscribers.csv')
    df_agents = pd.read_csv('data/agents.csv')

    # --- 1. Descriptives & Outliers ---
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    res_hours = df_closed['resolution_hours'].astype(float)

    n = len(res_hours)
    mean_val = res_hours.mean()
    median_val = res_hours.median()
    std_sample = res_hours.std(ddof=1) # degree of freedom = 1 for sample
    std_pop = res_hours.std(ddof=0)   # degree of freedom = 0 for population
    skew_val = res_hours.skew()
    q1 = res_hours.quantile(0.25)
    q3 = res_hours.quantile(0.75)

    df_desc = pd.DataFrame([
        ('n', round(float(n), 2)),
        ('mean', round(mean_val, 2)),
        ('median', round(median_val, 2)),
        ('std_sample', round(std_sample, 2)),
        ('std_population', round(std_pop, 2)),
        ('skew', round(skew_val, 2)),
        ('q1', round(q1, 2)),
        ('q3', round(q3, 2))
    ], columns=['metric', 'value'])
    os.makedirs('outputs', exist_ok=True)
    df_desc.to_csv('outputs/descriptives.csv', index=False)

    iqr = q3 - q1
    outliers_list = []
    for k in [1.0, 1.5, 3.0]:
        upper_fence = q3 + k * iqr
        count = int((res_hours > upper_fence).sum())
        outliers_list.append(('iqr', f'{k:.1f}', count))

    z_scores = (res_hours - mean_val) / std_pop
    z_count = int((np.abs(z_scores) > 3).sum())
    outliers_list.append(('z_score', '3.0', z_count))

    df_outliers = pd.DataFrame(outliers_list, columns=['method', 'parameter', 'count'])
    df_outliers.to_csv('outputs/outliers.csv', index=False)

    # --- 2. Hypothesis Testing & Confidence Interval ---
    # H0: mean resolution hours of app tickets = call tickets
    app_res = df_closed[df_closed['channel'] == 'app']['resolution_hours'].astype(float)
    call_res = df_closed[df_closed['channel'] == 'call']['resolution_hours'].astype(float)

    t_stat, p_val = stats.ttest_ind(app_res, call_res, equal_var=False)

    # 95% Confidence Interval for the difference in means
    n_app, n_call = len(app_res), len(call_res)
    mean_diff = app_res.mean() - call_res.mean()
    var_app, var_call = app_res.var(ddof=1), call_res.var(ddof=1)
    se_diff = np.sqrt(var_app/n_app + var_call/n_call)

    # Satterthwaite-Welch degrees of freedom
    df_sw = (var_app/n_app + var_call/n_call)**2 / ((var_app/n_app)**2 / (n_app - 1) + (var_call/n_call)**2 / (n_call - 1))
    t_crit = stats.t.ppf(0.975, df=df_sw) # Finds the two-tailed critical t-value for a 95% confidence level (alpha = 0.05, leaving 0.025 in each tail)
    ci_lower = mean_diff - t_crit * se_diff # confidence interval lower bound
    ci_upper = mean_diff + t_crit * se_diff # confidence interval upper bound

    df_tests = pd.DataFrame([
        ('t_statistic', round(t_stat, 4)),
        ('p_value', round(p_val, 6)),
        ('difference_of_means', round(mean_diff, 4)),
        ('ci_95_lower', round(ci_lower, 4)),
        ('ci_95_upper', round(ci_upper, 4))
    ], columns=['metric', 'value'])
    df_tests.to_csv('outputs/hypothesis_tests.csv', index=False)

    # --- 3. Correlation & Agent Performance Change ---
    # Correlation between tenure_months and monthly_charges_inr
    corr_coef, corr_p = stats.pearsonr(df_subs['tenure_months'], df_subs['monthly_charges_inr'])

    # Paired t-test on agents before vs after training
    agent_t_stat, agent_p_val = stats.ttest_rel(df_agents['hours_after'], df_agents['hours_before'])

    df_corr_paired = pd.DataFrame([
        ('pearson_r', round(corr_coef, 4)),
        ('pearson_p', round(corr_p, 6)),
        ('paired_t_statistic', round(agent_t_stat, 4)),
        ('paired_p_value', round(agent_p_val, 6))
    ], columns=['metric', 'value'])
    df_corr_paired.to_csv('outputs/correlations_paired.csv', index=False)

    print("Description of data:", df_desc.to_dict())
    print("Outliers:", df_outliers.to_dict())
    print("Hypothesis tests:", df_tests.to_dict())
    print("Correlation & Paired t-test:", df_corr_paired.to_dict())

if __name__ == '__main__':
    main()
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

def run_sampling_clt(): # clt = central limit theorem
    # Load tickets
    df_tickets = pd.read_csv('data/clean/tickets.csv')
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    df_closed['resolution_hours'] = df_closed['resolution_hours'].astype(float)

    # 1. Sampling Experiment
    pop_mean = df_closed['resolution_hours'].mean()
    pop_city_shares = df_closed['city'].value_counts(normalize=True).to_dict()
    all_cities = list(pop_city_shares.keys())

    def compute_metrics(sample_df):
        # mean_error
        s_mean = sample_df['resolution_hours'].mean()
        mean_err = abs(s_mean - pop_mean)

        # city_tvd
        s_shares = sample_df['city'].value_counts(normalize=True).to_dict()
        tvd = 0.5 * sum(abs(s_shares.get(c, 0.0) - pop_city_shares.get(c, 0.0)) for c in all_cities) # Total Variation Distance
        return mean_err, tvd

    # Simple Random Sample (SRS)
    srs_sample = df_closed.sample(400, random_state=7)
    srs_err, srs_tvd = compute_metrics(srs_sample)

    # Stratified Sample
    strat_sample = df_closed.groupby('city', group_keys=False).sample(frac=400/len(df_closed), random_state=7)
    strat_err, strat_tvd = compute_metrics(strat_sample)

    # Convenience Sample
    conv_df = df_closed.sort_values(by=['city', 'ticket_id']).copy()
    conv_sample = conv_df.head(400)
    conv_err, conv_tvd = compute_metrics(conv_sample)

    # Write outputs/sampling.csv
    sampling_results = [
        {'method': 'srs', 'n': len(srs_sample), 'mean_error': round(srs_err, 4), 'city_tvd': round(srs_tvd, 4)},
        {'method': 'stratified', 'n': len(strat_sample), 'mean_error': round(strat_err, 4), 'city_tvd': round(strat_tvd, 4)},
        {'method': 'convenience', 'n': len(conv_sample), 'mean_error': round(conv_err, 4), 'city_tvd': round(conv_tvd, 4)}
    ]
    df_sampling = pd.DataFrame(sampling_results)
    os.makedirs('outputs', exist_ok=True)
    df_sampling.to_csv('outputs/sampling.csv', index=False)
    print("--- outputs/sampling.csv ---")
    display(df_sampling)

    # 2. Central Limit Theorem Experiment
    values = df_closed['resolution_hours'].values
    pop_std_ddof0 = np.std(values) # population standard deviation (ddof=0)
    pop_skew = float(stats.skew(values))

    rng = np.random.default_rng(42)
    sample_means = []
    for _ in range(500):
        s = rng.choice(values, size=50, replace=True)
        sample_means.append(np.mean(s))

    empirical_sd = np.std(sample_means, ddof=1) # sample standard deviation of sample means
    theoretical_se = pop_std_ddof0 / np.sqrt(50)
    ratio = empirical_sd / theoretical_se
    skew_means = float(stats.skew(sample_means))

    clt_results = {
        'empirical_sd_of_means': round(float(empirical_sd), 4),
        'theoretical_se': round(float(theoretical_se), 4),
        'ratio': round(float(ratio), 4),
        'skew_of_means': round(skew_means, 4),
        'skew_of_population': round(pop_skew, 4)
    }

    with open('outputs/clt.json', 'w', encoding='utf-8') as f:
        json.dump(clt_results, f, indent=2)
    print("\n--- outputs/clt.json ---")
    print(json.dumps(clt_results, indent=2))

run_sampling_clt()
import os
import pandas as pd
import numpy as np
from scipy import stats

def run_hypothesis_tests():
    # Load closed tickets
    df_tickets = pd.read_csv('data/clean/tickets.csv')
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    df_closed['resolution_hours'] = df_closed['resolution_hours'].astype(float)
    df_closed['created_at'] = pd.to_datetime(df_closed['created_at'])

    alpha = 0.05 # probability that alternate hypothesis will be true
    results = []

    # --- T1: One-sample t-test ---
    # H0: mean resolution time is 24 hours
    res_hours = df_closed['resolution_hours'].values
    n1 = len(res_hours)
    mean1 = np.mean(res_hours)
    var1 = np.var(res_hours, ddof=1)
    t1_stat = (mean1 - 24) / (np.sqrt(var1) / np.sqrt(n1)) # S.E =  (np.sqrt(var1) / np.sqrt(n1))
    df1 = n1 - 1
    p1_val = 2 * (1 - stats.t.cdf(abs(t1_stat), df=df1)) # 1 - stats.t.cdf(abs(t1_stat), df=df1) = gives the area under one tail therefore * 2
    dec1 = "reject_H0" if p1_val < alpha else "fail_to_reject_H0"
    results.append({
        'test_id': 'T1',
        'description': 'One-sample: H0 mean resolution time is 24 hours',
        'statistic': round(t1_stat, 4),
        'df': float(df1),
        'p_value': round(p1_val, 6),
        'decision': dec1
    })

    # --- T2: Two-sample t-test (Weekday vs Weekend) ---
    # Monday=0, Friday=4, Saturday=5, Sunday=6
    # H0 equal mean resolution time
    df_closed['is_weekend'] = df_closed['created_at'].dt.dayofweek.isin([5, 6])
    weekday_hours = df_closed[~df_closed['is_weekend']]['resolution_hours'].values
    weekend_hours = df_closed[df_closed['is_weekend']]['resolution_hours'].values

    nw = len(weekday_hours)
    ne = len(weekend_hours)
    mw = np.mean(weekday_hours)
    me = np.mean(weekend_hours)
    vw = np.var(weekday_hours, ddof=1)
    ve = np.var(weekend_hours, ddof=1)

    t2_stat = (mw - me) / np.sqrt(vw/nw + ve/ne)
    df2 = nw + ne - 2 #  the Welch standard error with n1 + n2 − 2 degrees of freedom
    p2_val = 2 * (1 - stats.t.cdf(abs(t2_stat), df=df2))
    dec2 = "reject_H0" if p2_val < alpha else "fail_to_reject_H0"
    results.append({
        'test_id': 'T2',
        'description': 'Two-sample: Weekday vs Weekend mean resolution time, H0: equal mean resolution time',
        'statistic': round(t2_stat, 4),
        'df': float(df2),
        'p_value': round(p2_val, 6),
        'decision': dec2
    })

    # --- T3: Paired t-test (Agent performance before vs after) ---
    # H0 the mean difference is 0
    df_agents = pd.read_csv('data/agents.csv')
    before = df_agents['hours_before'].values
    after = df_agents['hours_after'].values
    diffs = before - after
    n3 = len(diffs)
    mean3 = np.mean(diffs)
    var3 = np.var(diffs, ddof=1)
    t3_stat = mean3 / (np.sqrt(var3) / np.sqrt(n3))
    df3 = n3 - 1
    p3_val = 2 * (1 - stats.t.cdf(abs(t3_stat), df=df3))
    dec3 = "reject_H0" if p3_val < alpha else "fail_to_reject_H0"
    results.append({
        'test_id': 'T3',
        'description': 'Paired: hours_before - hours_after difference for agents, H0: the mean difference is 0',
        'statistic': round(t3_stat, 4),
        'df': float(df3),
        'p_value': round(p3_val, 6),
        'decision': dec3
    })

    # --- T4: One-way ANOVA (Four Metro Cities) ---
    # H0 equal mean resolution time in the four cities
    metro_cities = ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai']
    metro_data = [df_closed[df_closed['city'] == city]['resolution_hours'].values for city in metro_cities]
    f_stat, p4_val = stats.f_oneway(*metro_data)
    dec4 = "reject_H0" if p4_val < alpha else "fail_to_reject_H0"
    results.append({
        'test_id': 'T4',
        'description': 'One-way ANOVA: Equal mean resolution time in four metro cities, H0: equal mean resolution time in the four cities',
        'statistic': round(f_stat, 4),
        'df': 3.0, # degree of freedom between groups  = 3
        'p_value': round(p4_val, 6),
        'decision': dec4
    })

    # --- T5: Chi-square test of independence (City vs Channel) ---
    # H0 channel mix does not depend on city
    df_metro = df_closed[df_closed['city'].isin(metro_cities)].copy()
    contingency_table = pd.crosstab(df_metro['city'], df_metro['channel']) # cross tabular format
    chi2_stat, p5_val, df5, expected = stats.chi2_contingency(contingency_table) # df = (4-1)*(3-1)
    dec5 = "reject_H0" if p5_val < alpha else "fail_to_reject_H0"
    results.append({
        'test_id': 'T5',
        'description': 'Chi-square: Channel mix independence across four metro cities, H0: channel mix does not depend on city',
        'statistic': round(chi2_stat, 4),
        'df': float(df5),
        'p_value': round(p5_val, 6),
        'decision': dec5
    })

    df_results = pd.DataFrame(results)
    os.makedirs('outputs', exist_ok=True)
    df_results.to_csv('outputs/hypothesis_tests.csv', index=False)
    display(df_results)

run_hypothesis_tests()
import os
import numpy as np
import pandas as pd
from scipy import stats

def run_intervals_and_errors():
    # Load closed tickets
    df_tickets = pd.read_csv('data/clean/tickets.csv')
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    df_closed['resolution_hours'] = df_closed['resolution_hours'].astype(float)

    # --- Task 4.1: Confidence Intervals for Metro Cities ---
    metro_cities = ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai']
    ci_records = []
    for city in metro_cities:
        city_hours = df_closed[df_closed['city'] == city]['resolution_hours'].values
        n = len(city_hours)
        mean_val = np.mean(city_hours)
        s = np.std(city_hours, ddof=1)
        se = s / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n-1)
        margin = t_crit * se
        ci_low = mean_val - margin
        ci_high = mean_val + margin
        ci_records.append({
            'city': city,
            'n': n,
            'mean': round(float(mean_val), 4),
            'ci_low': round(float(ci_low), 4),
            'ci_high': round(float(ci_high), 4)
        })

    df_ci = pd.DataFrame(ci_records)
    os.makedirs('outputs', exist_ok=True)
    df_ci.to_csv('outputs/confidence_intervals.csv', index=False)
    print("--- Confidence Intervals (outputs/confidence_intervals.csv) ---")
    display(df_ci)

    # --- Task 4.2: Simulation Study for Error Rates ---
    pop_values = df_closed['resolution_hours'].values
    pop_mean = np.mean(pop_values)

    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    error_results = []

    for true_mean, sample_size in scenarios:
        # Shift population to have the desired true mean
        shifted_pop = pop_values - pop_mean + true_mean

        # Fresh RNG for each scenario as per instructions
        rng = np.random.default_rng(11)
        rejections = 0
        num_simulations = 2000

        # t critical value
        t_crit = stats.t.ppf(0.975, df=sample_size - 1)

        for _ in range(num_simulations):
            # Sample with replacement
            sample = rng.choice(shifted_pop, size=sample_size, replace=True)
            s_mean = np.mean(sample)
            s_std = np.std(sample, ddof=1)

            # One-sample t-test: H0 mean = 24
            t_stat = (s_mean - 24) / (s_std / np.sqrt(sample_size))
            if np.abs(t_stat) > t_crit:
                rejections += 1

        rejection_rate = rejections / num_simulations
        error_results.append({
            'true_mean': true_mean,
            'sample_size': sample_size,
            'rejection_rate': round(rejection_rate, 4)
        })

    df_errors = pd.DataFrame(error_results)
    df_errors.to_csv('outputs/error_rates.csv', index=False)
    print("\n--- Error Rates / Power Simulation (outputs/error_rates.csv) ---")
    display(df_errors)

run_intervals_and_errors()
