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