"""Rebuild compact regression tables with full-precision estimates.

Re-estimate the notebook's existing logit and positive-gift OLS specifications
from AER merged.dta, retaining HC1 standard errors. Read the four original-paper
regressions from original_regressions.tex. Outputs are tabular environments;
main.tex supplies captions and placement. Requires pandas and statsmodels.
"""

from pathlib import Path
import re
import pandas as pd
import statsmodels.api as sm

base = Path(__file__).resolve().parent

def read_metadata(filename, participation):
    text = (base / filename).read_text(encoding='utf-8')
    count = re.search(r'\\textbf\{\s*No\. Observations:\s*\}\s*&\s*([\d,]+)', text)
    fit_label = r'Pseudo R-squ\.' if participation else r'R-squared'
    fit = re.search(r'\\textbf\{\s*' + fit_label + r':\s*\}\s*&\s*([\d.]+)', text)
    if not count or not fit:
        raise ValueError(f'Cannot read model metadata from {filename}')
    return int(count.group(1).replace(',', '')), float(fit.group(1))

def read_model(filename):
    text = (base / filename).read_text(encoding='utf-8')
    rows = {}
    for line in text.splitlines():
        match = re.match(r'\\textbf\{([^}]+)\}\s*&\s*([^&]+)&\s*([^&]+)&', line)
        if match:
            name, coef, se = match.groups()
            try:
                float(coef)
                float(se)
            except ValueError:
                continue
            rows[name.replace(r'\_', '_')] = (float(coef), float(se))
    assert len(rows) == 28, (filename, len(rows))
    return rows

X_cols = [
    'hpa', 'freq', 'mrm2', 'years', 'dormant', 'female', 'couple',
    'median_hhincome', 'psch_atlstba', 'powner', 'pop_propurban',
    'ave_hh_sz', 'page18_39',
]
raw_data = pd.read_stata(base / 'dataverse_files' / 'AER merged.dta')
data = raw_data[['amount', 'gave', 'treatment'] + X_cols].dropna()
predictors = data[['treatment'] + X_cols].copy()
for variable in X_cols:
    predictors['treatment_x_' + variable] = data['treatment'] * data[variable]
predictors = sm.add_constant(predictors)
contributors = data['gave'].eq(1)
logit_model = sm.Logit(data['gave'], predictors).fit(disp=False, cov_type='HC1')
ols_model = sm.OLS(data.loc[contributors, 'amount'], predictors.loc[contributors]).fit(cov_type='HC1')

def coefficients(model):
    return {name: (float(model.params[name]), float(model.bse[name]))
            for name in model.params.index}

logit, ols = coefficients(logit_model), coefficients(ols_model)
logit_n, logit_fit = int(logit_model.nobs), logit_model.prsquared
ols_n, ols_fit = int(ols_model.nobs), ols_model.rsquared

# Confirm that re-estimation agrees with the existing rounded exports.
for filename, estimates in [('logit_results.tex', logit), ('OLS_results.tex', ols)]:
    for name, (old_coef, old_se) in read_model(filename).items():
        coef, se = estimates[name]
        assert abs(coef - old_coef) < 0.000051, (filename, name, 'coefficient differs')
        assert abs(se - old_se) < 0.00051, (filename, name, 'standard error differs')
names = {
    'const': 'Constant', 'treatment': 'Matching offer',
    'hpa': 'Highest previous gift', 'freq': 'Prior donation count',
    'mrm2': 'Months since last gift', 'years': 'Years since first gift',
    'dormant': 'Already donated in 2005', 'female': 'Female', 'couple': 'Couple',
    'median_hhincome': 'ZIP: household income',
    'psch_atlstba': 'ZIP: college completion', 'powner': 'ZIP: homeownership',
    'pop_propurban': 'ZIP: urban population', 'ave_hh_sz': 'ZIP: household size',
    'page18_39': 'ZIP: share aged 18--39',
}

def label(name):
    if name.startswith('treatment_x_'):
        return r'Match $\times$ ' + names[name[12:]].lower()
    return names[name]

def number(value):
    if value and abs(value) < 0.0005:
        return f'{value:.2e}'
    return f'{value:.3f}'

def stars(pvalue):
    marks = '***' if pvalue < 0.01 else '**' if pvalue < 0.05 else '*' if pvalue < 0.10 else ''
    return r'\textsuperscript{' + marks + '}' if marks else ''

def combined(filename, selected, full=False):
    rows = [r'\begin{tabular}{lrr}', r'\toprule',
            r' & Participation: logit & Positive gift: OLS \\', r'\midrule']
    for name in selected:
        cells = [f'{number(model[name][0])}{stars(fitted.pvalues[name])} ({number(model[name][1])})'
                 for model, fitted in [(logit, logit_model), (ols, ols_model)]]
        rows.append(label(name) + ' & ' + ' & '.join(cells) + r' \\')
    if not full:
        rows += [r'Other pretreatment controls & Yes & Yes \\',
                 r'All treatment interactions & Yes & Yes \\']
    rows += [r'\midrule', f'Observations & {logit_n:,} & {ols_n:,}' + r' \\',
             f'Pseudo $R^2$ & {logit_fit:.3f} &' + r' \\',
             f'$R^2$ & & {ols_fit:.3f}' + r' \\',
             r'\bottomrule', r'\end{tabular}']
    (base / filename).write_text('\n'.join(rows) + '\n', encoding='utf-8')

selected = ['treatment', 'hpa', 'freq', 'mrm2',
            'treatment_x_hpa', 'treatment_x_freq', 'treatment_x_mrm2', 'const']
combined('two_part_compact.tex', selected)
combined('two_part_full.tex', list(logit), full=True)

# Keep every original-paper estimate, with its standard error on the same row.
# Obtain exact p-values using the same original-paper specifications.
features = ['ratio2', 'ratio3', 'size25', 'size50', 'size100', 'askd2', 'askd3']
basic = sm.add_constant(raw_data[['treatment']])
expanded = sm.add_constant(raw_data[['treatment'] + features])
original_probits = [sm.Probit(raw_data['gave'], x).fit(disp=False) for x in [basic, expanded]]
original_ols = [sm.OLS(raw_data['amount'], x).fit() for x in [basic, expanded]]
original_pvalues = []
for fitted in original_probits:
    effects = fitted.get_margeff(at='mean', dummy=True)
    original_pvalues.append(pd.Series(effects.pvalues, index=fitted.params.index[1:]))
original_pvalues += [fitted.pvalues for fitted in original_ols]
source = (base / 'original_regressions.tex').read_text(encoding='utf-8')
lines = source.splitlines()
original_names = {
    'treatment': 'Matching offer', 'ratio2': 'Match $\\times$ 2:1 ratio',
    'ratio3': 'Match $\\times$ 3:1 ratio',
    'size25': 'Match $\\times$ \\$25,000 maximum',
    'size50': 'Match $\\times$ \\$50,000 maximum',
    'size100': 'Match $\\times$ \\$100,000 maximum',
    'askd2': 'Match $\\times$ medium suggested gift',
    'askd3': 'Match $\\times$ high suggested gift', 'const': 'Constant',
}
rows = [r'\begin{tabular}{lrrrr}', r'\toprule',
        r' & \multicolumn{2}{c}{Participation} & \multicolumn{2}{c}{Donation dollars} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
        r' & (1) & (2) & (1) & (2) \\', r'\midrule']
for i, line in enumerate(lines):
    key = line.split('&')[0].strip()
    if key in original_names:
        coefs = [v.strip() for v in line.removesuffix(r'\\').split('&')[1:]]
        ses = [v.strip() for v in lines[i+1].removesuffix(r'\\').split('&')[1:]]
        cells = [f'{c}{stars(pvalues[key])} {s}'.strip() if c else ''
                 for c, s, pvalues in zip(coefs, ses, original_pvalues)]
        rows.append(original_names[key] + ' & ' + ' & '.join(cells) + r' \\')
    elif key in ['Observations', 'R-squared', 'Pseudo R-squared']:
        if key == 'Observations':
            rows.append(r'\midrule')
        rows.append(line)
rows += [r'\bottomrule', r'\end{tabular}']
(base / 'original_regressions_compact.tex').write_text('\n'.join(rows)+'\n', encoding='utf-8')
print('Rebuilt tables using the same specifications and HC1 errors; checked against saved exports.')
