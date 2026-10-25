from pathlib import Path
import pandas as pd
import statsmodels.api as sm

base_dir = Path(__file__).resolve().parent
df = pd.read_stata(base_dir / "dataverse_files" / "AER merged.dta")

offer_features = [
    "ratio2", "ratio3", "size25", "size50",
    "size100", "askd2", "askd3"
]

basic = sm.add_constant(df[["treatment"]])
expanded = sm.add_constant(df[["treatment"] + offer_features])

models = {
    "Participation (1)": sm.Probit(df["gave"], basic).fit(disp=False),
    "Participation (2)": sm.Probit(df["gave"], expanded).fit(disp=False),
    "Donation dollars (1)": sm.OLS(df["amount"], basic).fit(),
    "Donation dollars (2)": sm.OLS(df["amount"], expanded).fit(),
}

columns = {}
for name, model in models.items():
    participation = name.startswith("Participation")

    if participation:
        effects = model.get_margeff(at="mean", dummy=True)
        coefficients = pd.Series(effects.margeff, index=model.params.index[1:])
        errors = pd.Series(effects.margeff_se, index=coefficients.index)
    else:
        coefficients, errors = model.params, model.bse

    column = {}
    for variable in ["treatment"] + offer_features + ["const"]:
        column[variable] = (
            f"{coefficients[variable]:.3f}" if variable in coefficients else ""
        )
        column[variable + "_SE"] = (
            f"({errors[variable]:.3f})" if variable in errors else ""
        )

    column["Observations"] = f"{int(model.nobs):,}"
    column["R-squared"] = "" if participation else f"{model.rsquared:.3f}"
    column["Pseudo R-squared"] = f"{model.prsquared:.3f}" if participation else ""
    columns[name] = pd.Series(column)

original_table = pd.DataFrame(columns)
original_table.index = [
    "" if label.endswith("_SE") else label
    for label in original_table.index
]

print(original_table.to_string())

original_table.to_latex(
    base_dir / "original_regressions.tex",
    escape=True,
    caption="Replication of Karlan and List (2007), Table 3, columns 1–2, "
            "and Table 4, Panel A, columns 1–2. Participation estimates are "
            "probit marginal effects at covariate means; donation estimates "
            "are OLS coefficients. Standard errors are in parentheses.",
    label="tab:original-regressions",
)