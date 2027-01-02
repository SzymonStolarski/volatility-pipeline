"""
The tables saved with every run. The functions that compute them are in
volatility_pipeline.evaluation and .models; here they are only called with the run's
settings, as the sections of A1_main.ipynb do.
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd
from scipy.stats import kurtosis, skew

from ..data import PreparedSeries
from ..evaluation import (
    arch_mcs, bai_ng_normality, dm_matrix, dm_vs_benchmark, exclude_dates, forecast_diagnostics,
    hyperparameter_table, mcs, normality_report, rescore, residual_diagnostics_table,
)
from ..models import (
    RealizedGARCH, asymmetry_summary, make_garch, param_matrix, pvalue_matrix,
)
from ..evaluation.normality import AD_SEED
from .models import garch_name
from .settings import seed


def data_tables(c: Mapping, data: PreparedSeries) -> dict[str, pd.DataFrame]:
    """Returns, proxies and roll days (sections 3 and 3.1)."""
    r = data.returns

    def describe(x):
        return {"count": int(x.count()), "mean": x.mean(), "std": x.std(), "min": x.min(),
                "max": x.max(), "skewness": skew(x), "excess kurtosis": kurtosis(x),
                "Bai-Ng joint p": bai_ng_normality(x)["bai_ng_joint_pval"]}

    stats = pd.DataFrame([
        {"Sample": "Training window", **describe(r[r.index <= c["TRAIN_END"]])},
        {"Sample": "Test window", **describe(r[(r.index >= c["TEST_START"]) & (r.index <= c["TEST_END"])])},
        {"Sample": "Full sample", **describe(r)},
    ]).set_index("Sample")
    normality = normality_report(r, name=c["TICKER"], n_boot=c["N_BOOT"], seed=c["RANDOM_SEED"])
    return {
        "descriptive_stats": stats,
        "returns_dependence": normality["dependence"],
        "returns_normality": normality["normality"],
        "proxy_diagnostics": data.diagnostics,
        "roll_days": pd.DataFrame({"roll_day": data.roll_days,
                                   "in_training_window": data.roll_days <= c["TRAIN_END"]}),
    }


def insample_tables(c: Mapping, data: PreparedSeries, names: list[str]) -> dict[str, pd.DataFrame]:
    """The GARCH models among `names`, fitted once on the training window (4.1 and 4.3)."""
    train = data.returns[data.returns.index <= c["TRAIN_END"]]
    out = {}

    garch = {garch_name(f, d): make_garch(f, d, asym_order=c["ASYM_ORDER"]).fit(train)
             for f, d in c["GARCH_SPECS"] if garch_name(f, d) in names}
    if garch:
        criteria = pd.DataFrame({n: m.info_criteria() for n, m in garch.items()}).T
        out |= {
            "information_criteria": criteria.rename_axis("Model").sort_values("BIC")[["LogL", "AIC", "BIC"]],
            "garch_coefficients": param_matrix(garch),
            "garch_pvalues": pvalue_matrix(garch, decimals=4),
            "asymmetry": asymmetry_summary(garch, alpha=0.05),
            "residual_diagnostics": residual_diagnostics_table(
                garch, lb_lag=20, n_boot=c["N_BOOT"], seed=c["RANDOM_SEED"],
                ad_seed=seed(c, in_a1=AD_SEED)),
        }

    rows = {}
    for measure in c["REALIZED_GARCH_SPECS"]:
        if f"RealGARCH-{measure}" in names:
            m = RealizedGARCH(data.proxies[measure], floor_q=c["REALGARCH_FLOOR_Q"]).fit(train)
            p, ic = m.params, m.info_criteria()
            rows[f"RealGARCH-{measure}"] = {
                **{k: p[k] for k in ("beta", "gamma", "phi", "xi", "tau1", "tau2", "sigma_u")},
                "persistence": m.persistence,
                **{k: ic[k] for k in ("LogL", "BIC", "LogL_joint")}}
    if rows:
        out["realized_garch_parameters"] = pd.DataFrame(rows).T.rename_axis("Model")
    return out


def forecast_tables(c: Mapping, data: PreparedSeries, results: dict) -> dict[str, pd.DataFrame]:
    """Everything computed from the forecasts (sections 9 and 10)."""
    versions = {
        "main": results,
        "scored on r^2": rescore(results, data.proxies["squared"], "squared"),
        "without roll days": exclude_dates(results, data.roll_days),
    }
    robust = pd.concat({
        version: pd.DataFrame({n: r.metrics() for n, r in res.items()}).T[["QLIKE", "RMSE"]]
        for version, res in versions.items()}, axis=1)
    for version in versions:
        robust[(version, "rank")] = robust[(version, "QLIKE")].rank().astype(int)

    out = {
        "forecast_diagnostics": forecast_diagnostics(results),
        "robustness": robust.sort_values(("main", "QLIKE")),
    }
    hyperparameters = hyperparameter_table(results)
    if len(hyperparameters):
        out["hyperparameters"] = hyperparameters
    if len(results) > 1:                                  # the tests compare models
        test = dict(loss=c["TEST_LOSS"], h=c["N_AHEAD"])
        boot = dict(loss=c["TEST_LOSS"], n_boot=c["N_BOOT"], seed=c["RANDOM_SEED"],
                    block_size=c["MCS_BLOCK_SIZE"])
        if c["DM_BENCHMARK"] in results:
            out["dm_vs_benchmark"] = dm_vs_benchmark(
                results, benchmark=c["DM_BENCHMARK"], alpha=c["DM_ALPHA"], **test)
        out["dm_pairwise_pvalues"] = dm_matrix(results, **test)[1]
        out["mcs_arch"] = arch_mcs(results, size=c["MCS_ALPHA"], **boot)
        out["mcs_own"] = mcs(results, alpha=c["MCS_ALPHA"], **boot).summary(mark_early_stop=True)
    return out
