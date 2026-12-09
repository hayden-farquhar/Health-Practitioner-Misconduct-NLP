"""Bias-corrected prevalence combining the coded sample with the classifier's corpus-wide labels.

Added 2026-12-09 (after the coded sample, the classifier and the language-model coder had all been
scored; nothing here was pre-specified). The sampling pool (2,978 decisions) is fully enumerated
by the classifier, and the coded sample is a stratified random sample from it. Within each period
stratum h, the corrected total for an indicator Y is

    T_h = sum over pool_h of f(x)  +  (N_h / n_h) * sum over sample_h of (Y - f(x)),

the classical difference (model-assisted) estimator, which is also the prediction-powered
estimator when the unlabelled data are the whole population. f(x) is the classifier's label for
the same indicator. Prevalence among disciplinary decisions is a ratio of two such totals:
numerator Y = disciplinary AND type c; denominator Y = disciplinary. Confidence intervals come
from 10,000 bootstrap resamples of the coded sample within periods (seed 20261106); the pool term
is fixed because the pool is enumerated, not sampled.

The script also reports, for comparison, the coded-sample-only weighted estimate (as in
human_reference_estimates.py) and the classifier's prevalence in the pool, the same three
quantities by period for every type (the fraud trend in particular), and Benjamini-Hochberg
q-values across the 13 error-over-time regressions in test2_results.json.

Outputs: outputs/statistics/corrected_estimates.json,
outputs/tables/table39_corrected_prevalence.csv, table40_corrected_by_period.csv.

Usage (from project root):
    .venv-ml/bin/python -m src.analysis.corrected_estimates
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.analysis import score_test2 as s
from src.analysis import validation_analysis as va

sys.path.insert(0, str(s.PROJECT_ROOT / "src" / "preprocessing"))
import build_test2_packet as packet  # noqa: E402

try:
    import _integrity_guard  # noqa: F401  (optional author-side check on figure text; not needed to reproduce)
except ImportError:
    pass

OUT_JSON = va.STATS_DIR / "corrected_estimates.json"
TABLES = Path(os.path.relpath(va.TABLES_DIR))
LABELS = {"PROF": "Professional conduct", "FRAUD": "Dishonesty/fraud",
          "CLIN": "Clinical competence", "BOUND": "Boundary violations",
          "PRESC": "Prescribing/dispensing", "IMPR": "Impairment", "COMM": "Communication"}


def load_pool() -> pd.DataFrame:
    """Every pool decision with the classifier's labels, from the enriched corpus."""
    excluded = packet.labelled_ids()
    rows = []
    with open(va.CORPUS_PATH) as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in excluded or len(r.get("full_text") or "") < 500 or not r.get("date"):
                continue
            disc = bool(r.get("predicted_is_disciplinary"))
            mc = set(r.get("predicted_misconduct_L1") or []) if disc else set()
            rows.append({"id": r["id"], "stratum": packet.stratum(r["date"]), "f_disc": disc,
                         **{f"f_{c}": c in mc for c in s.CATS}})
    return pd.DataFrame(rows)


def load_sample(pool: pd.DataFrame) -> pd.DataFrame:
    d = s.load_author_test2()
    d = d.merge(pool, on=["id", "stratum"], how="left", validate="one_to_one")
    if d["f_disc"].isna().any():
        raise SystemExit("coded decision missing from the pool")
    d["y_disc"] = d["is_disciplinary"]
    for c in s.CATS:
        d[f"y_{c}"] = [c in m for m in d["misconduct_L1"]]
    return d


_CACHE = {}


def pool_stats(pool, h, fcol):
    """(pool size, pool sum of the classifier label) for stratum h, cached."""
    key = (id(pool), h, fcol)
    if key not in _CACHE:
        m = pool["stratum"].values == h
        _CACHE[key] = (int(m.sum()), float(pool[fcol].values[m].sum()))
    return _CACHE[key]


def tuning(samp, ycol, fcol, idx_by_stratum):
    """Power-tuning weight lambda = within-stratum cov(Y, f) / var(f), pool-weighted, clipped to [0, 1]."""
    y, f = samp[ycol].values.astype(float), samp[fcol].values.astype(float)
    cov = var = 0.0
    for h, idx in idx_by_stratum.items():
        n_pool = pool_stats(_POOL[0], h, "f_disc")[0]
        w = n_pool ** 2 / len(idx)
        yc, fc = y[idx] - y[idx].mean(), f[idx] - f[idx].mean()
        cov += w * (yc * fc).mean()
        var += w * (fc * fc).mean()
    return 0.0 if var == 0 else float(np.clip(cov / var, 0.0, 1.0))


def totals(pool, samp, ycol, fcol, idx_by_stratum, lam=1.0):
    """Difference (lam = 1) or power-tuned (lam estimated) total for one indicator."""
    y, f = samp[ycol].values.astype(float), samp[fcol].values.astype(float)
    t = 0.0
    for h, idx in idx_by_stratum.items():
        n_pool, f_sum = pool_stats(pool, h, fcol)
        t += lam * f_sum + n_pool * (y[idx] - lam * f[idx]).mean()
    return t


def ratio_tuning(pool, samp, num, den, fnum, fden, idx_by_stratum, r):
    """One lambda for the ratio, tuned on the linearised variable z = Y_num - R * Y_den (added after
    evaluation, 2026-12-09): the regression estimator of a ratio with a common weight, so numerator
    and denominator are not tuned separately."""
    zy = samp[num].values.astype(float) - r * samp[den].values.astype(float)
    zf = samp[fnum].values.astype(float) - r * samp[fden].values.astype(float)
    cov = var = 0.0
    for h, idx in idx_by_stratum.items():
        w = pool_stats(pool, h, "f_disc")[0] ** 2 / len(idx)
        yc, fc = zy[idx] - zy[idx].mean(), zf[idx] - zf[idx].mean()
        cov += w * (yc * fc).mean()
        var += w * (fc * fc).mean()
    return 0.0 if var == 0 else float(np.clip(cov / var, 0.0, 1.0))


def ht_total(pool, samp, ycol, idx_by_stratum):
    """Coded-sample-only (stratified expansion) total."""
    y = samp[ycol].values.astype(float)
    return sum(pool_stats(pool, h, "f_disc")[0] * y[idx].mean() for h, idx in idx_by_stratum.items())


ESTIMATORS = ["coded_only", "difference", "tuned", "ratio_tuned"]
_POOL = [None]


def ratio_estimates(pool, samp, strata, num, den, rng):
    """Coded-only, difference and power-tuned ratio estimates with within-stratum bootstrap CIs."""
    _POOL[0] = pool
    base = {h: np.where(samp["stratum"].values == h)[0] for h in strata}
    fnum, fden = num.replace("y_", "f_"), den.replace("y_", "f_")

    def three(idx):
        ln, ld = tuning(samp, num, fnum, idx), tuning(samp, den, fden, idx)
        r0 = ht_total(pool, samp, num, idx) / ht_total(pool, samp, den, idx)
        lr = ratio_tuning(pool, samp, num, den, fnum, fden, idx, r0)
        return (r0,
                totals(pool, samp, num, fnum, idx) / totals(pool, samp, den, fden, idx),
                totals(pool, samp, num, fnum, idx, ln) / totals(pool, samp, den, fden, idx, ld),
                totals(pool, samp, num, fnum, idx, lr) / totals(pool, samp, den, fden, idx, lr)), (ln, ld, lr)

    point, lams = three(base)
    boot = []
    for _ in range(s.N_BOOT):
        idx = {h: rng.choice(i, size=len(i), replace=True) for h, i in base.items()}
        boot.append(three(idx)[0])
    boot = np.array(boot)
    out = {}
    for k, name in enumerate(ESTIMATORS):
        lo, hi = np.quantile(boot[:, k], [0.025, 0.975])
        out[name] = {"pct": round(100 * point[k], 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                     "ci_width": round(100 * (hi - lo), 1)}
    out["lambda_num_den"] = [round(lams[0], 3), round(lams[1], 3)]
    out["lambda_ratio"] = round(lams[2], 3)
    bad = lambda e: out[e]["ci_width"] < 1 or out[e]["ci95"][0] < 0 or out[e]["ci95"][1] > 100
    out["unstable"] = any(bad(e) for e in ("difference", "tuned"))
    out["unstable_ratio_tuned"] = bool(bad("ratio_tuned"))
    sub = pool[pool["stratum"].isin(strata)]
    out["classifier_pool_pct"] = round(100 * sub[fnum].sum() / sub["f_disc"].sum(), 1)
    out["boot"] = boot  # dropped before writing
    return out


def main():
    rng = np.random.default_rng(s.SEED)
    pool = load_pool()
    sizes = pool["stratum"].value_counts().to_dict()
    manifest = json.loads(s.MANIFEST.read_text())["pool_size_by_stratum"]
    if sizes != manifest:
        raise SystemExit(f"pool sizes {sizes} differ from the manifest {manifest}")
    samp = load_sample(pool)
    strata = sorted(manifest)

    # Pairing check: corpus-file labels for the 160 must match the scored classifier's predictions.
    p = s.predict(samp, va.load_models())
    mc = s.MC
    agree = {"disc": float((samp["f_disc"].values == p["disc"].astype(bool)).mean())}
    for c in s.CATS:
        pred_c = p["mc"][:, mc.index(c)].astype(bool) & p["disc"].astype(bool)
        agree[c] = float((samp[f"f_{c}"].values == pred_c).mean())

    results = {"added": "2026-12-09; post hoc, not pre-specified",
               "estimators": "coded_only (stratified expansion); difference (lambda = 1, prediction-powered with enumerated pool); tuned (regression / power-tuned, lambda = within-stratum cov/var, clipped to [0, 1], numerator and denominator tuned separately); ratio_tuned (one lambda for the ratio, tuned on the linearised variable Y_num - R*Y_den, added after evaluation); all as ratios of totals; intervals are percentile bootstrap",
               "pool_size_by_stratum": sizes, "n_coded": len(samp), "seed": s.SEED, "n_boot": s.N_BOOT,
               "share_disciplinary": None, "misconduct": {}, "by_period": {}}

    sd = ratio_estimates(pool.assign(f_one=True), samp.assign(y_one=True, f_one=True), strata, "y_disc", "y_one", rng)
    sd.pop("boot")
    sd["classifier_pool_pct"] = round(100 * pool["f_disc"].mean(), 1)
    results["share_disciplinary"] = sd

    for c in s.CATS:
        r = ratio_estimates(pool, samp, strata, f"y_{c}", "y_disc", rng)
        r.pop("boot")
        results["misconduct"][c] = r

    # By period: each stratum alone; plus last-minus-first period difference with bootstrap CI.
    for c in s.CATS:
        per = {}
        boots = {}
        for h in strata:
            r = ratio_estimates(pool, samp, [h], f"y_{c}", "y_disc", rng)
            boots[h] = r.pop("boot")
            per[h] = r
        diff = {}
        for k, name in enumerate(ESTIMATORS):
            d = boots[strata[-1]][:, k] - boots[strata[0]][:, k]
            pt = per[strata[-1]][name]["pct"] - per[strata[0]][name]["pct"]
            lo, hi = np.quantile(100 * d, [0.025, 0.975])
            diff[name] = {"pp": round(pt, 1), "ci95": [round(lo, 1), round(hi, 1)]}
        diff["classifier_pool_pp"] = round(per[strata[-1]]["classifier_pool_pct"]
                                           - per[strata[0]]["classifier_pool_pct"], 1)
        results["by_period"][c] = {"periods": per, "last_minus_first": diff}

    # Multiplicity across the error-over-time regressions already reported (test2_results.json).
    ts = json.loads(s.OUT_JSON.read_text())["temporal_stability"]
    tests = [(c, t, v["p_value"]) for c, d in ts.items() for t, v in d.items()
             if isinstance(v, dict) and v.get("p_value") is not None]
    q = multipletests([p for _, _, p in tests], method="fdr_bh")[1]
    results["error_over_time_multiplicity"] = {
        "n_tests": len(tests), "n_p_below_0.05": int(sum(p < 0.05 for _, _, p in tests)),
        "tests": [{"type": c, "error": t, "p": p, "q_bh": round(float(qq), 3)}
                  for (c, t, p), qq in zip(tests, q)]}
    results["label_pairing_check"] = agree
    OUT_JSON.write_text(json.dumps(results, indent=2, default=float))

    fmt = lambda v: f"{v['pct']:.1f} ({v['ci95'][0]:.1f}-{v['ci95'][1]:.1f})"
    order = sorted(s.CATS, key=lambda c: -results["misconduct"][c]["coded_only"]["pct"])
    t39 = []
    for c in order:
        m = results["misconduct"][c]
        t39.append({"Misconduct type": LABELS[c],
                    "Coded sample only, % (95% CI)": fmt(m["coded_only"]),
                    "Difference estimator, % (95% CI)": fmt(m["difference"]),
                    "Power-tuned, % (95% CI)": fmt(m["tuned"]),
                    "Ratio-tuned, % (95% CI)": fmt(m["ratio_tuned"]),
                    "CI width ratio, tuned / coded only": round(m["tuned"]["ci_width"] / m["coded_only"]["ci_width"], 2),
                    "CI width ratio, ratio-tuned / coded only": round(m["ratio_tuned"]["ci_width"] / m["coded_only"]["ci_width"], 2),
                    "Lambda (numerator)": m["lambda_num_den"][0],
                    "Lambda (ratio)": m["lambda_ratio"],
                    "Classifier, pool %": m["classifier_pool_pct"]})
    pd.DataFrame(t39).to_csv(TABLES / "table39_corrected_prevalence.csv", index=False)
    t40 = []
    for c in order:
        b = results["by_period"][c]
        for h in strata:
            p = b["periods"][h]
            t40.append({"Misconduct type": LABELS[c], "Period": h, "Coded only, %": fmt(p["coded_only"]),
                        "Difference, %": fmt(p["difference"]), "Power-tuned, %": fmt(p["tuned"]),
                        "Ratio-tuned, %": fmt(p["ratio_tuned"]),
                        "Classifier, %": p["classifier_pool_pct"],
                        "Corrected interval unstable": "yes" if p["unstable"] else ""})
        lm = b["last_minus_first"]
        pp = lambda e: f"{lm[e]['pp']:.1f} ({lm[e]['ci95'][0]:.1f} to {lm[e]['ci95'][1]:.1f})"
        t40.append({"Misconduct type": LABELS[c], "Period": "2020-2026 minus 1999-2009 (pp)",
                    "Coded only, %": pp("coded_only"), "Difference, %": pp("difference"),
                    "Power-tuned, %": pp("tuned"), "Ratio-tuned, %": pp("ratio_tuned"),
                    "Classifier, %": lm["classifier_pool_pp"],
                    "Corrected interval unstable": "yes" if any(b["periods"][h]["unstable"] for h in (strata[0], strata[-1])) else ""})
    pd.DataFrame(t40).to_csv(TABLES / "table40_corrected_by_period.csv", index=False)

    print(json.dumps({k: results[k] for k in ("pool_size_by_stratum", "share_disciplinary", "label_pairing_check")}, indent=1))
    print(pd.DataFrame(t39).to_string(index=False))
    print(pd.DataFrame(t40).to_string(index=False))
    print(json.dumps(results["error_over_time_multiplicity"], indent=1))


if __name__ == "__main__":
    main()
