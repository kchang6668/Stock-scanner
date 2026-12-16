"""
Does a tree model (gradient boosting) that can learn combinations beat the current odds model,
with and without the growth and sector inputs?

Reuses the data building of growth_sector_research.py (prices, SEC growth, sectors, real trades),
then compares on the held-out last 3 years:
  A. current logistic odds model
  B. gradient boosting, current inputs
  C. gradient boosting, current inputs + growth + sector
  D. gradient boosting trained directly on real TREND / COIL trade results (R), no odds in between
by accuracy (AUC) and by how well each sorts real held-out trades into thirds.

    python research/tree_model_research.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
src = (HERE / "growth_sector_research.py").read_text()
src = src.split("\nGROUPS = {")[0]          # data, features, trades and stat(); not the printouts
# keep every model input of each trade, not only the new ones
src = src.replace("**d2.loc[sig, EXTRA].to_dict()", "**d2.loc[sig, bm.FEATURES + EXTRA].to_dict()")
sys.argv = [str(HERE / "growth_sector_research.py")]
exec(compile(src, "growth_sector_research.py", "exec"))  # noqa: S102 - our own script

BASE = list(bm.FEATURES)  # noqa: F821
ALL = BASE + EXTRA  # noqa: F821


def gbm(cls=HistGradientBoostingClassifier, **kw):
    return cls(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
               l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
               n_iter_no_change=30, random_state=0, **kw)


# ------------------------------------------------------------------ candidate data set
log("building candidate data ...")  # noqa: F821
parts = []
for sym, d in dfs.items():  # noqa: F821
    d = bm.add_labels(d)  # noqa: F821
    sel = d[d["cand"] & d["y_fill"].notna()]
    if len(sel):
        x = sel[ALL + ["y_fill", "y_win", "y_r"]].copy()
        x["sym"] = sym
        parts.append(x)
ds = pd.concat(parts)
ds.index.name = "date"
ds = ds.reset_index().sort_values("date").reset_index(drop=True)
tr_m = ds["date"] < split  # noqa: F821
train, test = ds[tr_m].reset_index(drop=True), ds[~tr_m].reset_index(drop=True)
near = (test["f_dist"] <= NEAR).to_numpy()  # noqa: F821
log(f"{len(train):,} training / {len(test):,} held-out candidate days")  # noqa: F821

preds = {}
# A. current logistic model (NaN-free inputs)
bm.FEATURES = BASE  # noqa: F821
m = bm.fit(train)  # noqa: F821
p = bm.predict(m, test)  # noqa: F821
preds["A logistic, current"] = (p["p_fill"].to_numpy(), p["p_win"].to_numpy())

# B / C. gradient boosting
for name, feats in (("B trees, current", BASE), ("C trees, + growth + sector", ALL)):
    f = gbm().fit(train[feats], train["y_fill"].astype(int))
    w_rows = train[(train["y_fill"] == 1) & train["y_win"].notna()]
    w = gbm().fit(w_rows[feats], w_rows["y_win"].astype(int))
    preds[name] = (f.predict_proba(test[feats])[:, 1], w.predict_proba(test[feats])[:, 1])
    log(f"{name}: {f.n_iter_} / {w.n_iter_} trees")  # noqa: F821


def aucs(mask, pf, pw):
    t = test[mask]
    filled = (t["y_fill"] == 1).to_numpy()
    return (bm._auc(t["y_fill"], pf[mask]),  # noqa: F821
            bm._auc(t["y_win"].to_numpy()[filled], pw[mask][filled]))  # noqa: F821


allm = np.ones(len(test), bool)
print(f"\nAccuracy on the held-out years (AUC; 0.5 = coin flip). Breakout / +2R")
print(f"  {'model':<28}{'0-15% under high':>20}{'0-8%':>20}{'8-15%':>20}")
for name, (pf, pw) in preds.items():
    cells = "".join(f"{'%.3f / %.3f' % aucs(mk, pf, pw):>20}" for mk in (allm, near, ~near))
    print(f"  {name:<28}{cells}")

# ------------------------------------------------------------------ real trades
ho = tr[tr["held_out"] & tr["cand"]].copy()  # noqa: F821
key = test[["sym", "date"]].rename(columns={"date": "sig"}).copy()
for name, (pf, pw) in preds.items():
    key[f"pf|{name}"] = pf
    key[f"pw|{name}"] = pw
    key[f"ev|{name}"] = pf * (pw * bm.BO_TARGET_R - (1 - pw))  # noqa: F821
ho = ho.merge(key, on=["sym", "sig"], how="left")


def thirds(k, col):
    grp = pd.qcut(k[col].rank(method="first"), 3, labels=["low", "mid", "high"])
    return " | ".join(f"{n}: {stat(g)}" for n, g in k.groupby(grp, observed=True))  # noqa: F821


print("\nReal held-out trades split into thirds by each model's score")
for kind, band, lab in (("trend", (0, NEAR), "TREND 0-8% under the high"),  # noqa: F821
                        ("trend", (NEAR, WIDE), "TREND 8-15% under the high"),  # noqa: F821
                        ("coil", (0, WIDE), "COIL")):  # noqa: F821
    k = ho[(ho["kind"] == kind) & (ho["dist"] > band[0]) & (ho["dist"] <= band[1])]
    print(f"\n===== {lab}: {stat(k)}")  # noqa: F821
    for name in preds:
        for col, cl in (("pf", "breakout odds"), ("pw", "+2R odds"), ("ev", "expected value")):
            print(f"  {name:<28} by {cl:<15} {thirds(k, f'{col}|{name}')}")

# ------------------------------------------------------------------ D. learn trade results directly
print("\nD. Trees trained on real trade results before the holdout (all trades, not only candidates)")
for kind in ("trend", "coil"):
    k = tr[tr["kind"] == kind].copy()  # noqa: F821
    tr_k, te_k = k[~k["held_out"]], k[k["held_out"]].copy()
    for name, feats in (("current inputs", BASE), ("+ growth + sector", ALL)):
        reg = gbm(HistGradientBoostingRegressor, loss="squared_error")
        reg.fit(tr_k[feats], tr_k["r"].clip(-1.5, 6))
        te_k["pred"] = reg.predict(te_k[feats])
        print(f"  {kind.upper():<6} {name:<18} trained on {len(tr_k):,}, tested on {len(te_k):,}")
        print(f"     {thirds(te_k, 'pred')}")
        top = te_k[te_k["pred"] >= te_k["pred"].quantile(0.9)]
        print(f"     top 10%: {stat(top)}")  # noqa: F821

log("done")  # noqa: F821
