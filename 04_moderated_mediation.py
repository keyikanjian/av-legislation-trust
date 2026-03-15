# -*- coding: utf-8 -*-
# 有调节的中介分析（Moderated Mediation）
# 模型：立法条件(X) × 调节变量(W) → 风险感知(M) → 信任(Y)
# 调节发生在a路径（X×W影响M），b路径不加调节
# 用Bootstrap（5000次）估计条件间接效应在W三个水平下的置信区间

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_df

ROOT = Path(__file__).parent
df = load_df()

df["cond_safety"]   = (df["condition"] == 1).astype(int)
df["cond_tech"]     = (df["condition"] == 2).astype(int)
df["cond_commerce"] = (df["condition"] == 3).astype(int)

# 调节变量均值中心化，减少多重共线性
for col in ["reg_trust", "digital_literacy"]:
    df[f"{col}_c"] = df[col] - df[col].mean()

COVARIATES = ["traffic_attention", "gender", "age", "education", "residence", "driving_exp"]

CONDITIONS = {
    "Safety-oriented":    "cond_safety",
    "Tech-oriented":      "cond_tech",
    "Commerce-oriented":  "cond_commerce",
}
MODERATORS = {
    "Regulatory Trust": "reg_trust_c",
    "Digital Literacy":  "digital_literacy_c",
}


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def bootstrap_modmed(df_sub, x_col, w_col, n_boot=5000, seed=42):
    """
    有调节的中介：
      a路径模型：M ~ X + W + X*W + covariates
        - a1: X主效应，a2: W主效应，a3: X*W交互（调节效应核心）
      b路径模型：Y ~ M + X + W + covariates
        - b1: M对Y，c': X对Y直接效应

    条件间接效应 IE(W) = (a1 + a3*W) * b1
    在W的三个水平（-1SD, Mean, +1SD）处计算
    """
    rng = np.random.default_rng(seed)
    sub = df_sub.dropna(
        subset=[x_col, w_col, "risk_perception", "trust"] + COVARIATES
    ).reset_index(drop=True)
    n = len(sub)

    x = sub[x_col].values.astype(float)
    w = sub[w_col].values.astype(float)
    m = sub["risk_perception"].values.astype(float)
    y = sub["trust"].values.astype(float)
    C = sub[COVARIATES].values.astype(float)

    # a路径：含交互项
    Xm = np.column_stack([np.ones(n), x, w, x * w, C])
    # b路径：不含交互项，W只作控制变量
    Xy = np.column_stack([np.ones(n), m, x, w, C])

    # W的三个水平
    w_levels = {"W = -1SD": -w.std(), "W = Mean": 0.0, "W = +1SD": w.std()}

    def indirect(cm, cy, wval):
        # IE(W) = (a1 + a3*W) * b1
        return (cm[1] + cm[3] * wval) * cy[1]

    cm_obs = ols(Xm, m)
    cy_obs = ols(Xy, y)
    obs = {k: indirect(cm_obs, cy_obs, v) for k, v in w_levels.items()}

    # Bootstrap
    boot = {k: np.empty(n_boot) for k in w_levels}
    idx_all = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        idx = idx_all[i]
        cm = ols(Xm[idx], m[idx])
        cy = ols(Xy[idx], y[idx])
        for k, v in w_levels.items():
            boot[k][i] = indirect(cm, cy, v)

    ci = {}
    for k in w_levels:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        ci[k] = (lo, hi, boot[k].std())

    return obs, ci, cm_obs, cy_obs


results = []
for mod_label, w_col in MODERATORS.items():
    print(f"\n调节变量：{mod_label}")
    for cond_label, x_col in CONDITIONS.items():
        sub = df[(df["condition"] == 4) | (df[x_col] == 1)].copy()
        obs, ci, cm, cy = bootstrap_modmed(sub, x_col, w_col)

        print(f"  [{cond_label}]  a3(交互项)={cm[3]:.4f}  b1(风险感知→信任)={cy[1]:.4f}")
        for wlev, ie in obs.items():
            lo, hi, se = ci[wlev]
            sig = "显著" if (lo > 0 or hi < 0) else "不显著"
            print(f"    {wlev:<12}  IE={ie:.4f}  95%CI=[{lo:.4f}, {hi:.4f}]  {sig}")
            results.append({
                "Moderator":       mod_label,
                "Condition":       cond_label,
                "W_Level":         wlev,
                "Indirect_Effect": round(ie, 4),
                "Boot_SE":         round(se, 4),
                "CI_Lower":        round(lo, 4),
                "CI_Upper":        round(hi, 4),
                "Significant":     "Yes" if (lo > 0 or hi < 0) else "No",
            })

res_df = pd.DataFrame(results)
res_df.to_csv(ROOT / "results" / "04_modmed_results.csv", index=False, encoding="utf-8-sig")

# ── 条件间接效应图 ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = {
    "Safety-oriented":   "#4C72B0",
    "Tech-oriented":     "#DD8452",
    "Commerce-oriented": "#55A868",
}
W_ORDER = ["W = -1SD", "W = Mean", "W = +1SD"]
x_pos = np.arange(len(W_ORDER))

for ax, mod_label in zip(axes, MODERATORS):
    sub = res_df[res_df["Moderator"] == mod_label]
    for i, cond_label in enumerate(CONDITIONS):
        cs   = sub[sub["Condition"] == cond_label].set_index("W_Level")
        ies  = [cs.loc[w, "Indirect_Effect"] for w in W_ORDER]
        los  = [cs.loc[w, "CI_Lower"] for w in W_ORDER]
        his  = [cs.loc[w, "CI_Upper"] for w in W_ORDER]
        yerr = np.array([[ie - lo, hi - ie] for ie, lo, hi in zip(ies, los, his)]).T
        ax.errorbar(x_pos + (i - 1) * 0.12, ies, yerr=yerr,
                    fmt="-o", color=colors[cond_label], label=cond_label,
                    capsize=4, linewidth=1.8, markersize=7)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(W_ORDER, fontsize=10)
    ax.set_xlabel(f"Level of {mod_label}", fontsize=11)
    ax.set_ylabel("Conditional Indirect Effect (95% CI)", fontsize=10)
    ax.set_title(f"Moderator: {mod_label}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

plt.suptitle(
    "Conditional Indirect Effects on Trust via Risk Perception\n(Bootstrap 95% CI)",
    fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "04_indirect_plot.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n已保存：results/04_modmed_results.csv, figures/04_indirect_plot.png")
