# -*- coding: utf-8 -*-
# 简单中介分析：立法条件 → 风险感知 → 信任
# 用Bootstrap（5000次）估计间接效应置信区间
# 每个立法条件单独和对照组合并跑，不是全部4组一起

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_df

ROOT = Path(__file__).parent
df = load_df()

df["cond_safety"]   = (df["condition"] == 1).astype(int)
df["cond_tech"]     = (df["condition"] == 2).astype(int)
df["cond_commerce"] = (df["condition"] == 3).astype(int)

# 控制变量（不包含reg_trust，因为它是前测调节变量，放进中介模型会污染a路径）
COVARIATES = ["traffic_attention", "gender", "age", "education", "residence", "driving_exp"]

CONDITIONS = {
    "Safety-oriented":   "cond_safety",
    "Tech-oriented":     "cond_tech",
    "Commerce-oriented": "cond_commerce",
}


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def bootstrap_mediation(df_sub, x_col, n_boot=5000, seed=42):
    """
    简单中介模型：
      a路径: X → M (risk_perception)
      b路径: M → Y (trust)，同时控制X（估计直接效应c'）
    间接效应 IE = a * b，用percentile bootstrap估CI
    """
    rng = np.random.default_rng(seed)
    sub = df_sub.dropna(
        subset=[x_col, "risk_perception", "trust"] + COVARIATES
    ).reset_index(drop=True)
    n = len(sub)

    x    = sub[x_col].values.astype(float)
    m    = sub["risk_perception"].values.astype(float)
    y    = sub["trust"].values.astype(float)
    C    = sub[COVARIATES].values.astype(float)
    ones = np.ones(n)

    Xm = np.column_stack([ones, x, C])    # a路径设计矩阵
    Xy = np.column_stack([ones, m, x, C]) # b路径设计矩阵（含c'）

    cm = ols(Xm, m)
    cy = ols(Xy, y)
    a, b, cp = cm[1], cy[1], cy[2]
    ie_obs = a * b

    # Bootstrap
    boot_ie = np.empty(n_boot)
    idx_all = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        idx = idx_all[i]
        bm = ols(Xm[idx], m[idx])
        by = ols(Xy[idx], y[idx])
        boot_ie[i] = bm[1] * by[1]

    lo, hi = np.percentile(boot_ie, [2.5, 97.5])

    # 顺便算一下各路径系数的SE和p值，用于报告
    def ols_stats(X, y, coef):
        n, k = X.shape
        resid = y - X @ coef
        s2 = (resid @ resid) / (n - k)
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
        from scipy.stats import t as tdist
        return se, 2 * tdist.sf(np.abs(coef / se), df=n - k)

    se_m, p_m = ols_stats(Xm, m, cm)
    se_y, p_y = ols_stats(Xy, y, cy)

    return {
        "a": cm[1], "a_se": se_m[1], "a_p": p_m[1],
        "b": cy[1], "b_se": se_y[1], "b_p": p_y[1],
        "cp": cy[2], "cp_se": se_y[2], "cp_p": p_y[2],
        "IE": ie_obs, "IE_lo": lo, "IE_hi": hi,
        "IE_sig": "Yes" if (lo > 0 or hi < 0) else "No",
        "Boot_SE": boot_ie.std(),
        "n": n,
    }


rows = []
print("简单中介（X → 风险感知 → 信任）：\n")
for cond_label, x_col in CONDITIONS.items():
    # 只取该条件+对照组合并
    sub = df[(df["condition"] == 4) | (df[x_col] == 1)].copy()
    res = bootstrap_mediation(sub, x_col)

    def sig(p):
        return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))

    print(f"[{cond_label}]  n={res['n']}")
    print(f"  a路径: B={res['a']:.4f} SE={res['a_se']:.4f} p={res['a_p']:.4f}{sig(res['a_p'])}")
    print(f"  b路径: B={res['b']:.4f} SE={res['b_se']:.4f} p={res['b_p']:.4f}{sig(res['b_p'])}")
    print(f"  直接效应c': B={res['cp']:.4f} SE={res['cp_se']:.4f} p={res['cp_p']:.4f}{sig(res['cp_p'])}")
    print(f"  间接效应IE={res['IE']:.4f}  Boot SE={res['Boot_SE']:.4f}  "
          f"95%CI=[{res['IE_lo']:.4f}, {res['IE_hi']:.4f}]  显著={res['IE_sig']}\n")

    rows.append({
        "Condition": cond_label, "n": res["n"],
        "a (X->M)":    f"{res['a']:.4f}{sig(res['a_p'])}",
        "a_SE":        f"({res['a_se']:.4f})",
        "b (M->Y)":    f"{res['b']:.4f}{sig(res['b_p'])}",
        "b_SE":        f"({res['b_se']:.4f})",
        "c' (direct)": f"{res['cp']:.4f}{sig(res['cp_p'])}",
        "cp_SE":       f"({res['cp_se']:.4f})",
        "Indirect Effect": round(res["IE"], 4),
        "Boot_SE":     round(res["Boot_SE"], 4),
        "95%CI_Lo":    round(res["IE_lo"], 4),
        "95%CI_Hi":    round(res["IE_hi"], 4),
        "Significant": res["IE_sig"],
    })

pd.DataFrame(rows).to_csv(
    ROOT / "results" / "03b_simple_mediation.csv", index=False, encoding="utf-8-sig")
print("已保存：results/03b_simple_mediation.csv")
