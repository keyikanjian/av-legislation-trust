# -*- coding: utf-8 -*-
# 描述统计 + 组间均衡性检验
# 先看看数据基本情况，顺便做一下随机分配的检验

import sys
import pandas as pd
from scipy import stats
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_df, CONDITION_LABELS

ROOT = Path(__file__).parent
df = load_df()

# 看一下各组人数对不对
print("各实验条件人数：")
print(df.groupby("condition_label").size().to_string())
print(f"总计 N = {len(df)}\n")

# 主要变量描述统计
main_vars = {
    "Traffic Attention":  "traffic_attention",
    "Digital Literacy":   "digital_literacy",
    "Regulatory Trust":   "reg_trust",
    "Risk Perception":    "risk_perception",
    "Trust (DV)":         "trust",
}

rows = []
for label, col in main_vars.items():
    s = df[col]
    rows.append({
        "Variable": label,
        "N":        int(s.notna().sum()),
        "Mean":     round(s.mean(), 3),
        "SD":       round(s.std(), 3),
        "Min":      round(s.min(), 3),
        "Max":      round(s.max(), 3),
        "Skewness": round(stats.skew(s.dropna()), 3),
        "Kurtosis": round(stats.kurtosis(s.dropna()), 3),
    })

desc_df = pd.DataFrame(rows)
print("描述统计：")
print(desc_df.to_string(index=False))
desc_df.to_csv(ROOT / "results" / "01_descriptive_stats.csv", index=False, encoding="utf-8-sig")

# ── 组间均衡性检验 ──────────────────────────────────────────────
# 连续变量用单因素ANOVA，类别变量用卡方
# 主要是确认随机分配没问题
print("\n均衡性检验：")

anova_vars = {
    "Age":              "age",
    "Driving Experience": "driving_exp",
    "Traffic Attention":  "traffic_attention",
    "Digital Literacy":   "digital_literacy",
    "Regulatory Trust":   "reg_trust",
}
balance_rows = []

print("\n连续变量 ANOVA：")
for label, col in anova_vars.items():
    groups = [g[col].dropna().values for _, g in df.groupby("condition")]
    F, p = stats.f_oneway(*groups)
    note = "sig" if p < 0.05 else "ns"
    print(f"  {label:<22} F={F:.3f}  p={p:.3f}  {note}")
    balance_rows.append({
        "Variable": label, "Test": "ANOVA",
        "Statistic": round(F, 3), "p": round(p, 3), "Result": note
    })

chi2_vars = {"Gender": "gender", "Education": "education", "Residence": "residence"}
print("\n类别变量 卡方检验：")
for label, col in chi2_vars.items():
    ct = pd.crosstab(df["condition"], df[col])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    note = "sig" if p < 0.05 else "ns"
    print(f"  {label:<22} chi2={chi2:.3f}  df={dof}  p={p:.3f}  {note}")
    balance_rows.append({
        "Variable": label, "Test": "Chi-square",
        "Statistic": round(chi2, 3), "p": round(p, 3), "Result": note
    })

pd.DataFrame(balance_rows).to_csv(
    ROOT / "results" / "01_balance_test.csv", index=False, encoding="utf-8-sig")
print("\n已保存：results/01_descriptive_stats.csv, results/01_balance_test.csv")
