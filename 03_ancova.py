# -*- coding: utf-8 -*-
# ANCOVA：检验三种立法条件对信任的主效应
# 用虚拟变量（对照组=0），控制8个协变量
# 另外跑一下Tukey HSD看组间差异

import sys
import warnings
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_df

import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).parent
df = load_df()

# 生成虚拟变量，对照组(condition=4)为参照
df["cond_safety"]   = (df["condition"] == 1).astype(int)
df["cond_tech"]     = (df["condition"] == 2).astype(int)
df["cond_commerce"] = (df["condition"] == 3).astype(int)

# 全样本ANCOVA（三个实验组+对照组，n=2683）
formula = (
    "trust ~ cond_safety + cond_tech + cond_commerce"
    " + traffic_attention + digital_literacy + reg_trust"
    " + gender + age + education + residence + driving_exp"
)
model = smf.ols(formula, data=df).fit()
anova_table = anova_lm(model, typ=3)

print(f"R²={model.rsquared:.4f}  adj-R²={model.rsquared_adj:.4f}"
      f"  F({model.df_model:.0f},{model.df_resid:.0f})={model.fvalue:.3f}"
      f"  p={model.f_pvalue:.4e}\n")
print(anova_table[["df", "sum_sq", "F", "PR(>F)"]].round(4).to_string())

anova_table["sig"] = anova_table["PR(>F)"].apply(
    lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
)
anova_table.to_csv(ROOT / "results" / "03_ancova_main.csv", encoding="utf-8-sig")

# 各条件相对对照组的回归系数
print("\n各立法条件 vs 对照组：")
for term, label in [("cond_safety", "Safety"), ("cond_tech", "Tech"), ("cond_commerce", "Commerce")]:
    b  = model.params[term]
    se = model.bse[term]
    t  = model.tvalues[term]
    p  = model.pvalues[term]
    ci = model.conf_int().loc[term]
    print(f"  {label:<12} B={b:.3f} SE={se:.3f} t={t:.3f} p={p:.4f} 95%CI=[{ci[0]:.3f}, {ci[1]:.3f}]")

# Tukey HSD事后检验（四组两两比较）
tukey = pairwise_tukeyhsd(df["trust"], df["condition_label"])
tukey_df = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])
print("\nTukey HSD（四组两两）：")
print(tukey_df.to_string(index=False))
tukey_df.to_csv(ROOT / "results" / "03_ancova_posthoc.csv", index=False, encoding="utf-8-sig")

# ── 各组均值图 ─────────────────────────────────────────────────
group_stats = df.groupby("condition_label")["trust"].agg(
    mean="mean", se=lambda x: x.sem()).reset_index()
group_stats["ci95"] = group_stats["se"] * 1.96

order = ["Safety-oriented", "Tech-oriented", "Commerce-oriented", "Control"]
group_stats["condition_label"] = pd.Categorical(
    group_stats["condition_label"], categories=order, ordered=True)
group_stats = group_stats.sort_values("condition_label")

colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(group_stats["condition_label"], group_stats["mean"],
       yerr=group_stats["ci95"], color=colors, alpha=0.85,
       capsize=5, width=0.55, error_kw={"elinewidth": 1.5})
ax.set_ylim(2.8, 4.0)
ax.set_xlabel("Legislative Condition", fontsize=12)
ax.set_ylabel("Mean Trust (±95% CI)", fontsize=12)
ax.set_title("Mean Trust across Legislative Conditions", fontsize=13)
for i, (_, row) in enumerate(group_stats.iterrows()):
    ax.text(i, row["mean"] + row["ci95"] + 0.03,
            f"{row['mean']:.3f}", ha="center", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "03_group_means.png", dpi=150)
plt.close()

print("\n已保存：results/03_ancova_main.csv, results/03_ancova_posthoc.csv, figures/03_group_means.png")
