# -*- coding: utf-8 -*-
# 信度分析：Cronbach's α + CITC
# trust是单题DV，不做信度

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from load_data import load_df, LATENT_VARS

ROOT = Path(__file__).parent
df = load_df()


def cronbach_alpha(data):
    # 标准公式：α = k/(k-1) * (1 - Σvar_i / var_total)
    k = data.shape[1]
    return (k / (k - 1)) * (1 - data.var(axis=0, ddof=1).sum() / data.sum(axis=1).var(ddof=1))


scales = {
    "Traffic Attention": "traffic_attention",
    "Digital Literacy":  "digital_literacy",
    "Regulatory Trust":  "reg_trust",
    "Risk Perception":   "risk_perception",  # rp1已在load_data里反向编码
}

all_rows = []
for label, key in scales.items():
    items = LATENT_VARS[key]
    data = df[items].dropna()
    alpha = cronbach_alpha(data)

    rows = []
    for item in items:
        # CITC：该题与其他题之和的相关（不包括自身）
        rest = data.drop(columns=[item]).sum(axis=1)
        citc = data[item].corr(rest)
        alpha_drop = cronbach_alpha(data.drop(columns=[item]))
        rows.append({
            "Scale": label, "Item": item,
            "Mean": round(data[item].mean(), 3),
            "SD":   round(data[item].std(), 3),
            "CITC": round(citc, 3),
            "Alpha_if_deleted": round(alpha_drop, 3),
            "Scale_Alpha":      round(alpha, 3),
        })

    print(f"{label}  α = {alpha:.3f}")
    for r in rows:
        print(f"  {r['Item']}  mean={r['Mean']}  CITC={r['CITC']}  α_drop={r['Alpha_if_deleted']}")
    all_rows.extend(rows)

# 数字素养α偏低（0.598），但CITC都>0.3，暂时保留
print(f"\nTrust (DV 单题): mean={df['trust'].mean():.3f}  SD={df['trust'].std():.3f}")

pd.DataFrame(all_rows).to_csv(
    ROOT / "results" / "02_reliability.csv", index=False, encoding="utf-8-sig")
print("\n已保存：results/02_reliability.csv")
