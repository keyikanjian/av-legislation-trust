# -*- coding: utf-8 -*-
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "av_legislation_data.xlsx"

# 问卷原始列顺序（Sheet2，从第3行开始，跳过前两行表头）
# 0: 作答时长, 1: 实验条件, 2-6: 人口学变量, 7-22: 量表题项, 23: 信任（DV）
COLUMN_MAP = {
    0: "response_time",
    1: "condition",
    2: "gender",
    3: "age",
    4: "education",
    5: "residence",
    6: "driving_exp",
    7: "ta1", 8: "ta2", 9: "ta3", 10: "ta4",       # 交通注意力
    11: "dl1", 12: "dl2", 13: "dl3", 14: "dl4",     # 数字素养
    15: "rt1", 16: "rt2", 17: "rt3", 18: "rt4",     # 监管信任（前测）
    19: "rp1", 20: "rp2", 21: "rp3", 22: "rp4",     # 风险感知（后测）
    23: "trust",                                      # 因变量，单题
}

CONDITION_LABELS = {
    1: "Safety-oriented",
    2: "Tech-oriented",
    3: "Commerce-oriented",
    4: "Control",
}

# 各潜变量对应的题项
LATENT_VARS = {
    "traffic_attention": ["ta1", "ta2", "ta3", "ta4"],
    "digital_literacy":  ["dl1", "dl2", "dl3", "dl4"],
    "reg_trust":         ["rt1", "rt2", "rt3", "rt4"],
    "risk_perception":   ["rp1", "rp2", "rp3", "rp4"],  # rp1反向编码见下
}


def load_df():
    raw = pd.read_excel(DATA_PATH, sheet_name="Sheet2", header=None, skiprows=2)
    df = raw.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())].copy()

    # rp1是反向题（"自动驾驶完全不危险"之类的表述），需要先反向再合成均值
    # 5点量表，反向公式：6 - 原始分
    df["rp1"] = 6 - df["rp1"]

    for var_name, items in LATENT_VARS.items():
        df[var_name] = df[items].mean(axis=1)

    df["condition"] = df["condition"].astype(int)
    df["condition_label"] = df["condition"].map(CONDITION_LABELS)
    return df
