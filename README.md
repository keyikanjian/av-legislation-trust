# Replication Code — Autonomous Driving Legislation & Public Trust

Statistical analysis code for the study examining how different legislative
framing styles (safety-oriented, technology-oriented, commerce-oriented)
affect public trust in autonomous driving via risk perception.

## Data

The dataset (`data/av_legislation_data.xlsx`, Sheet2) is not included in this
repository to protect participant privacy. N = 2,683 across four experimental
conditions.

## Scripts

Run in the following order:

| File | Description |
|---|---|
| `load_data.py` | Data loading, variable coding, composite scoring |
| `01_descriptive.py` | Descriptive statistics and group balance tests |
| `02_reliability.py` | Cronbach's alpha and CITC for all multi-item scales |
| `03_ancova.py` | ANCOVA main effects with Tukey HSD post-hoc |
| `03b_simple_mediation.py` | Simple mediation (X → risk perception → trust) via Bootstrap |
| `04_moderated_mediation.py` | Moderated mediation via Bootstrap (5,000 iterations) |
| `generate_report.py` | Generate `Analysis_Report.docx` (main report) and `Appendix.docx` |

## Output

- `results/` — CSV files for all analyses
- `figures/` — PNG plots
- `../自动驾驶数据分析（论文）/Analysis_Report.docx` — Main statistical report
- `../自动驾驶数据分析（论文）/Appendix.docx` — Appendix (reliability item details, b-path tables)

## Dependencies

```
pandas numpy scipy statsmodels matplotlib openpyxl python-docx
```

## Variable Notes

- `condition`: 1 = Safety-oriented, 2 = Tech-oriented, 3 = Commerce-oriented, 4 = Control
- `trust`: single-item post-test outcome (1–5)
- `rp1` is reverse-coded prior to risk perception composite scoring
- Moderators (`reg_trust`, `digital_literacy`) are mean-centered in scripts 04 and generate_report
