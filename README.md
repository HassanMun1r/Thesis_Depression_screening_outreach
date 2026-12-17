# Depression Screening Outreach Before and After COVID-19

Code and results for my MSc dissertation at International Business School. The project asks how well a U.S. health insurer could order its first round of depression screening invitations with the data it already holds, how much a few survey answers would add, and whether a model trained in 2015–2016 still works after the pandemic. It uses public NHANES data on 15,431 insured adults aged 20 or older.

## Contents

| File or folder | What it is |
|---|---|
| `Outreach_analysis_concise.ipynb` | The full analysis, saved with all outputs |
| `report_tables.py` | Builds Tables I to XVI of the report from the CSV files the notebook writes |
| `requirements.txt` | Exact package versions |
| `outreach_results/tables/` | Result files written by the notebook |
| `outreach_results/report_tables/` | The report tables as CSV files |
| `outreach_results/figures/` | Figures 1 to 5 of the report |
| `Depression_screening_outreach_thesis_FINAL.docx` / `.pdf` | The dissertation |

Three participant-level files (the cohort, the predictions and the fold assignment) are not stored here. The notebook creates them again when it runs.

## How to run the analysis

### 1. Install the packages

The results were produced with Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Please keep the pinned versions. From scikit-learn 1.8 onward, `StratifiedGroupKFold` places the sampling units in different tuning folds for the same seed, so other settings are selected (for example C = 0.05 instead of 0.25 for the insurer logistic model). The conclusions stay the same, but the numbers no longer match the report.

### 2. Download the NHANES files

The analysis needs seven files for each of the three periods: DEMO, HIQ, HUQ, SLQ, DIQ, BPQ and DPQ. These commands save all 21 files (about 32 MB) in the folders the notebook expects:

```bash
base=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
mkdir -p nhanes_data/2015-2016 nhanes_data/2017-March-2020 nhanes_data/2021-2023
for m in DEMO HIQ HUQ SLQ DIQ BPQ DPQ; do
  curl -f -o "nhanes_data/2015-2016/${m}_I.xpt" "$base/2015/DataFiles/${m}_I.xpt"
  curl -f -o "nhanes_data/2017-March-2020/P_${m}.xpt" "$base/2017/DataFiles/P_${m}.xpt"
  curl -f -o "nhanes_data/2021-2023/${m}_L.xpt" "$base/2021/DataFiles/${m}_L.xpt"
done
```

The codebook for each file is listed in `outreach_results/tables/sources.csv`.

### 3. Run the notebook

Two environment variables set the folders:

| Variable | Meaning | Default |
|---|---|---|
| `NHANES_DATA` | Folder with the NHANES files | `~/Documents/nhanes_data` |
| `NHANES_OUTREACH_OUTPUT` | Folder for the results | `outreach_results` |

```bash
export NHANES_DATA="$PWD/nhanes_data"
jupyter nbconvert --to notebook --execute --inplace Outreach_analysis_concise.ipynb
```

The notebook can also be opened and run in Jupyter or VS Code. Its last cell builds the report tables. To build them again without running the analysis (this needs the participant-level files from a full run):

```bash
python report_tables.py
```

## Where each result comes from

| Report | Notebook section |
|---|---|
| Table I | Cohort selection |
| Table II | Predictors and missing data |
| Tables III and IV, Figure 1 | Cohort selection, Weighted prevalence |
| Tables V and XIII | Model tuning |
| Table VI, Figures 2 and 3 | Temporal validation, Confidence intervals |
| Table VII | Calibration intercept and slope |
| Figure 4 | Odds ratios of the insurer model |
| Tables X and XI | Comparison with simple rules |
| Tables IX and XII, Figure 5 | Subgroup performance |
| Tables VIII and XIV | Model recalibration and refitting |
| Tables XV and XVI | Period interactions |

All figures are drawn in the Figures section, and all tables are formatted by `report_tables.py`.

## Data

The data come from the National Health and Nutrition Examination Survey (NHANES) of the National Center for Health Statistics. The files are public and de-identified, and they are not stored in this repository.
