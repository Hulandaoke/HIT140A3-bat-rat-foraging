# HIT140 Assessment 3: Bat vs Rat Behavioral Analysis

## Project Overview
This project analyzes bat-rat behavioral interactions, focusing on predation risk perception and seasonal behavioral patterns.

## Project Structure
```
ass3/
├── data/                    # Raw datasets
│   ├── dataset1.csv        # Individual bat landing events
│   └── dataset2.csv        # Aggregated 30-minute summaries
├── notebooks/              # Analysis notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_investigation_A.ipynb
│   ├── 03_investigation_B_final.ipynb
│   ├── 04_generate_report.ipynb
│   └── 05_validation_and_inventory.ipynb
├── report/                 # Final deliverables
│   ├── HIT140_A3_Bat_vs_Rat_Draft.docx
│   └── figures/           # Generated plots and charts
├── code/                   # Dependencies and utilities
│   └── requirements.txt   # Python package requirements
└── requirements_lock.txt  # Fixed versions for exact reproduction
```

## Analysis Components
1. **Data Exploration**: EDA of both datasets
2. **Investigation A**: Predation risk perception analysis using logistic regression
3. **Investigation B**: Seasonal behavioral analysis using count regression models
4. **Report Generation**: Automated creation of academic report in .docx format

## Reproducibility
To reproduce the analysis:
1. Install dependencies: `pip install -r code/requirements.txt`
2. Execute notebooks in order (01 → 02 → 03 → 04)
3. All outputs will be generated in the `report/` directory

## Validation Status
- Project Completion: 100.0%
- Analysis Completion: 100.0%
- Last Validated: 2025-10-01 17:36:16

## Key Findings
- Bats show predation risk perception in response to rat presence
- Seasonal variations influence both species' behavioral patterns
- Temporal factors (hours after sunset) modulate risk perception responses

## Environment Setup & Jupyter Kernel Configuration

Tested Python version: 3.6.15

Two installation options are provided:
- Preferred (exact reproduction): install from `code/requirements_lock.txt` (fixed versions)
- Alternative (modern environments): install from `code/requirements.txt` (version lower bounds). Results may vary slightly due to newer package versions.

MacOS/Linux setup steps:
1) Create a virtual environment
   - `python3 -m venv .venv`
2) Activate it
   - `source .venv/bin/activate`
3) Install dependencies
   - Preferred: `pip install -r code/requirements_lock.txt`
   - Alternative: `pip install -r code/requirements.txt`
4) Register a Jupyter kernel
   - `python -m ipykernel install --user --name hit140-a3 --display-name "HIT140 A3"`

Windows (PowerShell) setup steps:
1) Create a virtual environment
   - `py -3 -m venv .venv`
2) Activate it
   - `.\.venv\Scripts\Activate.ps1`
3) Install dependencies
   - Preferred: `pip install -r code/requirements_lock.txt`
   - Alternative: `pip install -r code/requirements.txt`
4) Register a Jupyter kernel
   - `python -m ipykernel install --user --name hit140-a3 --display-name "HIT140 A3"`

Selecting the kernel in Jupyter/VS Code:
- Open the notebook, then switch the kernel to "HIT140 A3".
- If you do not see it, re-run the kernel registration command above.

Notes:
- This repository does not include `.venv` to keep the repo clean and lightweight. Please create your own virtual environment following the steps above. For exact reproduction, prefer `code/requirements_lock.txt`; for modern Python setups, use `code/requirements.txt`.
- Executed notebooks (files with `_executed.ipynb`) and all final figures/tables are included so you can review results directly on GitHub without running code.

