# Final Cleanup and Verification Script
# This script performs final checks and cleanup for the HIT140 Assessment 3 project

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("FINAL CLEANUP AND VERIFICATION")
print("=" * 60)

# Set base directory
BASE_DIR = Path("../")
FIGURES_DIR = BASE_DIR / "report" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
DATA_DIR = BASE_DIR / "outputs" / "clean"

def check_file_structure():
    """Check project file structure"""
    print("\n1. Checking file structure...")
    
    required_dirs = [FIGURES_DIR, TABLES_DIR, DATA_DIR]
    for dir_path in required_dirs:
        if dir_path.exists():
            print(f"✓ {dir_path} exists")
        else:
            print(f"✗ {dir_path} missing")
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"  → Created {dir_path}")

def check_figures():
    """Check generated figures"""
    print("\n2. Checking figures...")
    
    expected_figures = [
        "fig_A1_eda_overview.png",
        "fig_A2_risk_by_season.png", 
        "fig_A3_logistic_coefficients.png",
        "fig_A4_model_diagnostics.png",
        "fig_A5_interaction_effects.png",
        "fig_B1_seasonal_trends.png",
        "fig_B2_nb_model_fit.png",
        "fig_B3_residual_diagnostics.png",
        "fig_B4_correlation_analysis.png",
        "fig_C1_correlation_heatmap.png",
        "fig_C2_vif_barplot.png",
        "fig_C3_residuals_vs_fitted.png",
        "fig_C4_qq_plot.png",
        "fig_C6_coefficient_comparison.png",
        "fig_C7_seasonal_residuals.png",
        "fig_C8_cv_performance.png",
        "fig_D1_missing_data_heatmap.png",
        "fig_D2_distribution_overview.png",
        "fig_D5_comprehensive_eda.png",
        "fig_T2_study_design.png"
    ]
    
    missing_figures = []
    for fig in expected_figures:
        fig_path = FIGURES_DIR / fig
        if fig_path.exists():
            size_kb = fig_path.stat().st_size / 1024
            print(f"✓ {fig} ({size_kb:.1f} KB)")
        else:
            print(f"✗ {fig} missing")
            missing_figures.append(fig)
    
    print(f"\nFigures summary: {len(expected_figures) - len(missing_figures)}/{len(expected_figures)} generated")
    return missing_figures

def check_tables():
    """Check generated tables"""
    print("\n3. Checking tables...")
    
    expected_tables = [
        "tab_A_logistic_results.csv",
        "tab_B_nb_results.csv", 
        "tab_B_LR_coefficient_comparison.csv",
        "tab_B_LR_detailed_results.csv",
        "tab_B_LR_cv_metrics.csv"
    ]
    
    missing_tables = []
    for table in expected_tables:
        table_path = TABLES_DIR / table
        if table_path.exists():
            try:
                df = pd.read_csv(table_path)
                print(f"✓ {table} ({df.shape[0]} rows, {df.shape[1]} cols)")
            except Exception as e:
                print(f"⚠ {table} exists but cannot be read: {e}")
        else:
            print(f"✗ {table} missing")
            missing_tables.append(table)
    
    return missing_tables

def check_data_files():
    """Check data files"""
    print("\n4. Checking data files...")
    
    expected_data = [
        "d1_for_model.csv",
        "d2_for_model.csv"
    ]
    
    for data_file in expected_data:
        data_path = DATA_DIR / data_file
        if data_path.exists():
            try:
                df = pd.read_csv(data_path)
                print(f"✓ {data_file} ({df.shape[0]} rows, {df.shape[1]} cols)")
                
                # Check for missing values
                missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
                print(f"  → Missing values: {missing_pct:.2f}%")
                
            except Exception as e:
                print(f"⚠ {data_file} exists but cannot be read: {e}")
        else:
            print(f"✗ {data_file} missing")

def generate_summary_report():
    """Generate summary report"""
    print("\n5. Generating summary report...")
    
    summary = {
        'Project': 'HIT140 Assessment 3 - Bat vs Rat Analysis',
        'Generated': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Figures': len(list(FIGURES_DIR.glob("*.png"))),
        'Tables': len(list(TABLES_DIR.glob("*.csv"))),
        'Data_Files': len(list(DATA_DIR.glob("*.csv")))
    }
    
    summary_df = pd.DataFrame([summary])
    summary_path = BASE_DIR / "project_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Summary saved to {summary_path}")
    
    return summary

def main():
    """Main cleanup function"""
    print("Starting final cleanup and verification...")
    
    # Run all checks
    check_file_structure()
    missing_figures = check_figures()
    missing_tables = check_tables()
    check_data_files()
    summary = generate_summary_report()
    
    # Final status
    print("\n" + "=" * 60)
    print("CLEANUP COMPLETED")
    print("=" * 60)
    
    if not missing_figures and not missing_tables:
        print("✅ All files generated successfully!")
        print("✅ Project ready for submission")
    else:
        print("⚠️  Some files are missing:")
        if missing_figures:
            print(f"   Missing figures: {len(missing_figures)}")
        if missing_tables:
            print(f"   Missing tables: {len(missing_tables)}")
    
    print(f"\nProject summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()