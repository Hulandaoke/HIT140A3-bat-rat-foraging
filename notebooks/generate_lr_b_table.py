#!/usr/bin/env python3
"""
Generate Table B-LR-1: Linear Regression Coefficient Comparison (Winter vs Spring)
================================================================================

This script generates a coefficient comparison table for Investigation B,
comparing winter vs spring linear regression models with log1p(rat_arrival_number) as response.
"""

import os
import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# ========= Configuration Section =========
DATA_PATH = "../outputs/clean/d2_for_model.csv"  # Dataset2 file path
OUTPUT_DIR = "../outputs/tables"                 # Output directory for results
SEASONS = ["winter", "spring"]                   # Season labels (lowercase)
BASE_FEATURES = ["hours_after_sunset"]           # Required features
OPTIONAL_FEATURES = ["food_availability"]        # Optional features
USE_HARMONICS = True                             # Whether to add circadian harmonics sin/cos
N_SPLITS = 5                                     # GroupKFold splits
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_and_prepare_data():
    """Load and preprocess data"""
    print("Loading and preparing data...")
    
    # Load data
    df = pd.read_csv(DATA_PATH)
    print(f"Original data shape: {df.shape}")
    
    # Check required columns
    required_cols = ['rat_arrival_number', 'hours_after_sunset', 'month']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Create season variable (based on month)
    # Assume winter = 12, 1, 2; spring = 3, 4, 5
    season_map = {12: 'winter', 1: 'winter', 2: 'winter',
                  3: 'spring', 4: 'spring', 5: 'spring',
                  6: 'summer', 7: 'summer', 8: 'summer',
                  9: 'autumn', 10: 'autumn', 11: 'autumn'}
    
    df['season'] = df['month'].map(season_map)
    df = df[df['season'].isin(SEASONS)].copy()
    
    # Create night ID (for clustering)
    if 'time' in df.columns:
        df['night_id'] = pd.to_datetime(df['time']).dt.date
    else:
        # If no time column, use row index grouping
        df['night_id'] = df.index // 48  # Assume 48 30-minute periods per night
    
    # Remove missing values
    df = df.dropna(subset=['rat_arrival_number', 'hours_after_sunset'])
    
    print(f"After preprocessing: {df.shape}")
    print(f"Seasons distribution: {df['season'].value_counts()}")
    
    return df

def zscore(s):
    """Standardization function"""
    s = s.astype(float)
    return (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)

def build_features(frame):
    """Build feature matrix"""
    feats = pd.DataFrame(index=frame.index)
    
    # Required features
    feats["z_hours_after_sunset"] = zscore(frame['hours_after_sunset'])
    
    # Harmonic terms (24-hour cycle)
    if USE_HARMONICS:
        feats["sin_24h"] = np.sin(2*np.pi*frame['hours_after_sunset']/24.0)
        feats["cos_24h"] = np.cos(2*np.pi*frame['hours_after_sunset']/24.0)
    
    # Optional features
    for feature in OPTIONAL_FEATURES:
        if feature in frame.columns:
            feats[f"z_{feature}"] = zscore(frame[feature].astype(float))
    
    return feats

def fit_ols_cluster(X, y, groups):
    """Fit OLS model with cluster-robust standard errors"""
    Xc = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, Xc)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    return res

def cv_metrics_by_group(X, y, groups, n_splits=5):
    """Cross-validation using GroupKFold"""
    gkf = GroupKFold(n_splits=n_splits)
    rmse_tr, rmse_te, mae_tr, mae_te, r2_tr, r2_te = [], [], [], [], [], []
    
    for tr_idx, te_idx in gkf.split(X, y, groups=groups):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        
        # Standardization
        scaler = StandardScaler(with_mean=True, with_std=True)
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        # Fit model
        lr = LinearRegression(fit_intercept=True)
        lr.fit(X_tr_s, y_tr)
        
        # Predictions
        yhat_tr = lr.predict(X_tr_s)
        yhat_te = lr.predict(X_te_s)
        
        # Evaluation metrics
        rmse_tr.append(np.sqrt(np.mean((y_tr - yhat_tr)**2)))
        rmse_te.append(np.sqrt(np.mean((y_te - yhat_te)**2)))
        mae_tr.append(np.mean(np.abs(y_tr - yhat_tr)))
        mae_te.append(np.mean(np.abs(y_te - yhat_te)))
        
        ssr_tr = np.sum((y_tr - yhat_tr)**2)
        sst_tr = np.sum((y_tr - np.mean(y_tr))**2)
        ssr_te = np.sum((y_te - yhat_te)**2)
        sst_te = np.sum((y_te - np.mean(y_te))**2)
        
        r2_tr.append(1 - ssr_tr/sst_tr if sst_tr > 0 else np.nan)
        r2_te.append(1 - ssr_te/sst_te if sst_te > 0 else np.nan)
    
    def agg(a): 
        return float(np.nanmean(a))
    
    return {
        "RMSE_train": agg(rmse_tr), "RMSE_test": agg(rmse_te),
        "MAE_train": agg(mae_tr), "MAE_test": agg(mae_te),
        "R2_train": agg(r2_tr), "R2_test": agg(r2_te),
        "Generalisation_gap_RMSE": agg(rmse_te) - agg(rmse_tr)
    }

def generate_coefficient_table():
    """Generate coefficient comparison table"""
    print("Generating coefficient comparison table...")
    
    # Load data
    df = load_and_prepare_data()
    
    # Response variable: log1p(rat_arrival_number)
    df["log1p_rat_arrivals"] = np.log1p(df['rat_arrival_number'].astype(float))
    
    # Fit models by season
    coef_frames = {}
    metrics_frames = []
    
    for season in SEASONS:
        print(f"\nFitting model for {season}...")
        
        # Filter seasonal data
        season_data = df[df['season'] == season].copy()
        if season_data.empty:
            print(f"Warning: No data for season '{season}'")
            continue
        
        print(f"  Sample size: {len(season_data)}")
        
        # Build features
        X = build_features(season_data)
        y = season_data["log1p_rat_arrivals"]
        groups = season_data['night_id']
        
        # Fit OLS model
        res = fit_ols_cluster(X, y, groups)
        
        # Extract coefficients and confidence intervals
        params = res.params
        ci = res.conf_int(alpha=0.05)
        
        coef_df = pd.DataFrame({
            "term": params.index,
            f"beta_{season}": params.values,
            f"ci_low_{season}": ci[0].values,
            f"ci_high_{season}": ci[1].values,
            f"pvalue_{season}": res.pvalues.values
        })
        
        coef_frames[season] = coef_df
        
        # Cross-validation evaluation
        cv_metrics = cv_metrics_by_group(
            X.reset_index(drop=True), 
            y.reset_index(drop=True),
            groups.reset_index(drop=True), 
            n_splits=N_SPLITS
        )
        cv_metrics['season'] = season
        cv_metrics['n_obs'] = len(season_data)
        metrics_frames.append(cv_metrics)
        
        print(f"  Model R²: {res.rsquared:.3f}")
        print(f"  CV R² (test): {cv_metrics['R2_test']:.3f}")
    
    # Merge coefficient tables
    if len(coef_frames) >= 2:
        # Merge winter and spring results
        winter_coef = coef_frames['winter'].set_index('term')
        spring_coef = coef_frames['spring'].set_index('term')
        
        # Create comparison table
        comparison_table = pd.DataFrame(index=winter_coef.index)
        
        # Winter coefficients and confidence intervals
        comparison_table['beta_winter'] = winter_coef['beta_winter']
        comparison_table['ci_low_winter'] = winter_coef['ci_low_winter']
        comparison_table['ci_high_winter'] = winter_coef['ci_high_winter']
        comparison_table['pvalue_winter'] = winter_coef['pvalue_winter']
        
        # Spring coefficients and confidence intervals
        comparison_table['beta_spring'] = spring_coef['beta_spring']
        comparison_table['ci_low_spring'] = spring_coef['ci_low_spring']
        comparison_table['ci_high_spring'] = spring_coef['ci_high_spring']
        comparison_table['pvalue_spring'] = spring_coef['pvalue_spring']
        
        # Calculate differences
        comparison_table['delta'] = comparison_table['beta_spring'] - comparison_table['beta_winter']
        
        # Format confidence interval strings
        comparison_table['ci_winter_str'] = comparison_table.apply(
            lambda row: f"{row['beta_winter']:.3f} ({row['ci_low_winter']:.3f}, {row['ci_high_winter']:.3f})", 
            axis=1
        )
        comparison_table['ci_spring_str'] = comparison_table.apply(
            lambda row: f"{row['beta_spring']:.3f} ({row['ci_low_spring']:.3f}, {row['ci_high_spring']:.3f})", 
            axis=1
        )
        
        # Add interpretation column
        def interpret_coefficient(row):
            var_name = row.name
            delta = row['delta']
            
            if 'hours_after_sunset' in var_name:
                if delta > 0.05:
                    return "Later hours amplify arrivals more in spring"
                elif delta < -0.05:
                    return "Later hours reduce arrivals more in spring"
                else:
                    return "Similar temporal effects across seasons"
            elif 'food_availability' in var_name:
                if abs(delta) > 0.05:
                    return f"Elasticity {'higher' if delta > 0 else 'lower'} in spring"
                else:
                    return "Similar food availability effects"
            elif var_name == 'const':
                return "Baseline difference"
            else:
                return "Seasonal interaction effect"
        
        comparison_table['interpretation'] = comparison_table.apply(interpret_coefficient, axis=1)
        
        # Create final table
        final_table = pd.DataFrame({
            'Variable': comparison_table.index,
            'β̂_winter (95% CI)': comparison_table['ci_winter_str'],
            'β̂_spring (95% CI)': comparison_table['ci_spring_str'],
            'Δ = β̂_spring − β̂_winter': comparison_table['delta'].round(3),
            'Interpretation': comparison_table['interpretation']
        })
        
        # Save tables
        output_path = os.path.join(OUTPUT_DIR, 'tab_B_LR_coefficient_comparison.csv')
        final_table.to_csv(output_path, index=False)
        print(f"\nCoefficient comparison table saved to: {output_path}")
        
        # Save detailed results
        detailed_path = os.path.join(OUTPUT_DIR, 'tab_B_LR_detailed_results.csv')
        comparison_table.to_csv(detailed_path)
        print(f"Detailed results saved to: {detailed_path}")
        
        # Save CV metrics
        cv_df = pd.DataFrame(metrics_frames)
        cv_path = os.path.join(OUTPUT_DIR, 'tab_B_LR_cv_metrics.csv')
        cv_df.to_csv(cv_path, index=False)
        print(f"CV metrics saved to: {cv_path}")
        
        return final_table, comparison_table, cv_df
    
    else:
        print("Error: Could not fit models for both seasons")
        return None, None, None

def print_table_for_report(final_table):
    """Print table in report-ready format"""
    print("\n" + "="*80)
    print("Table B-LR-1. Coefficient comparison: LR_winter vs LR_spring")
    print("Response variable: log1p(rat_arrival_number)")
    print("="*80)
    
    for _, row in final_table.iterrows():
        print(f"Variable: {row['Variable']}")
        print(f"  β̂_winter (95% CI): {row['β̂_winter (95% CI)']}")
        print(f"  β̂_spring (95% CI): {row['β̂_spring (95% CI)']}")
        print(f"  Δ = β̂_spring − β̂_winter: {row['Δ = β̂_spring − β̂_winter']}")
        print(f"  Interpretation: {row['Interpretation']}")
        print("-" * 60)
    
    print("\nNote: Non-overlapping CIs or a large Δ relative to SE is taken as evidence of seasonal change.")

def main():
    """Main function"""
    print("=== Generating Investigation B Linear Regression Table ===")
    
    try:
        final_table, detailed_table, cv_metrics = generate_coefficient_table()
        
        if final_table is not None:
            print_table_for_report(final_table)
            
            print("\n=== Summary ===")
            print(f"Generated files in {OUTPUT_DIR}:")
            print("- tab_B_LR_coefficient_comparison.csv (for report)")
            print("- tab_B_LR_detailed_results.csv (detailed coefficients)")
            print("- tab_B_LR_cv_metrics.csv (cross-validation metrics)")
            
        else:
            print("Failed to generate coefficient comparison table")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()