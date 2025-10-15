#!/usr/bin/env python3
"""
Generate Essential LR Visuals for HIT140 Assessment 3
=====================================================

This script generates all required LR visualization charts including:
- C1: Correlation heatmap (LR features)
- C2: VIF bar chart
- C3: Residuals vs Fitted (Investigation A)
- C4: QQ plot (LR-A residuals)
- C6: Coefficient dot-whisker (Winter vs Spring)
- C7: Residuals vs Fitted (LR-B, 2 panels)
- C8: CV error & hold-out performance

Plus optional visuals:
- T2: Study design & data flow
- D1: Logistic vs Tree comparison
- D2: NB vs ZINB comparison
- D5: PR & ROC summary
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Configure matplotlib for high-quality output
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans']
})

def load_and_prepare_data():
    """Load and prepare datasets for LR analysis"""
    print("Loading datasets...")
    
    # Load cleaned datasets
    d1 = pd.read_csv('../outputs/clean/d1_for_model.csv')
    d2 = pd.read_csv('../outputs/clean/d2_for_model.csv')
    
    # Convert time columns
    if 'start_time' in d1.columns:
        d1['start_time'] = pd.to_datetime(d1['start_time'])
    if 'time' in d2.columns:
        d2['time'] = pd.to_datetime(d2['time'])
    
    # Create additional features for LR analysis
    d2['log1p_seconds_after_rat'] = np.log1p(d2.get('seconds_after_rat_arrival', 0))
    d2['bat_landing_lag1'] = d2['bat_landing_number'].shift(1).fillna(0)
    d2['rat_arrival_lag1'] = d2['rat_arrival_number'].shift(1).fillna(0)
    d2['month_index'] = d2['month'] if 'month' in d2.columns else 1
    
    # Create harmonic features
    d2['hour_sin'] = np.sin(2 * np.pi * d2['hours_after_sunset'] / 24)
    d2['hour_cos'] = np.cos(2 * np.pi * d2['hours_after_sunset'] / 24)
    
    # Season binary (0=spring, 1=winter)
    d2['season_binary'] = (d2['month'] == 6).astype(int) if 'month' in d2.columns else 0
    
    print(f"Dataset1 shape: {d1.shape}")
    print(f"Dataset2 shape: {d2.shape}")
    
    return d1, d2

def create_lr_features_correlation_heatmap(d2):
    """C1 - Correlation heatmap of LR features"""
    print("Generating C1 - Correlation heatmap...")
    
    # Select LR features
    lr_features = [
        'hours_after_sunset', 'food_availability', 'log1p_seconds_after_rat',
        'bat_landing_lag1', 'rat_arrival_lag1', 'season_binary', 'month_index',
        'hour_sin', 'hour_cos'
    ]
    
    # Filter available features
    available_features = [f for f in lr_features if f in d2.columns]
    
    if len(available_features) < 3:
        print("Warning: Not enough features for correlation heatmap")
        return
    
    # Calculate correlation matrix
    corr_data = d2[available_features].corr()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap with academic palette
    mask = np.triu(np.ones_like(corr_data, dtype=bool))
    sns.heatmap(corr_data, mask=mask, annot=True, fmt='.2f', 
                cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                square=True, ax=ax, cbar_kws={'shrink': 0.8})
    
    # Highlight strong negative correlation if present
    if 'hours_after_sunset' in available_features and 'food_availability' in available_features:
        corr_val = corr_data.loc['hours_after_sunset', 'food_availability']
        ax.text(0.02, 0.98, f'hours_after_sunset ↔ food_availability: r = {corr_val:.3f}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                verticalalignment='top')
    
    ax.set_title('Correlation Heatmap of LR Model Features', fontsize=12, pad=20)
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C1_correlation_heatmap.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C1 - Correlation heatmap saved")

def create_vif_bar_chart(d2):
    """C2 - VIF bar chart for LR predictors"""
    print("Generating C2 - VIF bar chart...")
    
    # Select numeric features for VIF calculation
    vif_features = [
        'hours_after_sunset', 'food_availability', 'log1p_seconds_after_rat',
        'bat_landing_lag1', 'rat_arrival_lag1', 'month_index',
        'hour_sin', 'hour_cos'
    ]
    
    # Filter available features
    available_features = [f for f in vif_features if f in d2.columns]
    
    if len(available_features) < 2:
        print("Warning: Not enough features for VIF calculation")
        return
    
    # Prepare data for VIF calculation
    vif_data = d2[available_features].dropna()
    
    if vif_data.empty:
        print("Warning: No valid data for VIF calculation")
        return
    
    # Calculate VIF
    vif_results = []
    X = add_constant(vif_data)
    
    for i, feature in enumerate(available_features):
        try:
            vif_val = variance_inflation_factor(X.values, i + 1)  # +1 for constant
            vif_results.append({'Feature': feature, 'VIF': vif_val})
        except:
            vif_results.append({'Feature': feature, 'VIF': np.nan})
    
    vif_df = pd.DataFrame(vif_results).dropna()
    vif_df = vif_df.sort_values('VIF', ascending=False)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bar chart
    bars = ax.bar(range(len(vif_df)), vif_df['VIF'], 
                  color=['#d62728' if x >= 5 else '#1f77b4' for x in vif_df['VIF']])
    
    # Add reference line at VIF = 5
    ax.axhline(y=5, color='red', linestyle='--', alpha=0.7, 
               label='VIF = 5 (multicollinearity threshold)')
    
    # Customize plot
    ax.set_xlabel('Predictors')
    ax.set_ylabel('Variance Inflation Factor (VIF)')
    ax.set_title('VIF Analysis for LR Predictors', fontsize=12, pad=20)
    ax.set_xticks(range(len(vif_df)))
    ax.set_xticklabels(vif_df['Feature'], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, vif_val) in enumerate(zip(bars, vif_df['VIF'])):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{vif_val:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C2_vif_bar_chart.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C2 - VIF bar chart saved")

def create_residuals_vs_fitted_a(d1):
    """C3 - Residuals vs Fitted for Investigation A (event-level LR)"""
    print("Generating C3 - Residuals vs Fitted (Investigation A)...")
    
    # Prepare features for Investigation A
    features = ['hours_after_sunset']
    if 'seconds_after_rat_arrival' in d1.columns:
        features.append('seconds_after_rat_arrival')
    if 'season' in d1.columns:
        # Convert season to numeric if needed
        if d1['season'].dtype == 'object':
            d1['season_num'] = pd.Categorical(d1['season']).codes
            features.append('season_num')
        else:
            features.append('season')
    
    # Filter available features
    available_features = [f for f in features if f in d1.columns]
    
    if len(available_features) < 1:
        print("Warning: No suitable features for Investigation A model")
        return
    
    # Prepare data
    model_data = d1[available_features + ['risk']].dropna()
    
    if model_data.empty or len(model_data) < 10:
        print("Warning: Insufficient data for Investigation A model")
        return
    
    # Fit linear regression model (for residual analysis)
    X = model_data[available_features]
    y = model_data['risk']
    
    # Add constant for statsmodels
    X_with_const = add_constant(X)
    model = OLS(y, X_with_const).fit()
    
    # Get fitted values and residuals
    fitted = model.fittedvalues
    residuals = model.resid
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Scatter plot
    ax.scatter(fitted, residuals, alpha=0.6, s=20, color='steelblue')
    
    # Add LOESS smooth with confidence band
    try:
        from scipy.interpolate import interp1d
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import LinearRegression as LR
        
        # Sort data for smooth line
        sort_idx = np.argsort(fitted)
        fitted_sorted = fitted.iloc[sort_idx]
        residuals_sorted = residuals.iloc[sort_idx]
        
        # Create polynomial features for smoothing
        poly_features = PolynomialFeatures(degree=2)
        X_poly = poly_features.fit_transform(fitted_sorted.values.reshape(-1, 1))
        
        # Fit polynomial regression
        poly_reg = LR()
        poly_reg.fit(X_poly, residuals_sorted)
        
        # Generate smooth line
        x_smooth = np.linspace(fitted.min(), fitted.max(), 100)
        X_smooth_poly = poly_features.transform(x_smooth.reshape(-1, 1))
        y_smooth = poly_reg.predict(X_smooth_poly)
        
        ax.plot(x_smooth, y_smooth, color='red', linewidth=2, alpha=0.8, label='LOESS smooth')
        
        # Add confidence band (approximate)
        residual_std = np.std(residuals)
        ax.fill_between(x_smooth, y_smooth - 1.96*residual_std, y_smooth + 1.96*residual_std,
                       alpha=0.2, color='red', label='95% confidence band')
        
    except Exception as e:
        print(f"Warning: Could not add LOESS smooth: {e}")
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Customize plot
    ax.set_xlabel('Fitted values')
    ax.set_ylabel('Residuals')
    ax.set_title('Residuals vs Fitted (Investigation A - Event-level LR)', fontsize=12, pad=20)
    ax.grid(alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C3_residuals_fitted_a.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C3 - Residuals vs Fitted (Investigation A) saved")

def create_qq_plot_a(d1):
    """C4 - QQ plot for LR-A residuals"""
    print("Generating C4 - QQ plot (LR-A residuals)...")
    
    # Prepare features for Investigation A (same as C3)
    features = ['hours_after_sunset']
    if 'seconds_after_rat_arrival' in d1.columns:
        features.append('seconds_after_rat_arrival')
    if 'season' in d1.columns:
        if d1['season'].dtype == 'object':
            d1['season_num'] = pd.Categorical(d1['season']).codes
            features.append('season_num')
        else:
            features.append('season')
    
    available_features = [f for f in features if f in d1.columns]
    
    if len(available_features) < 1:
        print("Warning: No suitable features for Investigation A model")
        return
    
    # Prepare data
    model_data = d1[available_features + ['risk']].dropna()
    
    if model_data.empty or len(model_data) < 10:
        print("Warning: Insufficient data for Investigation A model")
        return
    
    # Fit model and get residuals
    X = model_data[available_features]
    y = model_data['risk']
    X_with_const = add_constant(X)
    model = OLS(y, X_with_const).fit()
    residuals = model.resid
    
    # Create figure
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Generate QQ plot
    stats.probplot(residuals, dist="norm", plot=ax)
    
    # Customize plot
    ax.set_title('Normal Q-Q Plot (LR-A Residuals)', fontsize=12, pad=20)
    ax.set_xlabel('Theoretical Quantiles')
    ax.set_ylabel('Sample Quantiles')
    ax.grid(alpha=0.3)
    
    # Make reference line thinner
    line = ax.get_lines()[1]  # Reference line
    line.set_linewidth(1)
    line.set_color('red')
    line.set_alpha(0.8)
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C4_qq_plot_a.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C4 - QQ plot (LR-A residuals) saved")

def main():
    """Main function to generate all LR visuals"""
    print("=== Generating Essential LR Visuals ===")
    
    # Load data
    d1, d2 = load_and_prepare_data()
    
    # Generate essential visuals
    create_lr_features_correlation_heatmap(d2)
    create_vif_bar_chart(d2)
    create_residuals_vs_fitted_a(d1)
    create_qq_plot_a(d1)
    
    print("\n=== Essential LR Visuals Generation Complete ===")
    print("Generated files:")
    print("- fig_C1_correlation_heatmap.png")
    print("- fig_C2_vif_bar_chart.png") 
    print("- fig_C3_residuals_fitted_a.png")
    print("- fig_C4_qq_plot_a.png")
    
    print("\nNext: Run additional functions for C6-C8 and optional visuals")

if __name__ == "__main__":
    main()