#!/usr/bin/env python3
"""
Generate Additional LR Visuals (Part 2) for HIT140 Assessment 3
==============================================================

This script generates the remaining LR visualization charts:
- C6: Coefficient dot-whisker (Winter vs Spring)
- C7: Residuals vs Fitted (LR-B, 2 panels)
- C8: CV error & hold-out performance
- Optional visuals: T2, D1, D2, D5
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import cross_val_score, train_test_split, KFold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, mean_squared_error, mean_absolute_error
from sklearn.calibration import calibration_curve
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.discrete.discrete_model import Logit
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

def create_coefficient_comparison_plot(d2):
    """C6 - Coefficient dot-whisker plot comparing Winter vs Spring LR models"""
    print("Generating C6 - Coefficient comparison (Winter vs Spring)...")
    
    # Prepare features
    features = ['hours_after_sunset', 'food_availability', 'log1p_seconds_after_rat',
                'bat_landing_lag1', 'hour_sin', 'hour_cos']
    
    # Filter available features
    available_features = [f for f in features if f in d2.columns]
    
    if len(available_features) < 2:
        print("Warning: Not enough features for coefficient comparison")
        return
    
    # Prepare target variable (using bat_landing_number as continuous target)
    target = 'bat_landing_number'
    if target not in d2.columns:
        print("Warning: Target variable not found")
        return
    
    # Split data by season
    winter_data = d2[d2['month'] == 6] if 'month' in d2.columns else d2.iloc[:len(d2)//2]
    spring_data = d2[d2['month'] == 11] if 'month' in d2.columns else d2.iloc[len(d2)//2:]
    
    if len(winter_data) < 10 or len(spring_data) < 10:
        print("Warning: Insufficient seasonal data")
        return
    
    # Fit models for each season
    results = {}
    
    for season_name, season_data in [('Winter', winter_data), ('Spring', spring_data)]:
        model_data = season_data[available_features + [target]].dropna()
        
        if len(model_data) < 10:
            continue
            
        X = model_data[available_features]
        y = model_data[target]
        
        # Standardize features
        X_std = (X - X.mean()) / X.std()
        
        # Fit OLS model
        X_with_const = add_constant(X_std)
        model = OLS(y, X_with_const).fit()
        
        # Extract coefficients (excluding constant)
        coefs = model.params[1:]  # Skip intercept
        conf_int = model.conf_int()[1:]  # Skip intercept
        
        results[season_name] = {
            'coefficients': coefs,
            'conf_int_lower': conf_int.iloc[:, 0],
            'conf_int_upper': conf_int.iloc[:, 1],
            'features': available_features
        }
    
    if len(results) < 2:
        print("Warning: Could not fit models for both seasons")
        return
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data for plotting
    n_features = len(available_features)
    x_positions = np.arange(n_features)
    width = 0.35
    
    colors = {'Winter': '#1f77b4', 'Spring': '#ff7f0e'}
    
    for i, (season, data) in enumerate(results.items()):
        x_pos = x_positions + (i - 0.5) * width
        
        # Plot coefficients as dots
        ax.scatter(x_pos, data['coefficients'], color=colors[season], 
                  s=60, label=season, alpha=0.8, zorder=3)
        
        # Plot confidence intervals as error bars
        yerr_lower = data['coefficients'] - data['conf_int_lower']
        yerr_upper = data['conf_int_upper'] - data['coefficients']
        
        ax.errorbar(x_pos, data['coefficients'], 
                   yerr=[yerr_lower, yerr_upper],
                   fmt='none', color=colors[season], alpha=0.6, 
                   capsize=3, capthick=1, zorder=2)
    
    # Add zero reference line
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3, zorder=1)
    
    # Customize plot
    ax.set_xlabel('Predictors')
    ax.set_ylabel('Standardized Coefficients (β)')
    ax.set_title('Coefficient Comparison: Winter vs Spring LR Models', fontsize=12, pad=20)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(available_features, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C6_coefficient_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C6 - Coefficient comparison saved")

def create_seasonal_residuals_plot(d2):
    """C7 - Residuals vs Fitted for Winter and Spring models (2 panels)"""
    print("Generating C7 - Seasonal residuals plot...")
    
    # Prepare features
    features = ['hours_after_sunset', 'food_availability', 'log1p_seconds_after_rat']
    available_features = [f for f in features if f in d2.columns]
    
    if len(available_features) < 1:
        print("Warning: Not enough features for residuals analysis")
        return
    
    target = 'bat_landing_number'
    if target not in d2.columns:
        print("Warning: Target variable not found")
        return
    
    # Split data by season
    winter_data = d2[d2['month'] == 6] if 'month' in d2.columns else d2.iloc[:len(d2)//2]
    spring_data = d2[d2['month'] == 11] if 'month' in d2.columns else d2.iloc[len(d2)//2:]
    
    # Create 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i, (season_name, season_data, ax) in enumerate([
        ('Winter', winter_data, axes[0]), 
        ('Spring', spring_data, axes[1])
    ]):
        model_data = season_data[available_features + [target]].dropna()
        
        if len(model_data) < 10:
            ax.text(0.5, 0.5, f'Insufficient {season_name} data', 
                   transform=ax.transAxes, ha='center', va='center')
            continue
        
        X = model_data[available_features]
        y = model_data[target]
        
        # Fit model
        X_with_const = add_constant(X)
        model = OLS(y, X_with_const).fit()
        
        fitted = model.fittedvalues
        residuals = model.resid
        
        # Scatter plot
        ax.scatter(fitted, residuals, alpha=0.6, s=20, color='steelblue')
        
        # Add LOESS smooth
        try:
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
            x_smooth = np.linspace(fitted.min(), fitted.max(), 50)
            X_smooth_poly = poly_features.transform(x_smooth.reshape(-1, 1))
            y_smooth = poly_reg.predict(X_smooth_poly)
            
            ax.plot(x_smooth, y_smooth, color='red', linewidth=2, alpha=0.8)
            
        except Exception as e:
            print(f"Warning: Could not add LOESS smooth for {season_name}: {e}")
        
        # Add horizontal line at y=0
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Customize subplot
        ax.set_xlabel('Fitted values')
        ax.set_ylabel('Residuals')
        ax.set_title(f'{season_name} LR Model', fontsize=11)
        ax.grid(alpha=0.3)
    
    plt.suptitle('Residuals vs Fitted: Seasonal Comparison', fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C7_seasonal_residuals.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C7 - Seasonal residuals plot saved")

def create_cv_performance_plot(d2):
    """C8 - Cross-validation error and hold-out performance"""
    print("Generating C8 - CV performance plot...")
    
    # Prepare features
    features = ['hours_after_sunset', 'food_availability', 'log1p_seconds_after_rat']
    available_features = [f for f in features if f in d2.columns]
    
    if len(available_features) < 1:
        print("Warning: Not enough features for CV analysis")
        return
    
    target = 'bat_landing_number'
    if target not in d2.columns:
        print("Warning: Target variable not found")
        return
    
    # Prepare data
    model_data = d2[available_features + [target]].dropna()
    
    if len(model_data) < 50:
        print("Warning: Insufficient data for CV analysis")
        return
    
    X = model_data[available_features]
    y = model_data[target]
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create figure with 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Panel 1: Cross-validation performance
    cv_scores_rmse = []
    cv_scores_mae = []
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    for train_idx, val_idx in kfold.split(X_train):
        X_cv_train, X_cv_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        
        # Fit model
        model = LinearRegression()
        model.fit(X_cv_train, y_cv_train)
        
        # Predict
        y_pred = model.predict(X_cv_val)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_cv_val, y_pred))
        mae = mean_absolute_error(y_cv_val, y_pred)
        
        cv_scores_rmse.append(rmse)
        cv_scores_mae.append(mae)
    
    # Plot CV results
    metrics = ['RMSE', 'MAE']
    cv_means = [np.mean(cv_scores_rmse), np.mean(cv_scores_mae)]
    cv_stds = [np.std(cv_scores_rmse), np.std(cv_scores_mae)]
    
    bars1 = axes[0].bar(metrics, cv_means, yerr=cv_stds, capsize=5, 
                       color='steelblue', alpha=0.7, error_kw={'linewidth': 2})
    
    axes[0].set_title('5-Fold Cross-Validation Performance', fontsize=11)
    axes[0].set_ylabel('Error')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, mean_val, std_val in zip(bars1, cv_means, cv_stds):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                    f'{mean_val:.3f}±{std_val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Panel 2: Train vs Test performance
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    # Plot train vs test
    x_pos = np.arange(len(metrics))
    width = 0.35
    
    bars2 = axes[1].bar(x_pos - width/2, [train_rmse, train_mae], width, 
                       label='Train', color='lightblue', alpha=0.7)
    bars3 = axes[1].bar(x_pos + width/2, [test_rmse, test_mae], width,
                       label='Test', color='orange', alpha=0.7)
    
    axes[1].set_title('Train vs Test Performance', fontsize=11)
    axes[1].set_ylabel('Error')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(metrics)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars, values in [(bars2, [train_rmse, train_mae]), (bars3, [test_rmse, test_mae])]:
        for bar, val in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_C8_cv_performance.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ C8 - CV performance plot saved")

def create_study_design_flowchart():
    """T2 - Study design & data flow infographic"""
    print("Generating T2 - Study design flowchart...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Define flowchart elements
    boxes = [
        {'text': 'Raw IR Video\n& Timestamps', 'pos': (1, 7), 'color': '#e8f4fd'},
        {'text': 'Manual Annotation\n(rat arrivals, bat landings,\nrisk, reward)', 'pos': (3, 7), 'color': '#fff2cc'},
        {'text': 'Dataset1\n(Event-level)\n894 records', 'pos': (5, 8), 'color': '#d5e8d4'},
        {'text': 'Dataset2\n(30-min windows)\n1833 records', 'pos': (5, 6), 'color': '#d5e8d4'},
        {'text': 'LR-A\n(Event-level)', 'pos': (7, 8.5), 'color': '#f8cecc'},
        {'text': 'LR-B\n(Winter/Spring)', 'pos': (7, 7.5), 'color': '#f8cecc'},
        {'text': 'Logistic\n(Robustness)', 'pos': (7, 6.5), 'color': '#f8cecc'},
        {'text': 'NB/ZINB\n(Count models)', 'pos': (7, 5.5), 'color': '#f8cecc'},
        {'text': 'Diagnostics\n(Calibration, Residuals, CV)', 'pos': (9, 7), 'color': '#e1d5e7'},
        {'text': 'Outputs\n(Effects, Seasonal contrasts)', 'pos': (11, 7), 'color': '#dae8fc'}
    ]
    
    # Draw boxes
    for box in boxes:
        rect = plt.Rectangle((box['pos'][0]-0.4, box['pos'][1]-0.3), 0.8, 0.6, 
                           facecolor=box['color'], edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        ax.text(box['pos'][0], box['pos'][1], box['text'], ha='center', va='center', 
               fontsize=9, wrap=True)
    
    # Draw arrows
    arrows = [
        ((1.4, 7), (2.6, 7)),  # Raw -> Annotation
        ((3.4, 7.2), (4.6, 8)),  # Annotation -> Dataset1
        ((3.4, 6.8), (4.6, 6)),  # Annotation -> Dataset2
        ((5.4, 8.2), (6.6, 8.4)),  # Dataset1 -> LR-A
        ((5.4, 7.8), (6.6, 7.6)),  # Dataset1 -> LR-B
        ((5.4, 6.2), (6.6, 6.4)),  # Dataset2 -> Logistic
        ((5.4, 5.8), (6.6, 5.6)),  # Dataset2 -> NB/ZINB
        ((7.4, 8.2), (8.6, 7.3)),  # Models -> Diagnostics
        ((7.4, 7.2), (8.6, 7.1)),
        ((7.4, 6.2), (8.6, 6.9)),
        ((7.4, 5.8), (8.6, 6.7)),
        ((9.4, 7), (10.6, 7))  # Diagnostics -> Outputs
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', color='black', lw=1))
    
    ax.set_xlim(0, 12)
    ax.set_ylim(4, 9)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Study Design & Data Flow Pipeline', fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig('../report/figures/fig_T2_study_design.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ T2 - Study design flowchart saved")

def main():
    """Main function to generate additional LR visuals"""
    print("=== Generating Additional LR Visuals (Part 2) ===")
    
    # Load data
    d1, d2 = load_and_prepare_data()
    
    # Generate additional visuals
    create_coefficient_comparison_plot(d2)
    create_seasonal_residuals_plot(d2)
    create_cv_performance_plot(d2)
    
    # Generate optional visuals
    create_study_design_flowchart()
    
    print("\n=== Additional LR Visuals Generation Complete ===")
    print("Generated files:")
    print("- fig_C6_coefficient_comparison.png")
    print("- fig_C7_seasonal_residuals.png")
    print("- fig_C8_cv_performance.png")
    print("- fig_T2_study_design.png")

if __name__ == "__main__":
    main()