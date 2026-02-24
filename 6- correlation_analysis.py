"""
Correlation Analysis Script

This script performs correlation analysis between:
1. Post_Procedural_Performance_Metrics.csv (performance metrics)
2. ALL_Procedure_IDs.xlsx (clinical/outcome data)

Data is matched using:
- "Procedure ID" from Excel file
- "procedure_id" from CSV file
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

# Configuration
CSV_FILE = r"C:\Users\corec\OneDrive\Cloud\MyWorks\Pituitary Outcome Project\Correlation analysis\Post_Procedural_Performance_Metrics.csv"
EXCEL_FILE = r"C:\Users\corec\OneDrive\Cloud\MyWorks\Pituitary Outcome Project\Correlation analysis\ALL_Procedure_IDs.xlsx"
OUTPUT_DIR = r"C:\Users\corec\OneDrive\Cloud\MyWorks\Pituitary Outcome Project\Correlation analysis"

def load_data():
    """
    Load and merge the CSV and Excel files.
    
    Returns:
        merged_df: Merged DataFrame with matched procedure IDs
        csv_df: Original CSV DataFrame
        excel_df: Original Excel DataFrame
    """
    print("=" * 80)
    print("Loading Data")
    print("=" * 80)
    
    # Load CSV file
    print(f"\nLoading CSV file: {CSV_FILE}")
    csv_df = pd.read_csv(CSV_FILE)
    print(f"  CSV shape: {csv_df.shape}")
    print(f"  CSV columns: {len(csv_df.columns)}")
    print(f"  Unique procedure_ids: {csv_df['procedure_id'].nunique()}")
    
    # Load Excel file
    print(f"\nLoading Excel file: {EXCEL_FILE}")
    excel_df = pd.read_excel(EXCEL_FILE)
    print(f"  Excel shape: {excel_df.shape}")
    print(f"  Excel columns: {len(excel_df.columns)}")
    print(f"  Unique Procedure IDs: {excel_df['Procedure ID'].nunique()}")
    
    # Merge datasets
    print(f"\nMerging datasets on Procedure ID...")
    merged_df = pd.merge(
        csv_df,
        excel_df,
        left_on='procedure_id',
        right_on='Procedure ID',
        how='inner'
    )
    
    print(f"  Merged shape: {merged_df.shape}")
    print(f"  Matched procedures: {len(merged_df)}")
    print(f"  Matched procedure IDs: {merged_df['procedure_id'].nunique()}")
    
    # Show unmatched procedures
    csv_only = set(csv_df['procedure_id'].unique()) - set(merged_df['procedure_id'].unique())
    excel_only = set(excel_df['Procedure ID'].unique()) - set(merged_df['Procedure ID'].unique())
    
    if csv_only:
        print(f"\n  Warning: {len(csv_only)} procedure IDs in CSV but not in Excel")
    if excel_only:
        print(f"  Warning: {len(excel_only)} procedure IDs in Excel but not in CSV")
    
    return merged_df, csv_df, excel_df

def identify_numeric_columns(df, exclude_cols=None):
    """
    Identify numeric columns suitable for correlation analysis.
    
    Args:
        df: DataFrame
        exclude_cols: List of column names to exclude
        
    Returns:
        List of numeric column names
    """
    if exclude_cols is None:
        exclude_cols = []
    
    # Exclude ID columns and non-numeric columns
    exclude_cols.extend(['procedure_id', 'Procedure ID', 'Study ID', 'Name', 'Dataset'])
    
    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        
        # Check if column is numeric
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            # Check if column has sufficient non-null values
            non_null_count = df[col].notna().sum()
            if non_null_count >= 3:  # Need at least 3 values for correlation
                numeric_cols.append(col)
        elif df[col].dtype == 'object':
            # Try to convert to numeric
            try:
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                non_null_count = numeric_series.notna().sum()
                if non_null_count >= 3:
                    numeric_cols.append(col)
            except:
                pass
    
    return numeric_cols

def calculate_correlations(df, csv_cols, excel_cols):
    """
    Calculate correlation matrix between CSV and Excel columns.
    
    Uses pairwise deletion: for each pair of variables, only uses rows where
    both variables have valid (non-null) values. This means different correlation
    pairs may have different sample sizes (n), which are reported for each pair.
    
    Requirements:
    - Each variable (CSV column and Excel column) must individually have at least
      5 non-null values
    - n_paired must exceed 10 (pairs with n_paired <= 10 are skipped)
    
    Args:
        df: Merged DataFrame
        csv_cols: List of numeric columns from CSV
        excel_cols: List of numeric columns from Excel
        
    Returns:
        Dictionary with correlation results
    """
    print("\n" + "=" * 80)
    print("Calculating Correlations")
    print("=" * 80)
    print("\nMissing data handling: Pairwise deletion")
    print("  - Each variable must have at least 5 non-null values individually")
    print("  - Each correlation uses only rows where both variables have values")
    print("  - Different pairs may have different sample sizes")
    print("  - Minimum sample size required: 5 data points for each variable")
    print("  - Paired threshold: skip if n_paired <= 10 (require > 10 paired data points)")
    print("  - Sample sizes reported: n_csv, n_excel (individual), n_paired (for correlation)")
    
    MIN_SAMPLE_SIZE = 5   # Minimum number of valid values per variable
    MIN_PAIRED_THRESHOLD = 10  # Skip analysis if n_paired does not exceed this (require > 10)
    
    results = {
        'pearson': [],
        'spearman': [],
        'pairwise_counts': []
    }
    
    total_pairs = len(csv_cols) * len(excel_cols)
    processed = 0
    skipped_insufficient = 0
    skipped_insufficient_paired = 0
    
    print(f"\nCalculating correlations for {len(csv_cols)} CSV columns × {len(excel_cols)} Excel columns = {total_pairs} pairs...")
    
    for csv_col in csv_cols:
        for excel_col in excel_cols:
            # First, check that each variable individually has at least MIN_SAMPLE_SIZE non-null values
            # Convert to numeric first to handle any type issues
            csv_all = pd.to_numeric(df[csv_col], errors='coerce')
            excel_all = pd.to_numeric(df[excel_col], errors='coerce')
            
            # Count valid (non-null) values for each variable
            csv_valid_count = csv_all.notna().sum()
            excel_valid_count = excel_all.notna().sum()
            
            # Skip if either variable has fewer than MIN_SAMPLE_SIZE valid values
            if csv_valid_count < MIN_SAMPLE_SIZE or excel_valid_count < MIN_SAMPLE_SIZE:
                skipped_insufficient += 1
                continue
            
            # Now get valid pairs (non-null in both columns) - PAIRWISE DELETION
            # This means we only use rows where both variables have values
            valid_mask = csv_all.notna() & excel_all.notna()
            csv_values = csv_all[valid_mask]
            excel_values = excel_all[valid_mask]
            n_paired = len(csv_values)
            
            # Skip if paired count does not exceed threshold
            if n_paired <= MIN_PAIRED_THRESHOLD:
                skipped_insufficient_paired += 1
                continue
            
            # Calculate Pearson correlation
            try:
                pearson_r, pearson_p = pearsonr(csv_values, excel_values)
                if np.isfinite(pearson_r) and np.isfinite(pearson_p):
                    results['pearson'].append({
                        'csv_column': csv_col,
                        'excel_column': excel_col,
                        'correlation': pearson_r,
                        'p_value': pearson_p,
                        'n_paired': n_paired,  # Number of rows where both have values
                        'n_csv': csv_valid_count,      # Number of valid values in CSV column
                        'n_excel': excel_valid_count   # Number of valid values in Excel column
                    })
            except:
                pass
            
            # Calculate Spearman correlation
            try:
                spearman_r, spearman_p = spearmanr(csv_values, excel_values)
                if np.isfinite(spearman_r) and np.isfinite(spearman_p):
                    results['spearman'].append({
                        'csv_column': csv_col,
                        'excel_column': excel_col,
                        'correlation': spearman_r,
                        'p_value': spearman_p,
                        'n_paired': n_paired,  # Number of rows where both have values
                        'n_csv': csv_valid_count,      # Number of valid values in CSV column
                        'n_excel': excel_valid_count   # Number of valid values in Excel column
                    })
            except:
                pass
            
            results['pairwise_counts'].append({
                'csv_column': csv_col,
                'excel_column': excel_col,
                'n_paired': n_paired,
                'n_csv': csv_valid_count,
                'n_excel': excel_valid_count
            })
            
            processed += 1
            if processed % 1000 == 0:
                print(f"  Processed {processed}/{total_pairs} pairs...")
    
    print(f"\nCompleted: {processed} valid pairs processed")
    print(f"  Skipped (variable has < {MIN_SAMPLE_SIZE} values): {skipped_insufficient}")
    print(f"  Skipped (n_paired <= {MIN_PAIRED_THRESHOLD}): {skipped_insufficient_paired}")
    print(f"  Pearson correlations calculated: {len(results['pearson'])}")
    print(f"  Spearman correlations calculated: {len(results['spearman'])}")
    
    return results

def create_correlation_dataframes(results):
    """
    Convert correlation results to DataFrames.
    
    Args:
        results: Dictionary with correlation results
        
    Returns:
        Tuple of (pearson_df, spearman_df)
    """
    pearson_df = pd.DataFrame(results['pearson'])
    spearman_df = pd.DataFrame(results['spearman'])
    
    # Sort by absolute correlation value
    if len(pearson_df) > 0:
        pearson_df['abs_correlation'] = pearson_df['correlation'].abs()
        pearson_df = pearson_df.sort_values('abs_correlation', ascending=False)
    
    if len(spearman_df) > 0:
        spearman_df['abs_correlation'] = spearman_df['correlation'].abs()
        spearman_df = spearman_df.sort_values('abs_correlation', ascending=False)
    
    return pearson_df, spearman_df

def save_results(pearson_df, spearman_df, output_dir):
    """
    Save correlation results to CSV files.
    
    Args:
        pearson_df: DataFrame with Pearson correlations
        spearman_df: DataFrame with Spearman correlations
        output_dir: Output directory
    """
    print("\n" + "=" * 80)
    print("Saving Results")
    print("=" * 80)
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Pearson correlations
    if len(pearson_df) > 0:
        pearson_path = os.path.join(output_dir, "correlation_pearson.csv")
        pearson_df.to_csv(pearson_path, index=False)
        print(f"\nPearson correlations saved to: {pearson_path}")
        print(f"  Total correlations: {len(pearson_df)}")
        print(f"  Significant (p < 0.05): {len(pearson_df[pearson_df['p_value'] < 0.05])}")
        print(f"  Strong (|r| > 0.5): {len(pearson_df[pearson_df['abs_correlation'] > 0.5])}")
        print(f"  Moderate (0.3 < |r| <= 0.5): {len(pearson_df[(pearson_df['abs_correlation'] > 0.3) & (pearson_df['abs_correlation'] <= 0.5)])}")
    
    # Save Spearman correlations
    if len(spearman_df) > 0:
        spearman_path = os.path.join(output_dir, "correlation_spearman.csv")
        spearman_df.to_csv(spearman_path, index=False)
        print(f"\nSpearman correlations saved to: {spearman_path}")
        print(f"  Total correlations: {len(spearman_df)}")
        print(f"  Significant (p < 0.05): {len(spearman_df[spearman_df['p_value'] < 0.05])}")
        print(f"  Strong (|r| > 0.5): {len(spearman_df[spearman_df['abs_correlation'] > 0.5])}")
        print(f"  Moderate (0.3 < |r| <= 0.5): {len(spearman_df[(spearman_df['abs_correlation'] > 0.3) & (spearman_df['abs_correlation'] <= 0.5)])}")

def create_summary_statistics(pearson_df, spearman_df, output_dir):
    """
    Create summary statistics and top correlations.
    
    Args:
        pearson_df: DataFrame with Pearson correlations
        spearman_df: DataFrame with Spearman correlations
        output_dir: Output directory
    """
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    
    import os
    
    # Top correlations
    print("\nTop 20 Pearson Correlations (by absolute value):")
    if len(pearson_df) > 0:
        top_pearson = pearson_df.head(20)
        for idx, row in top_pearson.iterrows():
            sig = "*" if row['p_value'] < 0.05 else ""
            print(f"  {row['csv_column'][:45]:45s} <-> {row['excel_column'][:35]:35s} | r={row['correlation']:7.4f} (p={row['p_value']:.4f}){sig} | n_csv={row['n_csv']}, n_excel={row['n_excel']}, n_paired={row['n_paired']}")
        
        # Save top correlations
        top_pearson_path = os.path.join(output_dir, "top_correlations_pearson.csv")
        top_pearson.to_csv(top_pearson_path, index=False)
        print(f"\n  Saved to: {top_pearson_path}")
    
    print("\nTop 20 Spearman Correlations (by absolute value):")
    if len(spearman_df) > 0:
        top_spearman = spearman_df.head(20)
        for idx, row in top_spearman.iterrows():
            sig = "*" if row['p_value'] < 0.05 else ""
            print(f"  {row['csv_column'][:45]:45s} <-> {row['excel_column'][:35]:35s} | r={row['correlation']:7.4f} (p={row['p_value']:.4f}){sig} | n_csv={row['n_csv']}, n_excel={row['n_excel']}, n_paired={row['n_paired']}")
        
        # Save top correlations
        top_spearman_path = os.path.join(output_dir, "top_correlations_spearman.csv")
        top_spearman.to_csv(top_spearman_path, index=False)
        print(f"\n  Saved to: {top_spearman_path}")

def create_visualizations(pearson_df, spearman_df, output_dir):
    """
    Create visualization plots for correlations.
    
    Args:
        pearson_df: DataFrame with Pearson correlations
        spearman_df: DataFrame with Spearman correlations
        output_dir: Output directory
    """
    print("\n" + "=" * 80)
    print("Creating Visualizations")
    print("=" * 80)
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # Distribution of correlations
    if len(pearson_df) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Pearson correlation distribution
        axes[0, 0].hist(pearson_df['correlation'], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Distribution of Pearson Correlations', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Correlation Coefficient')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].grid(True, alpha=0.3)
        
        # P-value distribution
        axes[0, 1].hist(pearson_df['p_value'], bins=50, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].set_title('Distribution of P-values (Pearson)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('P-value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='p=0.05')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Correlation vs P-value scatter
        significant = pearson_df['p_value'] < 0.05
        axes[1, 0].scatter(pearson_df.loc[~significant, 'correlation'], 
                          pearson_df.loc[~significant, 'p_value'], 
                          alpha=0.5, label='Not significant', s=20)
        axes[1, 0].scatter(pearson_df.loc[significant, 'correlation'], 
                          pearson_df.loc[significant, 'p_value'], 
                          alpha=0.7, label='Significant (p<0.05)', s=20, color='red')
        axes[1, 0].set_title('Correlation vs P-value (Pearson)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Correlation Coefficient')
        axes[1, 0].set_ylabel('P-value')
        axes[1, 0].axhline(y=0.05, color='red', linestyle='--', linewidth=1)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Top correlations bar plot
        top_n = min(20, len(pearson_df))
        top_corr = pearson_df.head(top_n)
        colors = ['red' if p < 0.05 else 'gray' for p in top_corr['p_value']]
        axes[1, 1].barh(range(top_n), top_corr['correlation'], color=colors, alpha=0.7)
        axes[1, 1].set_yticks(range(top_n))
        axes[1, 1].set_yticklabels([f"{row['csv_column'][:30]}...\n{row['excel_column'][:30]}..." 
                                    for _, row in top_corr.iterrows()], fontsize=8)
        axes[1, 1].set_title(f'Top {top_n} Pearson Correlations', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Correlation Coefficient')
        axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=1)
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        pearson_plot_path = os.path.join(output_dir, "correlation_analysis_pearson.png")
        plt.savefig(pearson_plot_path, dpi=300, bbox_inches='tight')
        print(f"\nPearson correlation plots saved to: {pearson_plot_path}")
        plt.close()
    
    # Spearman visualizations
    if len(spearman_df) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Spearman correlation distribution
        axes[0, 0].hist(spearman_df['correlation'], bins=50, edgecolor='black', alpha=0.7, color='green')
        axes[0, 0].set_title('Distribution of Spearman Correlations', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Correlation Coefficient')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].grid(True, alpha=0.3)
        
        # P-value distribution
        axes[0, 1].hist(spearman_df['p_value'], bins=50, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].set_title('Distribution of P-values (Spearman)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('P-value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='p=0.05')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Correlation vs P-value scatter
        significant = spearman_df['p_value'] < 0.05
        axes[1, 0].scatter(spearman_df.loc[~significant, 'correlation'], 
                          spearman_df.loc[~significant, 'p_value'], 
                          alpha=0.5, label='Not significant', s=20)
        axes[1, 0].scatter(spearman_df.loc[significant, 'correlation'], 
                          spearman_df.loc[significant, 'p_value'], 
                          alpha=0.7, label='Significant (p<0.05)', s=20, color='red')
        axes[1, 0].set_title('Correlation vs P-value (Spearman)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Correlation Coefficient')
        axes[1, 0].set_ylabel('P-value')
        axes[1, 0].axhline(y=0.05, color='red', linestyle='--', linewidth=1)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Top correlations bar plot
        top_n = min(20, len(spearman_df))
        top_corr = spearman_df.head(top_n)
        colors = ['red' if p < 0.05 else 'gray' for p in top_corr['p_value']]
        axes[1, 1].barh(range(top_n), top_corr['correlation'], color=colors, alpha=0.7)
        axes[1, 1].set_yticks(range(top_n))
        axes[1, 1].set_yticklabels([f"{row['csv_column'][:30]}...\n{row['excel_column'][:30]}..." 
                                    for _, row in top_corr.iterrows()], fontsize=8)
        axes[1, 1].set_title(f'Top {top_n} Spearman Correlations', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Correlation Coefficient')
        axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=1)
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        spearman_plot_path = os.path.join(output_dir, "correlation_analysis_spearman.png")
        plt.savefig(spearman_plot_path, dpi=300, bbox_inches='tight')
        print(f"Spearman correlation plots saved to: {spearman_plot_path}")
        plt.close()

def main():
    """
    Main function to run correlation analysis.
    """
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS")
    print("=" * 80)
    print("Analyzing correlations between:")
    print("  1. Post_Procedural_Performance_Metrics.csv")
    print("  2. ALL_Procedure_IDs.xlsx")
    print("=" * 80)
    
    # Load and merge data
    merged_df, csv_df, excel_df = load_data()
    
    if len(merged_df) == 0:
        print("\nERROR: No matching procedure IDs found. Cannot perform correlation analysis.")
        return
    
    # Identify numeric columns
    print("\n" + "=" * 80)
    print("Identifying Numeric Columns")
    print("=" * 80)
    
    # Get columns from original dataframes (before merge)
    csv_numeric_cols = identify_numeric_columns(csv_df, exclude_cols=['procedure_id'])
    excel_numeric_cols = identify_numeric_columns(excel_df, exclude_cols=['Procedure ID'])
    
    print(f"\nCSV numeric columns: {len(csv_numeric_cols)}")
    print(f"Excel numeric columns: {len(excel_numeric_cols)}")
    
    # Calculate correlations
    results = calculate_correlations(merged_df, csv_numeric_cols, excel_numeric_cols)
    
    # Create correlation dataframes
    pearson_df, spearman_df = create_correlation_dataframes(results)
    
    # Save results
    save_results(pearson_df, spearman_df, OUTPUT_DIR)
    
    # Create summary statistics
    create_summary_statistics(pearson_df, spearman_df, OUTPUT_DIR)
    
    # Create visualizations
    create_visualizations(pearson_df, spearman_df, OUTPUT_DIR)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  - correlation_pearson.csv: All Pearson correlations")
    print("  - correlation_spearman.csv: All Spearman correlations")
    print("  - top_correlations_pearson.csv: Top 20 Pearson correlations")
    print("  - top_correlations_spearman.csv: Top 20 Spearman correlations")
    print("  - correlation_analysis_pearson.png: Pearson correlation visualizations")
    print("  - correlation_analysis_spearman.png: Spearman correlation visualizations")
    print("=" * 80)

if __name__ == "__main__":
    main()

