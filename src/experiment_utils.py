import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import tempfile
import os
from typing import Tuple, Optional
from google.cloud import storage



def visualize_fare_analysis(
        df: pd.DataFrame, 
        save_path: Optional[str] = None, 
        visual_name: str = 'fare_analysis',
        run_name: str = 'test_run',
        bucket_client: storage.Bucket = None
    ):
    """
    Analyze prediction errors by trip cost brackets.

    Args:
        df: DataFrame with columns y_actual, y_pred
        save_path: Optional path to save figure as PNG

    Returns:
        Tuple of (figure, file_path) for logging to Vertex AI
    """
    df = df.copy()
    df['prediction_error'] = df['y_actual'] - df['y_pred']
    bins = [0, 15, 30, 50, 70, float('inf')]
    labels = ['$0-$15', '$15-$30', '$30-$50', '$50-$70', '$70+']
    df['trip_cost_bucket'] = pd.cut(df['y_actual'], bins=bins, labels=labels)
    summary = df.groupby('trip_cost_bucket', observed=False).agg(
        MAE_Dollars=('prediction_error', 'mean'),
        Sample_Count=('y_actual', 'count')
    ).reset_index()
    summary['MAE_Dollars'] = summary['MAE_Dollars'].fillna(0.0)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Primary Axis: MAE (Left side bars)
    sns.lineplot(data=summary, x='trip_cost_bucket', y='MAE_Dollars',
                 color='#D0021B', marker='o', markersize=8, sort=False, ax=ax1, linewidth=2.5)
    ax1.set_ylabel('Mean Absolute Error (USD)', color='#D0021B',
                   fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#D0021B')
    ax1.set_xlabel('Trip Cost Snapshot Bracket', fontsize=12, labelpad=10)

    # Secondary Axis: Sample Volume (Right side line)
    ax2 = ax1.twinx()
    sns.barplot(data=summary, x='trip_cost_bucket',
                y='Sample_Count',  alpha=0.7, color='#4A90E2', ax=ax2)
    ax2.set_ylabel('Available Test Records (Log Scale)',
                   color='#4A90E2', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#4A90E2')
    ax2.set_yscale('log')

    plt.title("Operational Confidence: MAE vs. Snapshot Data Volume",
              fontsize=14, pad=15, fontweight='bold')
    plt.tight_layout()

    # Save figure if path provided
    if save_path is None:
        save_path = os.path.join(tempfile.gettempdir(), f'{visual_name}.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    if os.path.exists(save_path):
        blob = bucket_client.blob(f"artifacts/{run_name}/{visual_name}.png")
        blob.upload_from_filename(save_path)
        print(f"Done upload. {visual_name}")
    plt.close(fig)



def visualize_trip_analysis(       
        df: pd.DataFrame, 
        save_path: Optional[str] = None, 
        visual_name: str = 'trip_analysis',
        run_name: str = 'test_run',
        bucket_client: storage.Bucket = None
    ):

    """
    Analyze prediction errors by trip distance brackets.

    Args:
        df: DataFrame with columns y_actual, y_pred, trip_miles
        save_path: Optional path to save figure as PNG

    Returns:
        Tuple of (figure, file_path) for logging to Vertex AI
    """
    df = df.copy()
    df['prediction_error'] = df['y_actual'] - df['y_pred']
    bins = [0, 5, 10, 15, 20, float('inf')]
    labels = ['0-5 miles', '5-10 miles',
              '10-15 miles', '15-20 miles', '20+ miles']
    df['trip_miles_bucket'] = pd.cut(
        df['trip_miles'], bins=bins, labels=labels)
    summary = df.groupby('trip_miles_bucket', observed=False).agg(
        MAE_Dollars=('prediction_error', 'mean'),
        Sample_Count=('y_actual', 'count')
    ).reset_index()
    summary['MAE_Dollars'] = summary['MAE_Dollars'].fillna(0.0)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Primary Axis: MAE (Left side bars)
    sns.lineplot(data=summary, x='trip_miles_bucket', y='MAE_Dollars',
                 color='#D0021B', marker='o', markersize=8, sort=False, ax=ax1, linewidth=2.5)
    ax1.set_ylabel('Mean Absolute Error (USD)', color='#D0021B',
                   fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#D0021B')
    ax1.set_xlabel('Trip Miles Snapshot Bracket', fontsize=12, labelpad=10)

    # Secondary Axis: Sample Volume (Right side line)
    ax2 = ax1.twinx()
    sns.barplot(data=summary, x='trip_miles_bucket',
                y='Sample_Count',  alpha=0.7, color='#4A90E2', ax=ax2)
    ax2.set_ylabel('Available Test Records (Log Scale)',
                   color='#4A90E2', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#4A90E2')

    plt.title("Operational Confidence: MAE vs. Snapshot Data Volume",
              fontsize=14, pad=15, fontweight='bold')
    plt.tight_layout()

    # Save figure if path provided
    if save_path is None:
        save_path = os.path.join(tempfile.gettempdir(), f'{visual_name}.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    if os.path.exists(save_path):
        blob = bucket_client.blob(f"artifacts/{run_name}/{visual_name}.png")
        blob.upload_from_filename(save_path)
        print(f"Done upload. {visual_name}")
    plt.close(fig)


def visual_decile_table_image(
        df: pd.DataFrame, 
        save_path: Optional[str] = None, 
        visual_name: str = 'decile_chart',
        run_name: str = 'test_run',
        bucket_client: storage.Bucket = None
    ):
    """
    Create decile analysis visualization showing model performance across prediction quantiles.

    Args:
        df: DataFrame with columns y_actual, y_pred
        save_path: Optional path to save figure as PNG

    Returns:
        Tuple of (figure, file_path) for logging to Vertex AI
    """
    df = df.copy()
    df['prediction_error'] = df['y_actual'] - df['y_pred']
    df['absolute_error'] = np.abs(df['prediction_error'])

    # Create deciles based on predicted values
    df['pred_decile'] = pd.qcut(
        df['y_pred'], q=10, labels=False, duplicates='drop') + 1

    decile_summary = df.groupby('pred_decile', observed=True).agg(
        Avg_Actual=('y_actual', 'mean'),
        Avg_Pred=('y_pred', 'mean'),
        MAE=('absolute_error', 'mean'),
        RMSE=('prediction_error', lambda x: np.sqrt((x**2).mean())),
        Sample_Count=('y_actual', 'count'),
        Error_Std=('prediction_error', 'std')
    ).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance by Prediction Decile',
                 fontsize=16, fontweight='bold', y=1.00)

    # Plot 1: Actual vs Predicted
    ax1 = axes[0, 0]
    ax1.plot(decile_summary['pred_decile'], decile_summary['Avg_Actual'],
             marker='o', label='Actual', linewidth=2, markersize=6)
    ax1.plot(decile_summary['pred_decile'], decile_summary['Avg_Pred'],
             marker='s', label='Predicted', linewidth=2, markersize=6)
    ax1.set_xlabel('Decile', fontweight='bold')
    ax1.set_ylabel('Average Tip Amount ($)', fontweight='bold')
    ax1.set_title('Actual vs Predicted Tips by Decile')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: MAE across deciles
    ax2 = axes[0, 1]
    colors = ['#D0021B' if mae > decile_summary['MAE'].mean(
    ) else '#4A90E2' for mae in decile_summary['MAE']]
    ax2.bar(decile_summary['pred_decile'],
            decile_summary['MAE'], color=colors, alpha=0.7)
    ax2.axhline(y=decile_summary['MAE'].mean(
    ), color='red', linestyle='--', label='Mean MAE', linewidth=2)
    ax2.set_xlabel('Decile', fontweight='bold')
    ax2.set_ylabel('MAE ($)', fontweight='bold')
    ax2.set_title('Mean Absolute Error by Decile')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Plot 3: RMSE across deciles
    ax3 = axes[1, 0]
    ax3.plot(decile_summary['pred_decile'], decile_summary['RMSE'],
             marker='D', color='#F5A623', linewidth=2, markersize=6)
    ax3.fill_between(decile_summary['pred_decile'], decile_summary['RMSE'] - decile_summary['Error_Std'],
                     decile_summary['RMSE'] + decile_summary['Error_Std'], alpha=0.2, color='#F5A623')
    ax3.set_xlabel('Decile', fontweight='bold')
    ax3.set_ylabel('RMSE ($)', fontweight='bold')
    ax3.set_title('RMSE with Error Std Dev by Decile')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Sample count
    ax4 = axes[1, 1]
    ax4.bar(decile_summary['pred_decile'],
            decile_summary['Sample_Count'], color='#7ED321', alpha=0.7)
    ax4.set_xlabel('Decile', fontweight='bold')
    ax4.set_ylabel('Sample Count', fontweight='bold')
    ax4.set_title('Number of Test Samples by Decile')
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure if path provided
    if save_path is None:
        save_path = os.path.join(tempfile.gettempdir(), f'{visual_name}.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    if os.path.exists(save_path):
        blob = bucket_client.blob(f"artifacts/{run_name}/{visual_name}.png")
        blob.upload_from_filename(save_path)
        print(f"Done upload. {visual_name}")
    plt.close(fig)
