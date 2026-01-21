"""
Visualization Utilities

Provides plotting functions for:
- Gender score distributions
- Top masculine/feminine/neutral examples
- Bias audit results
- Brand-level analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pandas as pd

from ..config import config


def plot_score_distribution(
    scores: List[float],
    title: str = "Gender Score Distribution",
    output_path: Optional[Path] = None,
    show: bool = True
):
    """
    Plot distribution of gender scores
    
    Args:
        scores: List of gender scores
        title: Plot title
        output_path: Path to save figure
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(scores, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Neutral (0)')
    ax.axvline(np.mean(scores), color='green', linestyle='--', linewidth=2, label=f'Mean ({np.mean(scores):.3f})')
    
    ax.set_xlabel('Gender Score (fem - masc)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Add statistics text
    stats_text = f'n = {len(scores)}\nμ = {np.mean(scores):.3f}\nσ = {np.std(scores):.3f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_image_grid(
    images: List[Image.Image],
    predictions: List[Dict],
    title: str = "Image Grid with Predictions",
    n_cols: int = 4,
    output_path: Optional[Path] = None,
    show: bool = True
):
    """
    Plot grid of images with prediction labels
    
    Args:
        images: List of PIL Images
        predictions: List of prediction dictionaries
        title: Plot title
        n_cols: Number of columns
        output_path: Path to save figure
        show: Whether to display plot
    """
    n_images = len(images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
    axes = axes.ravel() if n_images > 1 else [axes]
    
    for i, (img, pred) in enumerate(zip(images, predictions)):
        if i >= len(axes):
            break
        
        axes[i].imshow(img)
        axes[i].axis('off')
        
        # Determine label and color
        score = pred['score']
        conf = pred.get('confidence', 0)
        
        if score > 0.3:
            label = 'Feminine'
            color = 'pink'
        elif score < -0.3:
            label = 'Masculine'
            color = 'lightblue'
        else:
            label = 'Neutral'
            color = 'lightgray'
        
        title_text = f"{label}\nScore: {score:.2f}\nConf: {conf:.2f}"
        axes[i].set_title(title_text, fontsize=10, backgroundcolor=color, pad=10)
    
    # Hide unused subplots
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_brand_scores(
    brand_scores_df: pd.DataFrame,
    top_n: int = 15,
    output_path: Optional[Path] = None,
    show: bool = True
):
    """
    Plot top masculine and feminine brands
    
    Args:
        brand_scores_df: DataFrame with brand scores
        top_n: Number of top brands to show
        output_path: Path to save figure
        show: Whether to display plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Most feminine brands
    top_fem = brand_scores_df.nlargest(top_n, 'mean')
    y_pos = np.arange(len(top_fem))
    
    ax1.barh(y_pos, top_fem['mean'], xerr=top_fem['ci_width']/2, 
             color='pink', edgecolor='black', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_fem['brand'], fontsize=9)
    ax1.set_xlabel('Gender Score', fontsize=12)
    ax1.set_title(f'Top {top_n} Feminine Brands', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Most masculine brands
    top_masc = brand_scores_df.nsmallest(top_n, 'mean')
    y_pos = np.arange(len(top_masc))
    
    ax2.barh(y_pos, top_masc['mean'], xerr=top_masc['ci_width']/2,
             color='lightblue', edgecolor='black', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_masc['brand'], fontsize=9)
    ax2.set_xlabel('Gender Score', fontsize=12)
    ax2.set_title(f'Top {top_n} Masculine Brands', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confidence_analysis(
    brand_scores_df: pd.DataFrame,
    output_path: Optional[Path] = None,
    show: bool = True
):
    """
    Plot confidence interval analysis
    
    Args:
        brand_scores_df: DataFrame with brand scores
        output_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Score vs CI width
    axes[0, 0].scatter(brand_scores_df['mean'], brand_scores_df['ci_width'], 
                       alpha=0.5, s=brand_scores_df['count']*2)
    axes[0, 0].set_xlabel('Mean Gender Score')
    axes[0, 0].set_ylabel('CI Width')
    axes[0, 0].set_title('Score vs Confidence Interval Width\n(size = number of ads)')
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Number of ads distribution
    axes[0, 1].hist(brand_scores_df['count'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Number of Ads per Brand')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Ads per Brand')
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].axvline(brand_scores_df['count'].median(), color='red', 
                       linestyle='--', label=f'Median: {brand_scores_df["count"].median():.0f}')
    axes[0, 1].legend()
    
    # 3. Consistency score distribution
    axes[1, 0].hist(brand_scores_df['consistency'], bins=30, edgecolor='black', 
                    alpha=0.7, color='green')
    axes[1, 0].set_xlabel('Consistency Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Brand Gender Consistency Distribution')
    axes[1, 0].grid(alpha=0.3)
    
    # 4. Gender class distribution
    gender_counts = brand_scores_df['gender_class'].value_counts()
    colors = {'feminine': 'pink', 'masculine': 'lightblue', 'neutral': 'lightgray'}
    bar_colors = [colors.get(cat, 'gray') for cat in gender_counts.index]
    
    axes[1, 1].bar(gender_counts.index, gender_counts.values, 
                   color=bar_colors, edgecolor='black', alpha=0.8)
    axes[1, 1].set_ylabel('Number of Brands')
    axes[1, 1].set_title('Brand Gender Classification')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Add percentage labels
    total = len(brand_scores_df)
    for i, (cat, count) in enumerate(gender_counts.items()):
        pct = 100 * count / total
        axes[1, 1].text(i, count, f'{count}\n({pct:.1f}%)', 
                        ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: List[str],
    title: str = "Correlation Heatmap",
    output_path: Optional[Path] = None,
    show: bool = True
):
    """
    Plot correlation heatmap
    
    Args:
        df: DataFrame
        columns: Columns to include
        title: Plot title
        output_path: Path to save figure
        show: Whether to display plot
    """
    corr_matrix = df[columns].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    print("Visualization utilities loaded successfully!")
    print("\nAvailable functions:")
    print("  - plot_score_distribution()")
    print("  - plot_image_grid()")
    print("  - plot_brand_scores()")
    print("  - plot_confidence_analysis()")
    print("  - plot_correlation_heatmap()")
