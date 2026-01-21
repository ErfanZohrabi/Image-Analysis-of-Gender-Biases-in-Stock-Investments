"""
Brand Aggregation Module

Aggregates ad-level predictions to brand-level scores with:
- Multiple aggregation strategies (mean, median, trimmed mean)
- Bootstrap confidence intervals
- Distribution statistics
- Temporal tracking (if applicable)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from scipy import stats

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

from ..config import config


class BrandAggregator:
    """Aggregate ad-level gender scores to brand-level"""
    
    def __init__(self):
        """Initialize brand aggregator"""
        self.brand_scores = None
        self.aggregation_methods = config.analysis.aggregation_methods
        self.n_bootstrap = config.analysis.n_bootstrap
        self.confidence_level = config.analysis.confidence_level
    
    def aggregate_by_brand(
        self,
        predictions_df: pd.DataFrame,
        brand_column: str = 'brand',
        score_column: str = 'score'
    ) -> pd.DataFrame:
        """
        Aggregate ad-level scores to brand-level
        
        Args:
            predictions_df: DataFrame with predictions
            brand_column: Column name containing brand identifiers
            score_column: Column name containing gender scores
            
        Returns:
            DataFrame with brand-level aggregated scores
        """
        print(f"\n{'='*60}")
        print("BRAND AGGREGATION")
        print(f"{'='*60}")
        
        if brand_column not in predictions_df.columns:
            raise ValueError(f"Column '{brand_column}' not found in DataFrame")
        
        if score_column not in predictions_df.columns:
            raise ValueError(f"Column '{score_column}' not found in DataFrame")
        
        # Group by brand
        grouped = predictions_df.groupby(brand_column)[score_column]
        
        print(f"\nBrands: {len(grouped)}")
        print(f"Total ads: {len(predictions_df)}")
        print(f"Ads per brand (mean): {len(predictions_df) / len(grouped):.1f}")
        
        # Compute aggregations
        print(f"\nComputing aggregations...")
        aggregations = {}
        
        # Basic statistics
        aggregations['mean'] = grouped.mean()
        aggregations['median'] = grouped.median()
        aggregations['std'] = grouped.std()
        aggregations['count'] = grouped.count()
        
        # Trimmed mean
        if 'trimmed_mean' in self.aggregation_methods:
            trim_percent = config.analysis.trim_percent
            aggregations['trimmed_mean'] = grouped.apply(
                lambda x: stats.trim_mean(x, trim_percent) if len(x) > 2 else x.mean()
            )
        
        # Create result DataFrame
        result = pd.DataFrame(aggregations)
        result.index.name = 'brand'
        result = result.reset_index()
        
        # Add confidence intervals
        print(f"\nComputing bootstrap confidence intervals...")
        print(f"  Bootstrap samples: {self.n_bootstrap}")
        print(f"  Confidence level: {self.confidence_level}")
        
        ci_results = self._compute_confidence_intervals(
            predictions_df,
            brand_column,
            score_column
        )
        
        result = result.merge(ci_results, on='brand', how='left')
        
        # Add gender consistency metric (inverse of std)
        result['consistency'] = 1.0 / (1.0 + result['std'])
        
        # Classify brands
        result['gender_class'] = result['mean'].apply(self._classify_brand)
        
        print(f"\n{'='*60}")
        print("SUMMARY:")
        print(f"  Total brands: {len(result)}")
        print(f"\nGender classification:")
        print(result['gender_class'].value_counts())
        print(f"\n{'='*60}")
        
        self.brand_scores = result
        return result
    
    def _compute_confidence_intervals(
        self,
        df: pd.DataFrame,
        brand_column: str,
        score_column: str
    ) -> pd.DataFrame:
        """
        Compute bootstrap confidence intervals for each brand
        
        Args:
            df: DataFrame with predictions
            brand_column: Brand identifier column
            score_column: Score column
            
        Returns:
            DataFrame with CI lower and upper bounds
        """
        brands = df[brand_column].unique()
        ci_results = []
        
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        for brand in tqdm(brands, desc="Computing CIs"):
            brand_scores = df[df[brand_column] == brand][score_column].values
            
            if len(brand_scores) < 2:
                # Not enough data for bootstrap
                ci_lower = ci_upper = brand_scores[0] if len(brand_scores) == 1 else np.nan
            else:
                # Bootstrap
                bootstrap_means = []
                for _ in range(self.n_bootstrap):
                    sample = np.random.choice(brand_scores, size=len(brand_scores), replace=True)
                    bootstrap_means.append(np.mean(sample))
                
                ci_lower = np.percentile(bootstrap_means, lower_percentile)
                ci_upper = np.percentile(bootstrap_means, upper_percentile)
            
            ci_results.append({
                'brand': brand,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'ci_width': ci_upper - ci_lower
            })
        
        return pd.DataFrame(ci_results)
    
    def _classify_brand(self, score: float, threshold: float = 0.3) -> str:
        """Classify brand as masculine/feminine/neutral"""
        if score > threshold:
            return 'feminine'
        elif score < -threshold:
            return 'masculine'
        else:
            return 'neutral'
    
    def get_top_brands(
        self,
        n: int = 10,
        by: str = 'feminine'
    ) -> pd.DataFrame:
        """
        Get top N most gendered brands
        
        Args:
            n: Number of brands to return
            by: 'feminine', 'masculine', or 'neutral'
            
        Returns:
            DataFrame with top brands
        """
        if self.brand_scores is None:
            raise ValueError("No brand scores available. Run aggregate_by_brand() first.")
        
        if by == 'feminine':
            return self.brand_scores.nlargest(n, 'mean')
        elif by == 'masculine':
            return self.brand_scores.nsmallest(n, 'mean')
        elif by == 'neutral':
            return self.brand_scores.iloc[(self.brand_scores['mean'] - 0).abs().argsort()[:n]]
        else:
            raise ValueError(f"Invalid 'by' value: {by}")
    
    def filter_by_confidence(
        self,
        min_ads: int = 5,
        max_ci_width: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Filter brands by confidence criteria
        
        Args:
            min_ads: Minimum number of ads required
            max_ci_width: Maximum confidence interval width
            
        Returns:
            Filtered DataFrame
        """
        if self.brand_scores is None:
            raise ValueError("No brand scores available. Run aggregate_by_brand() first.")
        
        filtered = self.brand_scores[self.brand_scores['count'] >= min_ads].copy()
        
        if max_ci_width is not None:
            filtered = filtered[filtered['ci_width'] <= max_ci_width]
        
        print(f"\nFiltered brands: {len(filtered)} / {len(self.brand_scores)}")
        print(f"  Min ads: {min_ads}")
        if max_ci_width:
            print(f"  Max CI width: {max_ci_width}")
        
        return filtered
    
    def save_brand_scores(
        self,
        output_path: Optional[Path] = None,
        include_metadata: bool = True
    ):
        """
        Save brand scores to CSV
        
        Args:
            output_path: Output file path
            include_metadata: Whether to include aggregation metadata
        """
        if self.brand_scores is None:
            raise ValueError("No brand scores available. Run aggregate_by_brand() first.")
        
        output_path = output_path or config.paths.results_dir / "brand_scores" / "brand_gender_scores.csv"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.brand_scores.to_csv(output_path, index=False)
        print(f"\n✓ Brand scores saved to {output_path}")
        
        if include_metadata:
            metadata_path = output_path.parent / "aggregation_metadata.txt"
            with open(metadata_path, 'w') as f:
                f.write("BRAND AGGREGATION METADATA\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Aggregation methods: {', '.join(self.aggregation_methods)}\n")
                f.write(f"Bootstrap samples: {self.n_bootstrap}\n")
                f.write(f"Confidence level: {self.confidence_level}\n")
                f.write(f"Total brands: {len(self.brand_scores)}\n\n")
                f.write("Gender classification:\n")
                f.write(str(self.brand_scores['gender_class'].value_counts()) + "\n")
            
            print(f"✓ Metadata saved to {metadata_path}")
    
    def get_summary_statistics(self) -> Dict:
        """Get summary statistics of brand scores"""
        if self.brand_scores is None:
            raise ValueError("No brand scores available. Run aggregate_by_brand() first.")
        
        stats = {
            'n_brands': len(self.brand_scores),
            'score_mean': float(self.brand_scores['mean'].mean()),
            'score_std': float(self.brand_scores['mean'].std()),
            'score_min': float(self.brand_scores['mean'].min()),
            'score_max': float(self.brand_scores['mean'].max()),
            'gender_distribution': self.brand_scores['gender_class'].value_counts().to_dict(),
            'mean_ads_per_brand': float(self.brand_scores['count'].mean()),
            'median_ads_per_brand': float(self.brand_scores['count'].median()),
        }
        
        return stats


if __name__ == "__main__":
    print("Brand Aggregator module loaded successfully!")
    print("\nUsage:")
    print("  from src.analysis.brand_aggregator import BrandAggregator")
    print("  aggregator = BrandAggregator()")
    print("  brand_scores = aggregator.aggregate_by_brand(predictions_df)")
