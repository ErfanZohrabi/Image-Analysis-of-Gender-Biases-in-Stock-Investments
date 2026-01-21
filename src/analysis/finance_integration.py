"""
Finance Integration Module

Integrates brand gender scores with financial data for regression analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import statsmodels.api as sm
    from statsmodels.regression.linear_model import OLS
    from linearmodels.panel import PanelOLS
    HAS_STATS = True
except ImportError:
    HAS_STATS = False
    print("Note: statsmodels/linearmodels not installed. Install with: pip install statsmodels linearmodels")


class FinanceIntegrator:
    """Integrates brand scores with finance data"""
    
    def __init__(self):
        """Initialize finance integrator"""
        self.brand_scores = None
        self.holdings_data = None
        self.merged_data = None
    
    def load_brand_scores(self, filepath: Path) -> pd.DataFrame:
        """Load brand gender scores"""
        self.brand_scores = pd.read_csv(filepath)
        print(f"✓ Loaded brand scores: {len(self.brand_scores)} brands")
        return self.brand_scores
    
    def load_holdings_data(self, filepath: Path) -> pd.DataFrame:
        """
        Load holdings/fund manager data
        
        Expected columns:
        - fund_id, manager_id, ticker, brand, date
        - holdings_value, portfolio_weight, flows
        - manager_gender (optional), fund_size, etc.
        """
        self.holdings_data = pd.read_csv(filepath)
        print(f"✓ Loaded holdings data: {len(self.holdings_data)} records")
        return self.holdings_data
    
    def merge_data(
        self,
        brand_scores_df: Optional[pd.DataFrame] = None,
        holdings_df: Optional[pd.DataFrame] = None,
        merge_on: str = 'brand'
    ) -> pd.DataFrame:
        """
        Merge brand scores with holdings data
        
        Args:
            brand_scores_df: Brand scores DataFrame
            holdings_df: Holdings DataFrame
            merge_on: Column to merge on
            
        Returns:
            Merged DataFrame
        """
        brand_scores_df = brand_scores_df or self.brand_scores
        holdings_df = holdings_df or self.holdings_data
        
        if brand_scores_df is None or holdings_df is None:
            raise ValueError("Both datasets must be loaded")
        
        # Merge
        self.merged_data = holdings_df.merge(
            brand_scores_df[['brand', 'mean', 'std', 'count', 'ci_width', 'gender_class']],
            on=merge_on,
            how='inner'
        )
        
        # Rename for clarity
        self.merged_data = self.merged_data.rename(columns={
            'mean': 'brand_gender_score',
            'std': 'brand_gender_std',
            'count': 'brand_n_ads',
            'ci_width': 'brand_score_uncertainty'
        })
        
        coverage = len(self.merged_data) / len(holdings_df) * 100
        
        print(f"\n✓ Merged data:")
        print(f"  Holdings records: {len(holdings_df)}")
        print(f"  Matched records: {len(self.merged_data)}")
        print(f"  Coverage: {coverage:.1f}%")
        
        return self.merged_data
    
    def run_baseline_regression(
        self,
        outcome_var: str = 'portfolio_weight',
        controls: Optional[List[str]] = None
    ) -> Dict:
        """
        Run baseline OLS regression
        
        Args:
            outcome_var: Dependent variable
            controls: List of control variables
            
        Returns:
            Regression results dictionary
        """
        if not HAS_STATS:
            raise RuntimeError("statsmodels not installed")
        
        if self.merged_data is None:
            raise ValueError("Data not merged. Call merge_data() first.")
        
        print(f"\n{'='*60}")
        print("BASELINE REGRESSION ANALYSIS")
        print(f"{'='*60}")
        print(f"Outcome: {outcome_var}")
        
        # Prepare data
        df = self.merged_data.dropna(subset=[outcome_var, 'brand_gender_score'])
        
        # Independent variables
        X_vars = ['brand_gender_score']
        if controls:
            X_vars.extend(controls)
            print(f"Controls: {', '.join(controls)}")
        
        X = df[X_vars]
        y = df[outcome_var]
        
        # Add constant
        X = sm.add_constant(X)
        
        # Run regression
        model = OLS(y, X)
        results = model.fit()
        
        print(f"\n{results.summary()}")
        
        # Extract key results
        brand_coef = results.params['brand_gender_score']
        brand_pvalue = results.pvalues['brand_gender_score']
        
        output = {
            'n_obs': int(results.nobs),
            'r_squared': float(results.rsquared),
            'adj_r_squared': float(results.rsquared_adj),
            'brand_gender_coef': float(brand_coef),
            'brand_gender_pvalue': float(brand_pvalue),
            'brand_gender_significant': bool(brand_pvalue < 0.05)
        }
        
        print(f"\n{'='*60}")
        print("KEY FINDINGS:")
        print(f"  Brand gender coefficient: {brand_coef:.6f}")
        print(f"  P-value: {brand_pvalue:.4f}")
        print(f"  Significant (p<0.05): {'Yes' if output['brand_gender_significant'] else 'No'}")
        print(f"  R-squared: {results.rsquared:.4f}")
        print(f"{'='*60}")
        
        return output
    
    def create_sample_finance_data(
        self,
        brand_scores: pd.DataFrame,
        n_funds: int = 50,
        n_periods: int = 12,
        output_path: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Create sample finance data for demonstration
        
        Args:
            brand_scores: Brand scores DataFrame
            n_funds: Number of funds to simulate
            n_periods: Number of time periods
            output_path: Optional path to save
            
        Returns:
            Simulated holdings DataFrame
        """
        print(f"\nCreating sample finance data...")
        print(f"  Funds: {n_funds}")
        print(f"  Periods: {n_periods}")
        print(f"  Brands: {len(brand_scores)}")
        
        records = []
        
        for fund_id in range(n_funds):
            # Random manager characteristics
            manager_gender = np.random.choice(['M', 'F'])
            fund_size = np.random.lognormal(15, 2)  # Log-normal distribution
            
            for period in range(n_periods):
                # Each fund holds random subset of brands
                n_holdings = np.random.randint(5, 15)
                held_brands = np.random.choice(
                    brand_scores['brand'].values,
                    size=min(n_holdings, len(brand_scores)),
                    replace=False
                )
                
                for brand in held_brands:
                    brand_row = brand_scores[brand_scores['brand'] == brand].iloc[0]
                    
                    # Simulate holding data with some correlation to brand gender
                    gender_score = brand_row['mean']
                    
                    # Portfolio weight (with gender bias)
                    base_weight = np.random.exponential(0.02)
                    if manager_gender == 'F':
                        # Female managers might have slight bias toward feminine brands
                        gender_effect = gender_score * 0.005
                    else:
                        gender_effect = -gender_score * 0.003
                    
                    portfolio_weight = max(0.001, base_weight + gender_effect + np.random.normal(0, 0.005))
                    
                    records.append({
                        'fund_id': f'F{fund_id:03d}',
                        'manager_id': f'M{fund_id:03d}',
                        'manager_gender': manager_gender,
                        'period': period,
                        'brand': brand,
                        'ticker': brand_row.get('ticker', f'TICK{fund_id}'),
                        'portfolio_weight': portfolio_weight,
                        'holdings_value': portfolio_weight * fund_size,
                        'fund_size': fund_size,
                        'flows': np.random.normal(0, fund_size * 0.1)
                    })
        
        df = pd.DataFrame(records)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"\n✓ Sample data saved to {output_path}")
        
        print(f"\n✓ Created {len(df)} holding records")
        
        return df


if __name__ == "__main__":
    print("Finance Integration module loaded successfully!")
    print("\nUsage:")
    print("  from src.analysis.finance_integration import FinanceIntegrator")
    print("  integrator = FinanceIntegrator()")
    print("  integrator.load_brand_scores('path/to/scores.csv')")
