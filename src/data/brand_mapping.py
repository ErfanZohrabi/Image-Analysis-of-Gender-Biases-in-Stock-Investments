"""
Brand Mapping Utilities

Handles mapping between different levels:
- Ad → Brand
- Brand → Company/Ticker
- OCR-based brand extraction from images (optional)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re
from PIL import Image

try:
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False
    print("Note: pytesseract not available. OCR features disabled.")


class BrandMapper:
    """Handles brand mapping and extraction"""
    
    def __init__(self):
        """Initialize brand mapper"""
        self.ad_to_brand = {}
        self.brand_to_ticker = {}
        self.brand_aliases = {}
    
    def load_ad_brand_mapping(self, filepath: Path) -> pd.DataFrame:
        """
        Load mapping from ads to brands
        
        Args:
            filepath: Path to CSV with 'ad_id' and 'brand' columns
            
        Returns:
            DataFrame with mappings
        """
        df = pd.read_csv(filepath)
        
        if 'ad_id' not in df.columns or 'brand' not in df.columns:
            raise ValueError("CSV must contain 'ad_id' and 'brand' columns")
        
        self.ad_to_brand = dict(zip(df['ad_id'], df['brand']))
        
        print(f"✓ Loaded {len(self.ad_to_brand)} ad→brand mappings")
        return df
    
    def load_brand_ticker_mapping(self, filepath: Path) -> pd.DataFrame:
        """
        Load mapping from brands to stock tickers
        
        Args:
            filepath: Path to CSV with 'brand' and 'ticker' columns
            
        Returns:
            DataFrame with mappings
        """
        df = pd.read_csv(filepath)
        
        if 'brand' not in df.columns or 'ticker' not in df.columns:
            raise ValueError("CSV must contain 'brand' and 'ticker' columns")
        
        self.brand_to_ticker = dict(zip(df['brand'], df['ticker']))
        
        print(f"✓ Loaded {len(self.brand_to_ticker)} brand→ticker mappings")
        return df
    
    def normalize_brand_name(self, brand: str) -> str:
        """
        Normalize brand name for matching
        
        Args:
            brand: Raw brand name
            
        Returns:
            Normalized brand name
        """
        # Convert to lowercase
        brand = brand.lower().strip()
        
        # Remove common suffixes
        suffixes = [' inc', ' inc.', ' llc', ' ltd', ' corporation', ' corp', ' corp.']
        for suffix in suffixes:
            if brand.endswith(suffix):
                brand = brand[:-len(suffix)].strip()
        
        # Remove special characters except spaces
        brand = re.sub(r'[^\w\s]', '', brand)
        
        # Collapse multiple spaces
        brand = re.sub(r'\s+', ' ', brand)
        
        return brand
    
    def add_brand_alias(self, canonical: str, alias: str):
        """
        Add an alias for a brand name
        
        Args:
            canonical: Canonical brand name
            alias: Alternative name/spelling
        """
        if canonical not in self.brand_aliases:
            self.brand_aliases[canonical] = set()
        
        self.brand_aliases[canonical].add(alias.lower())
    
    def resolve_brand(self, brand: str) -> str:
        """
        Resolve brand name to canonical form
        
        Args:
            brand: Input brand name
            
        Returns:
            Canonical brand name
        """
        normalized = self.normalize_brand_name(brand)
        
        # Check aliases
        for canonical, aliases in self.brand_aliases.items():
            if normalized in aliases or normalized == canonical.lower():
                return canonical
        
        # Return normalized if no alias found
        return normalized.title()
    
    def extract_brand_from_image(self, image: Image.Image) -> Optional[str]:
        """
        Extract brand name from image using OCR
        
        Args:
            image: PIL Image
            
        Returns:
            Extracted brand name or None
        """
        if not HAS_OCR:
            raise RuntimeError("pytesseract not installed. Install with: pip install pytesseract")
        
        try:
            # Extract text
            text = pytesseract.image_to_string(image)
            
            # Simple brand extraction (you'd want more sophisticated logic)
            # This is a placeholder
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            if lines:
                # Return first substantial line as potential brand
                return lines[0]
            
            return None
            
        except Exception as e:
            print(f"OCR error: {e}")
            return None
    
    def create_mapping_coverage_report(
        self,
        predictions_df: pd.DataFrame,
        brand_column: str = 'brand'
    ) -> Dict:
        """
        Generate report on mapping coverage
        
        Args:
            predictions_df: DataFrame with predictions
            brand_column: Column containing brand names
            
        Returns:
            Coverage statistics
        """
        total_ads = len(predictions_df)
        
        # Brand coverage
        has_brand = predictions_df[brand_column].notna().sum()
        brand_coverage = has_brand / total_ads if total_ads > 0 else 0
        
        # Unique brands
        unique_brands = predictions_df[brand_column].nunique()
        
        # Ticker coverage (if mapping exists)
        ticker_coverage = 0
        brands_with_ticker = 0
        
        if self.brand_to_ticker:
            brands_in_data = set(predictions_df[brand_column].dropna().unique())
            brands_with_ticker = sum(1 for b in brands_in_data if b in self.brand_to_ticker)
            ticker_coverage = brands_with_ticker / len(brands_in_data) if brands_in_data else 0
        
        report = {
            'total_ads': total_ads,
            'ads_with_brand': has_brand,
            'brand_coverage': brand_coverage,
            'unique_brands': unique_brands,
            'brands_with_ticker': brands_with_ticker,
            'ticker_coverage': ticker_coverage
        }
        
        return report
    
    def print_coverage_report(self, report: Dict):
        """Print coverage report in readable format"""
        print("\n" + "="*60)
        print("BRAND MAPPING COVERAGE REPORT")
        print("="*60)
        print(f"Total ads: {report['total_ads']}")
        print(f"Ads with brand: {report['ads_with_brand']} ({report['brand_coverage']:.1%})")
        print(f"Unique brands: {report['unique_brands']}")
        print(f"Brands with ticker: {report['brands_with_ticker']} ({report['ticker_coverage']:.1%})")
        print("="*60)
    
    def export_mappings(self, output_dir: Path):
        """Export all mappings to CSV files"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Ad to brand
        if self.ad_to_brand:
            ad_brand_df = pd.DataFrame([
                {'ad_id': k, 'brand': v} for k, v in self.ad_to_brand.items()
            ])
            ad_brand_path = output_dir / 'ad_to_brand.csv'
            ad_brand_df.to_csv(ad_brand_path, index=False)
            print(f"✓ Saved ad→brand mapping to {ad_brand_path}")
        
        # Brand to ticker
        if self.brand_to_ticker:
            brand_ticker_df = pd.DataFrame([
                {'brand': k, 'ticker': v} for k, v in self.brand_to_ticker.items()
            ])
            brand_ticker_path = output_dir / 'brand_to_ticker.csv'
            brand_ticker_df.to_csv(brand_ticker_path, index=False)
            print(f"✓ Saved brand→ticker mapping to {brand_ticker_path}")
        
        # Aliases
        if self.brand_aliases:
            alias_records = []
            for canonical, aliases in self.brand_aliases.items():
                for alias in aliases:
                    alias_records.append({'canonical_brand': canonical, 'alias': alias})
            
            alias_df = pd.DataFrame(alias_records)
            alias_path = output_dir / 'brand_aliases.csv'
            alias_df.to_csv(alias_path, index=False)
            print(f"✓ Saved brand aliases to {alias_path}")


def create_sample_mappings(output_dir: Path):
    """
    Create sample mapping files for demonstration
    
    Args:
        output_dir: Directory to save sample files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample brand→ticker mapping
    sample_brands = pd.DataFrame({
        'brand': [
            'Nike', 'Adidas', 'Coca-Cola', 'Pepsi', 'Apple',
            'Samsung', 'Toyota', 'Ford', 'Chanel', 'Dior',
            'L\'Oreal', 'Gillette', 'Old Spice', 'Dove', 'Axe'
        ],
        'ticker': [
            'NKE', 'ADDYY', 'KO', 'PEP', 'AAPL',
            'SSNLF', 'TM', 'F', 'CHDRF', 'CDI.PA',
            'OR', 'PG', 'PG', 'UL', 'UL'
        ],
        'sector': [
            'Apparel', 'Apparel', 'Beverages', 'Beverages', 'Technology',
            'Technology', 'Automotive', 'Automotive', 'Luxury', 'Luxury',
            'Cosmetics', 'Personal Care', 'Personal Care', 'Personal Care', 'Personal Care'
        ]
    })
    
    sample_path = output_dir / 'sample_brand_ticker_mapping.csv'
    sample_brands.to_csv(sample_path, index=False)
    print(f"✓ Created sample brand→ticker mapping at {sample_path}")
    
    return sample_path


if __name__ == "__main__":
    print("Brand Mapper module loaded successfully!")
    print("\nUsage:")
    print("  from src.data.brand_mapping import BrandMapper")
    print("  mapper = BrandMapper()")
    print("  mapper.load_brand_ticker_mapping('path/to/mapping.csv')")
    
    # Create sample mappings
    print("\nCreating sample mappings...")
    create_sample_mappings(Path('data'))
