"""
Demo Script: Complete Gender Bias Analysis Pipeline

Demonstrates the full workflow from data loading to brand scoring.
This is a complete end-to-end example using the system.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.append('src')

from src.config import config
from src.data.data_loader import AdImageNetLoader
from src.data.brand_mapping import BrandMapper, create_sample_mappings
from src.models.clip_baseline import CLIPGenderClassifier
from src.audit.bias_audit import BiasAuditor
from src.analysis.brand_aggregator import BrandAggregator
from src.utils.visualization import (
    plot_score_distribution,
    plot_brand_scores,
    plot_confidence_analysis
)


def main():
    """Run complete pipeline demonstration"""
    
    print("="*70)
    print("GENDER BIAS ANALYSIS SYSTEM - COMPLETE DEMO")
    print("="*70)
    print()
    
    # Step 1: Configuration
    print("[1/8] Loading Configuration...")
    config.print_config()
    print()
    
    # Step 2: Initialize Components
    print("[2/8] Initializing Components...")
    print("  - Creating data loader")
    loader = AdImageNetLoader()
    
    print("  - Creating CLIP classifier")
    classifier = CLIPGenderClassifier()
    
    print("  - Creating brand mapper")
    mapper = BrandMapper()
    
    print("  - Creating bias auditor")
    auditor = BiasAuditor(classifier)
    
    print("  - Creating brand aggregator")
    aggregator = BrandAggregator()
    
    print("✓ All components initialized")
    print()
    
    # Step 3: Try to Load Dataset (will fail if not available, use mock data)
    print("[3/8] Loading Dataset...")
    try:
        dataset = loader.load()
        print("✓ AdImageNet loaded successfully")
        use_real_data = True
    except Exception as e:
        print(f"Note: Could not load AdImageNet ({e})")
        print("Using mock data for demonstration...")
        use_real_data = False
    print()
    
    # Step 4: Generate Sample Predictions
    print("[4/8] Generating Gender Predictions...")
    
    if use_real_data:
        # Use real data
        n_sample = min(100, len(dataset))
        print(f"  Processing {n_sample} real images...")
        sample_images = loader.get_sample_images(n=n_sample)
    else:
        # Create mock data
        print("  Creating mock test images...")
        n_sample = 50
        sample_images = []
        for i in range(n_sample):
            # Create colored test images
            from PIL import Image
            color = (
                np.random.randint(100, 255),
                np.random.randint(100, 255),
                np.random.randint(100, 255)
            )
            img = Image.new('RGB', (224, 224), color=color)
            sample_images.append(img)
    
    # Get predictions
    print(f"  Running CLIP classifier on {len(sample_images)} images...")
    predictions = classifier.predict_batch(sample_images, show_progress=True)
    
    # Create DataFrame
    predictions_df = pd.DataFrame(predictions)
    predictions_df['image_id'] = range(len(predictions_df))
    
    # Add mock brands
    n_brands = 15
    mock_brands = [
        'Nike', 'Adidas', 'Chanel', 'Dior', 'L\'Oreal',
        'Gillette', 'Old Spice', 'Dove', 'Axe', 'Victoria\'s Secret',
        'Ford', 'Toyota', 'Apple', 'Samsung', 'Coca-Cola'
    ]
    predictions_df['brand'] = np.random.choice(mock_brands, size=len(predictions_df))
    
    print(f"✓ Generated {len(predictions_df)} predictions")
    print()
    
    # Step 5: Bias Auditing (sample)
    print("[5/8] Running Bias Audit (sample)...")
    
    # Run on subset
    audit_sample = min(30, len(sample_images))
    audit_images = sample_images[:audit_sample]
    
    print(f"  Face blur test ({audit_sample} images)...")
    face_results = auditor.face_blur_test(audit_images, blur_kernel=99)
    
    print(f"  Grayscale test ({audit_sample} images)...")
    gray_results = auditor.grayscale_test(audit_images)
    
    print("  Generating audit visualizations...")
    auditor.visualize_audit_results()
    
    print("✓ Bias audit complete")
    print()
    
    # Step 6: Brand Aggregation
    print("[6/8] Aggregating to Brand Level...")
    brand_scores = aggregator.aggregate_by_brand(
        predictions_df,
        brand_column='brand',
        score_column='score'
    )
    
    print("\nTop 5 Feminine Brands:")
    top_fem = aggregator.get_top_brands(n=5, by='feminine')
    print(top_fem[['brand', 'mean', 'count', 'ci_lower', 'ci_upper']])
    
    print("\nTop 5 Masculine Brands:")
    top_masc = aggregator.get_top_brands(n=5, by='masculine')
    print(top_masc[['brand', 'mean', 'count', 'ci_lower', 'ci_upper']])
    
    print()
    
    # Step 7: Visualizations
    print("[7/8] Creating Visualizations...")
    
    print("  - Score distribution plot")
    plot_score_distribution(
        predictions_df['score'].tolist(),
        title='Ad-Level Gender Score Distribution',
        output_path='results/visualizations/demo_score_distribution.png',
        show=False
    )
    
    print("  - Brand scores plot")
    plot_brand_scores(
        brand_scores,
        top_n=10,
        output_path='results/visualizations/demo_brand_scores.png',
        show=False
    )
    
    print("  - Confidence analysis plot")
    plot_confidence_analysis(
        brand_scores,
        output_path='results/visualizations/demo_confidence_analysis.png',
        show=False
    )
    
    print("✓ Visualizations saved to results/visualizations/")
    print()
    
    # Step 8: Export Results
    print("[8/8] Exporting Results...")
    
    # Save predictions
    pred_path = Path('results/predictions/demo_predictions.csv')
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(pred_path, index=False)
    print(f"  - Predictions: {pred_path}")
    
    # Save brand scores
    aggregator.save_brand_scores(
        output_path='results/brand_scores/demo_brand_scores.csv',
        include_metadata=True
    )
    print(f"  - Brand scores: results/brand_scores/demo_brand_scores.csv")
    
    # Save audit report
    report = auditor.generate_report(
        output_path='results/audit_reports/demo_audit_report.txt'
    )
    print(f"  - Audit report: results/audit_reports/demo_audit_report.txt")
    
    print()
    print("="*70)
    print("DEMO COMPLETE!")
    print("="*70)
    print()
    print("Summary:")
    print(f"  - Analyzed: {len(predictions_df)} ads")
    print(f"  - Brands: {brand_scores['brand'].nunique()}")
    print(f"  - Mean gender score: {predictions_df['score'].mean():.3f}")
    print(f"  - Bias audit correlation (face): {face_results['correlation']:.3f}")
    print(f"  - Bias audit correlation (color): {gray_results['correlation']:.3f}")
    print()
    print("Files generated:")
    print("  - results/predictions/demo_predictions.csv")
    print("  - results/brand_scores/demo_brand_scores.csv")
    print("  - results/visualizations/demo_*.png (3 plots)")
    print("  - results/audit_reports/demo_audit_report.txt")
    print("  - results/audit_reports/*.png (bias audit plots)")
    print()
    print("Next steps:")
    print("  1. Review visualizations in results/visualizations/")
    print("  2. Check bias audit report in results/audit_reports/")
    print("  3. Examine brand scores in results/brand_scores/")
    print("  4. Run on full AdImageNet dataset when ready")
    print("="*70)


if __name__ == "__main__":
    main()
