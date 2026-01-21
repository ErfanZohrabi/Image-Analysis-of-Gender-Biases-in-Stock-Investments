"""
Complete Project Demonstration
Includes all advanced features: annotation, supervised learning, finance integration
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append('src')

from src.config import config
from src.data.data_loader import AdImageNetLoader
from src.data.brand_mapping import BrandMapper
from src.data.annotation_tools import AnnotationSchema, AnnotationManager
from src.models.clip_baseline import CLIPGenderClassifier
from src.models.supervised_classifier import SupervisedGenderClassifier
from src.audit.bias_audit import BiasAuditor
from src.analysis.brand_aggregator import BrandAggregator
from src.analysis.finance_integration import FinanceIntegrator
from PIL import Image


def main():
    print("="*70)
    print("COMPLETE GENDER BIAS ANALYSIS SYSTEM - FULL DEMONSTRATION")
    print("="*70)
    print()
    
    # === Part 1: CLIP Baseline (from previous demo) ===
    print("[PART 1: CLIP BASELINE & BIAS AUDIT]")
    print("-"*70)
    
    classifier = CLIPGenderClassifier()
    
    # Create mock images
    n_sample = 30
    print(f"Creating {n_sample} mock test images...")
    sample_images = []
    for i in range(n_sample):
        color = (np.random.randint(100, 255), np.random.randint(100, 255), np.random.randint(100, 255))
        img = Image.new('RGB', (224, 224), color=color)
        sample_images.append(img)
    
    # Get predictions
    print("Running CLIP classifier...")
    predictions = classifier.predict_batch(sample_images, show_progress=False)
    predictions_df = pd.DataFrame(predictions)
    predictions_df['image_id'] = range(len(predictions_df))
    
    # Add mock brands
    mock_brands = ['Nike', 'Chanel', 'Gillette', 'L\'Oreal', 'Ford']
    predictions_df['brand'] = np.random.choice(mock_brands, size=len(predictions_df))
    
    print(f"✓ Generated {len(predictions_df)} CLIP predictions")
    print()
    
    # === Part 2: Annotation System Demo ===
    print("[PART 2: ANNOTATION SYSTEM]")
    print("-"*70)
    
    manager = AnnotationManager()
    
    # Create sample annotations
    print("Creating sample annotations...")
    for i in range(20):
        annotation = AnnotationSchema.create_annotation_template()
        annotation['annotator_id'] = f"annotator_{i % 3}"  # 3 annotators
        annotation['ad_id'] = f"ad_{i % 10}"  # Some overlap for agreement calc
        annotation['brand'] = mock_brands[i % len(mock_brands)]
        annotation['masculine_score'] = np.random.randint(1, 6)
        annotation['feminine_score'] = np.random.randint(1, 6)
        annotation['gender_class'] = np.random.choice([0, 1, 2])
        annotation['confidence'] = np.random.randint(3, 6)
        
        manager.add_annotation(annotation)
    
    # Compute agreement
    agreement_stats = manager.compute_inter_rater_agreement()
    print(f"Inter-rater agreement: {agreement_stats.get('agreement_percentage', 0):.1%}")
    
    # Get gold standard
    gold_df = manager.get_gold_standard(min_annotators=2, min_agreement=0.5)
    print(f"✓ Gold standard: {len(gold_df)} items")
    print()
    
    # === Part 3: Supervised Classifier ===
    print("[PART 3: SUPERVISED CALIBRATION]")
    print("-"*70)
    
    # Extract embeddings
    print("Extracting CLIP embeddings...")
    embeddings = classifier.extract_embeddings(sample_images[:20], show_progress=False)
    
    # Create pseudo-labels for demo
    labels = np.random.choice([0, 1, 2], size=len(embeddings))
    
    # Train supervised model
    supervised = SupervisedGenderClassifier(classifier_type='logistic')
    train_results = supervised.train(embeddings, labels, test_size=0.3)
    
    print(f"✓ Trained supervised model")
    print(f"  Test accuracy: {train_results['test_accuracy']:.3f}")
    print()
    
    # === Part 4: Brand Aggregation ===
    print("[PART 4: BRAND AGGREGATION]")
    print("-"*70)
    
    aggregator = BrandAggregator()
    brand_scores = aggregator.aggregate_by_brand(predictions_df, 'brand', 'score')
    
    print("\nTop Brands:")
    print(brand_scores[['brand', 'mean', 'count', 'ci_lower', 'ci_upper']].head())
    aggregator.save_brand_scores('results/brand_scores/complete_demo_scores.csv')
    print()
    
    # === Part 5: Finance Integration ===
    print("[PART 5: FINANCE INTEGRATION]")
    print("-"*70)
    
    integrator = FinanceIntegrator()
    
    # Create sample finance data
    print("Creating sample holdings data...")
    holdings = integrator.create_sample_finance_data(
        brand_scores,
        n_funds=30,
        n_periods=6,
        output_path='results/finance/sample_holdings.csv'
    )
    
    # Merge data
    merged = integrator.merge_data(brand_scores, holdings)
    
    # Run regression
    print("\nRunning regression analysis...")
    try:
        regression_results = integrator.run_baseline_regression(
            outcome_var='portfolio_weight',
            controls=['fund_size']
        )
        
        print(f"\n✓ Regression complete")
        print(f"  Brand gender effect: {regression_results['brand_gender_coef']:.6f}")
        print(f"  Statistically significant: {regression_results['brand_gender_significant']}")
    except Exception as e:
        print(f"Note: Regression skipped ({e})")
    
    print()
    
    # === Summary ===
    print("="*70)
    print("COMPLETE DEMO FINISHED!")
    print("="*70)
    print("\n✅ All Components Demonstrated:")
    print("  1. CLIP baseline classification")
    print("  2. Annotation system with inter-rater agreement")
    print("  3. Supervised calibration model")
    print("  4. Brand-level aggregation with bootstrap CIs")
    print("  5. Finance data integration and regression")
    print("\n📁 Output Files:")
    print("  - results/brand_scores/complete_demo_scores.csv")
    print("  - results/finance/sample_holdings.csv")
    print("\n🎓 Ready for Thesis Research!")
    print("="*70)


if __name__ == "__main__":
    main()
