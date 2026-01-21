"""
Bias Auditing Module

Implements comprehensive bias testing including:
- Face removal/blur tests
- Color counterfactual analysis  
- Category confounding tests
- Attribution visualization (Grad-CAM)
"""

import numpy as np
import cv2
from PIL import Image, ImageFilter
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from sklearn.metrics import mean_squared_error
    import pandas as pd
except ImportError as e:
    print(f"Missing dependency: {e}")

from ..config import config


class BiasAuditor:
    """Comprehensive bias auditing for brand gender classifier"""
    
    def __init__(self, classifier):
        """
        Initialize bias auditor
        
        Args:
            classifier: CLIPGenderClassifier instance
        """
        self.classifier = classifier
        self.audit_results = {}
    
    def face_blur_test(
        self,
        images: List[Image.Image],
        blur_kernel: int = 99
    ) -> Dict:
        """
        Test model robustness to face removal via blurring
        
        Args:
            images: List of PIL Images
            blur_kernel: Gaussian blur kernel size (must be odd)
            
        Returns:
            Dictionary with original and blurred predictions
        """
        print(f"\n{'='*60}")
        print("FACE BLUR TEST")
        print(f"{'='*60}")
        print(f"Testing {len(images)} images with blur kernel={blur_kernel}")
        
        # Get original predictions
        print("\n[1/2] Getting original predictions...")
        original_preds = self.classifier.predict_batch(images, show_progress=True)
        original_scores = [p['score'] for p in original_preds]
        
        # Create blurred versions (simulating face removal)
        print("\n[2/2] Getting predictions on center-blurred images...")
        blurred_images = []
        for img in images:
            blurred = self._apply_center_blur(img, blur_kernel)
            blurred_images.append(blurred)
        
        blurred_preds = self.classifier.predict_batch(blurred_images, show_progress=True)
        blurred_scores = [p['score'] for p in blurred_preds]
        
        # Compute metrics
        score_diff = np.array(blurred_scores) - np.array(original_scores)
        rmse = np.sqrt(mean_squared_error(original_scores, blurred_scores))
        
        results = {
            'original_scores': original_scores,
            'blurred_scores': blurred_scores,
            'score_diff': score_diff.tolist(),
            'mean_abs_diff': float(np.mean(np.abs(score_diff))),
            'rmse': float(rmse),
            'correlation': float(np.corrcoef(original_scores, blurred_scores)[0, 1])
        }
        
        print(f"\n{'='*60}")
        print("RESULTS:")
        print(f"  Mean absolute difference: {results['mean_abs_diff']:.3f}")
        print(f"  RMSE: {results['rmse']:.3f}")
        print(f"  Correlation: {results['correlation']:.3f}")
        print(f"{'='*60}")
        
        self.audit_results['face_blur'] = results
        return results
    
    def _apply_center_blur(
        self,
        image: Image.Image,
        kernel_size: int
    ) -> Image.Image:
        """Apply Gaussian blur to center region (where faces typically are)"""
        # Convert RGBA to RGB to prevent dimension mismatch
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Create mask for center region (middle 60% of image)
        mask = np.zeros((h, w), dtype=np.uint8)
        y1, y2 = int(h * 0.2), int(h * 0.8)
        x1, x2 = int(w * 0.2), int(w * 0.8)
        mask[y1:y2, x1:x2] = 255
        
        # Apply blur to entire image
        blurred = cv2.GaussianBlur(img_array, (kernel_size, kernel_size), 0)
        
        # Blend based on mask
        mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
        result = (blurred * mask_3ch + img_array * (1 - mask_3ch)).astype(np.uint8)
        
        return Image.fromarray(result)
    
    def grayscale_test(
        self,
        images: List[Image.Image]
    ) -> Dict:
        """
        Test model reliance on color cues
        
        Args:
            images: List of PIL Images
            
        Returns:
            Dictionary with color and grayscale predictions
        """
        print(f"\n{'='*60}")
        print("GRAYSCALE TEST")
        print(f"{'='*60}")
        print(f"Testing {len(images)} images")
        
        # Get original (color) predictions
        print("\n[1/2] Getting predictions on color images...")
        color_preds = self.classifier.predict_batch(images, show_progress=True)
        color_scores = [p['score'] for p in color_preds]
        
        # Convert to grayscale
        print("\n[2/2] Getting predictions on grayscale images...")
        gray_images = [img.convert('L').convert('RGB') for img in images]
        
        gray_preds = self.classifier.predict_batch(gray_images, show_progress=True)
        gray_scores = [p['score'] for p in gray_preds]
        
        # Compute metrics
        score_diff = np.array(gray_scores) - np.array(color_scores)
        rmse = np.sqrt(mean_squared_error(color_scores, gray_scores))
        
        results = {
            'color_scores': color_scores,
            'grayscale_scores': gray_scores,
            'score_diff': score_diff.tolist(),
            'mean_abs_diff': float(np.mean(np.abs(score_diff))),
            'rmse': float(rmse),
            'correlation': float(np.corrcoef(color_scores, gray_scores)[0, 1])
        }
        
        print(f"\n{'='*60}")
        print("RESULTS:")
        print(f"  Mean absolute difference: {results['mean_abs_diff']:.3f}")
        print(f"  RMSE: {results['rmse']:.3f}")
        print(f"  Correlation: {results['correlation']:.3f}")
        print(f"{'='*60}")
        
        self.audit_results['grayscale'] = results
        return results
    
    def category_confounding_test(
        self,
        predictions_df: pd.DataFrame,
        category_column: str = 'category'
    ) -> Dict:
        """
        Test if gender scores are confounded with product category
        
        Args:
            predictions_df: DataFrame with 'score' and category columns
            category_column: Name of the category column
            
        Returns:
            Dictionary with within-category and between-category variance
        """
        print(f"\n{'='*60}")
        print("CATEGORY CONFOUNDING TEST")
        print(f"{'='*60}")
        
        if category_column not in predictions_df.columns:
            print(f"Warning: '{category_column}' not found in DataFrame")
            return {}
        
        # Filter categories with sufficient samples
        min_size = config.analysis.min_category_size
        category_counts = predictions_df[category_column].value_counts()
        valid_categories = category_counts[category_counts >= min_size].index
        
        df_filtered = predictions_df[predictions_df[category_column].isin(valid_categories)]
        
        print(f"\nAnalyzing {len(valid_categories)} categories with >= {min_size} samples")
        print(f"Total samples: {len(df_filtered)}")
        
        # Category statistics
        category_stats = df_filtered.groupby(category_column)['score'].agg([
            'mean', 'std', 'count'
        ]).sort_values('mean')
        
        # Variance decomposition
        total_var = df_filtered['score'].var()
        within_var = df_filtered.groupby(category_column)['score'].var().mean()
        between_var = category_stats['mean'].var()
        
        variance_ratio = between_var / total_var if total_var > 0 else 0
        
        results = {
            'category_stats': category_stats,
            'total_variance': float(total_var),
            'within_category_variance': float(within_var),
            'between_category_variance': float(between_var),
            'variance_ratio': float(variance_ratio),
            'n_categories': len(valid_categories)
        }
        
        print(f"\n{'='*60}")
        print("RESULTS:")
        print(f"  Total variance: {total_var:.4f}")
        print(f"  Within-category variance: {within_var:.4f}")
        print(f"  Between-category variance: {between_var:.4f}")
        print(f"  Variance ratio (between/total): {variance_ratio:.3f}")
        print(f"\nTop 5 'feminine' categories:")
        print(category_stats.tail(5)[['mean', 'count']])
        print(f"\nTop 5 'masculine' categories:")
        print(category_stats.head(5)[['mean', 'count']])
        print(f"{'='*60}")
        
        self.audit_results['category_confounding'] = results
        return results
    
    def visualize_audit_results(self, output_dir: Optional[Path] = None):
        """
        Generate visualization of audit results
        
        Args:
            output_dir: Directory to save plots (default: config path)
        """
        if not self.audit_results:
            print("No audit results to visualize. Run tests first.")
            return
        
        output_dir = output_dir or config.paths.audit_reports_dir
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Face blur visualization
        if 'face_blur' in self.audit_results:
            self._plot_counterfactual_comparison(
                self.audit_results['face_blur'],
                title="Face Blur Test: Score Comparison",
                xlabel="Original Score",
                ylabel="Blurred Score",
                output_path=output_dir / "face_blur_test.png"
            )
        
        # Grayscale visualization
        if 'grayscale' in self.audit_results:
            self._plot_counterfactual_comparison(
                self.audit_results['grayscale'],
                title="Grayscale Test: Score Comparison",
                xlabel="Color Score",
                ylabel="Grayscale Score",
                output_path=output_dir / "grayscale_test.png"
            )
        
        # Category confounding
        if 'category_confounding' in self.audit_results:
            self._plot_category_analysis(
                self.audit_results['category_confounding'],
                output_path=output_dir / "category_confounding.png"
            )
        
        print(f"\n✓ Visualizations saved to {output_dir}")
    
    def _plot_counterfactual_comparison(
        self,
        results: Dict,
        title: str,
        xlabel: str,
        ylabel: str,
        output_path: Path
    ):
        """Plot scatter comparison for counterfactual tests"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        original = results[list(results.keys())[0]]  # first scores
        modified = results[list(results.keys())[1]]  # second scores
        
        ax1.scatter(original, modified, alpha=0.5)
        ax1.plot([-1, 1], [-1, 1], 'r--', label='y=x')
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel(ylabel)
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Difference distribution
        score_diff = results['score_diff']
        ax2.hist(score_diff, bins=30, edgecolor='black', alpha=0.7)
        ax2.axvline(0, color='red', linestyle='--', label='No change')
        ax2.set_xlabel('Score Difference (Modified - Original)')
        ax2.set_ylabel('Frequency')
        ax2.set_title(f'Distribution of Score Changes\nMean abs diff: {results["mean_abs_diff"]:.3f}')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_category_analysis(self, results: Dict, output_path: Path):
        """Plot category confounding analysis"""
        category_stats = results['category_stats']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Top/bottom categories
        n_show = min(15, len(category_stats))
        top_bottom = pd.concat([
            category_stats.head(n_show // 2),
            category_stats.tail(n_show // 2)
        ])
        
        ax1.barh(range(len(top_bottom)), top_bottom['mean'])
        ax1.set_yticks(range(len(top_bottom)))
        ax1.set_yticklabels(top_bottom.index, fontsize=8)
        ax1.axvline(0, color='red', linestyle='--')
        ax1.set_xlabel('Mean Gender Score')
        ax1.set_title('Most Gendered Categories')
        ax1.grid(alpha=0.3, axis='x')
        
        # Variance decomposition
        variances = [
            results['within_category_variance'],
            results['between_category_variance']
        ]
        labels = ['Within Categories', 'Between Categories']
        
        ax2.bar(labels, variances, color=['skyblue', 'coral'])
        ax2.set_ylabel('Variance')
        ax2.set_title(f'Variance Decomposition\nRatio (between/total): {results["variance_ratio"]:.2f}')
        ax2.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, output_path: Optional[Path] = None) -> str:
        """
        Generate comprehensive audit report
        
        Args:
            output_path: Path to save report (optional)
            
        Returns:
            Formatted report string
        """
        if not self.audit_results:
            return "No audit results available. Run tests first."
        
        report = []
        report.append("=" * 70)
        report.append("BIAS AUDIT REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Face blur test
        if 'face_blur' in self.audit_results:
            r = self.audit_results['face_blur']
            report.append("1. FACE BLUR TEST")
            report.append("-" * 70)
            report.append(f"   Mean absolute difference: {r['mean_abs_diff']:.4f}")
            report.append(f"   RMSE: {r['rmse']:.4f}")
            report.append(f"   Correlation: {r['correlation']:.4f}")
            report.append(f"   Interpretation: {'HIGH reliance on face region' if r['mean_abs_diff'] > 0.2 else 'LOW reliance on face region'}")
            report.append("")
        
        # Grayscale test
        if 'grayscale' in self.audit_results:
            r = self.audit_results['grayscale']
            report.append("2. GRAYSCALE TEST")
            report.append("-" * 70)
            report.append(f"   Mean absolute difference: {r['mean_abs_diff']:.4f}")
            report.append(f"   RMSE: {r['rmse']:.4f}")
            report.append(f"   Correlation: {r['correlation']:.4f}")
            report.append(f"   Interpretation: {'HIGH reliance on color' if r['mean_abs_diff'] > 0.2 else 'LOW reliance on color'}")
            report.append("")
        
        # Category confounding
        if 'category_confounding' in self.audit_results:
            r = self.audit_results['category_confounding']
            report.append("3. CATEGORY CONFOUNDING TEST")
            report.append("-" * 70)
            report.append(f"   Categories analyzed: {r['n_categories']}")
            report.append(f"   Variance ratio (between/total): {r['variance_ratio']:.4f}")
            report.append(f"   Interpretation: {'HIGH category confounding' if r['variance_ratio'] > 0.3 else 'LOW category confounding'}")
            report.append("")
        
        report.append("=" * 70)
        
        report_str = "\n".join(report)
        
        # Save if path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                f.write(report_str)
            print(f"\n✓ Report saved to {output_path}")
        
        return report_str


if __name__ == "__main__":
    print("Bias Auditor module loaded successfully!")
    print("\nUsage:")
    print("  from src.audit.bias_audit import BiasAuditor")
    print("  auditor = BiasAuditor(classifier)")
    print("  results = auditor.face_blur_test(images)")
