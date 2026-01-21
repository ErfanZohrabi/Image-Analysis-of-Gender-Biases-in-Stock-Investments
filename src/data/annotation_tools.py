"""
Annotation Schema and Tooling

Provides schema for annotating brand gender and tools for managing annotations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json


class AnnotationSchema:
    """Schema for brand gender annotations"""
    
    # Gender dimensions (1-5 scale)
    MASCULINE_SCALE = {
        1: "Not at all masculine",
        2: "Slightly masculine",
        3: "Moderately masculine",
        4: "Very masculine",
        5: "Extremely masculine"
    }
    
    FEMININE_SCALE = {
        1: "Not at all feminine",
        2: "Slightly feminine",
        3: "Moderately feminine",
        4: "Very feminine",
        5: "Extremely feminine"
    }
    
    # Gender class (simplified)
    GENDER_CLASS = {
        0: "masculine",
        1: "feminine",
        2: "neutral"
    }
    
    # Stereotype indicators
    STEREOTYPES = [
        "power/dominance",
        "caregiving/nurturing",
        "beauty/appearance",
        "strength/athleticism",
        "domesticity",
        "professionalism",
        "luxury/elegance",
        "ruggedness/outdoors"
    ]
    
    @staticmethod
    def create_annotation_template() -> Dict:
        """Create empty annotation template"""
        return {
            'annotator_id': '',
            'timestamp': datetime.now().isoformat(),
            'ad_id': '',
            'brand': '',
            'masculine_score': None,  # 1-5
            'feminine_score': None,   # 1-5
            'gender_class': None,     # 0, 1, 2
            'stereotypes_present': [],
            'notes': '',
            'confidence': None  # 1-5
        }
    
    @staticmethod
    def validate_annotation(annotation: Dict) -> bool:
        """Validate annotation format"""
        required_fields = ['annotator_id', 'ad_id', 'masculine_score', 'feminine_score']
        
        for field in required_fields:
            if field not in annotation or annotation[field] is None:
                return False
        
        # Check ranges
        if not (1 <= annotation['masculine_score'] <= 5):
            return False
        if not (1 <= annotation['feminine_score'] <= 5):
            return False
        
        if annotation.get('gender_class') is not None:
            if annotation['gender_class'] not in [0, 1, 2]:
                return False
        
        return True


class AnnotationManager:
    """Manages annotation collection and inter-rater agreement"""
    
    def __init__(self, annotation_file: Optional[Path] = None):
        """
        Initialize annotation manager
        
        Args:
            annotation_file: Path to load existing annotations
        """
        self.annotations = []
        
        if annotation_file and Path(annotation_file).exists():
            self.load_annotations(annotation_file)
    
    def add_annotation(self, annotation: Dict) -> bool:
        """
        Add new annotation
        
        Args:
            annotation: Annotation dictionary
            
        Returns:
            True if valid and added, False otherwise
        """
        if not AnnotationSchema.validate_annotation(annotation):
            print("Invalid annotation format")
            return False
        
        self.annotations.append(annotation)
        return True
    
    def load_annotations(self, filepath: Path):
        """Load annotations from CSV"""
        df = pd.read_csv(filepath)
        
        for _, row in df.iterrows():
            annotation = row.to_dict()
            
            # Parse stereotypes if present
            if 'stereotypes_present' in annotation and isinstance(annotation['stereotypes_present'], str):
                annotation['stereotypes_present'] = eval(annotation['stereotypes_present'])
            
            self.annotations.append(annotation)
        
        print(f"✓ Loaded {len(self.annotations)} annotations from {filepath}")
    
    def save_annotations(self, filepath: Path):
        """Save annotations to CSV"""
        if not self.annotations:
            print("No annotations to save")
            return
        
        df = pd.DataFrame(self.annotations)
        df.to_csv(filepath, index=False)
        print(f"✓ Saved {len(self.annotations)} annotations to {filepath}")
    
    def compute_inter_rater_agreement(
        self,
        metric: str = 'krippendorff'
    ) -> Dict:
        """
        Compute inter-rater agreement
        
        Args:
            metric: 'cohen_kappa' or 'krippendorff'
            
        Returns:
            Agreement statistics
        """
        df = pd.DataFrame(self.annotations)
        
        if len(df) == 0:
            return {'error': 'No annotations'}
        
        # Group by ad_id to find multiply-annotated items
        ad_groups = df.groupby('ad_id')
        
        multi_annotated = ad_groups.filter(lambda x: len(x) >= 2)
        
        if len(multi_annotated) == 0:
            return {'error': 'No multiply-annotated items'}
        
        print(f"\nComputing inter-rater agreement...")
        print(f"Multiply-annotated ads: {multi_annotated['ad_id'].nunique()}")
        
        # Simple agreement percentage
        agreements = []
        
        for ad_id, group in multi_annotated.groupby('ad_id'):
            if len(group) >= 2:
                classes = group['gender_class'].values
                # Pairwise agreement
                for i in range(len(classes)):
                    for j in range(i+1, len(classes)):
                        agreements.append(int(classes[i] == classes[j]))
        
        agreement_pct = np.mean(agreements) if agreements else 0
        
        results = {
            'n_multi_annotated': int(multi_annotated['ad_id'].nunique()),
            'n_annotators': int(df['annotator_id'].nunique()),
            'total_annotations': len(df),
            'agreement_percentage': float(agreement_pct),
        }
        
        print(f"Agreement percentage: {agreement_pct:.2%}")
        
        return results
    
    def get_gold_standard(
        self,
        min_annotators: int = 2,
        min_agreement: float = 0.75
    ) -> pd.DataFrame:
        """
        Create gold standard dataset from high-agreement annotations
        
        Args:
            min_annotators: Minimum annotators required
            min_agreement: Minimum agreement threshold
            
        Returns:
            DataFrame with gold standard labels
        """
        df = pd.DataFrame(self.annotations)
        
        gold_records = []
        
        for ad_id, group in df.groupby('ad_id'):
            if len(group) < min_annotators:
                continue
            
            # Check agreement
            classes = group['gender_class'].values
            most_common = pd.Series(classes).mode()[0]
            agreement = (classes == most_common).mean()
            
            if agreement >= min_agreement:
                gold_records.append({
                    'ad_id': ad_id,
                    'brand': group.iloc[0]['brand'],
                    'gender_class': int(most_common),
                    'n_annotators': len(group),
                    'agreement': float(agreement),
                    'masculine_score': float(group['masculine_score'].mean()),
                    'feminine_score': float(group['feminine_score'].mean())
                })
        
        gold_df = pd.DataFrame(gold_records)
        
        print(f"\n✓ Created gold standard with {len(gold_df)} items")
        print(f"  Min annotators: {min_annotators}")
        print(f"  Min agreement: {min_agreement}")
        
        return gold_df
    
    def export_for_labeling(
        self,
        ad_ids: List[str],
        output_path: Path,
        n_per_annotator: int = 50
    ):
        """
        Create annotation tasks for annotators
        
        Args:
            ad_ids: List of ad IDs to annotate
            output_path: Where to save the template
            n_per_annotator: Number of ads per annotator
        """
        templates = []
        
        for ad_id in ad_ids[:n_per_annotator]:
            template = AnnotationSchema.create_annotation_template()
            template['ad_id'] = ad_id
            templates.append(template)
        
        df = pd.DataFrame(templates)
        df.to_csv(output_path, index=False)
        
        print(f"✓ Created annotation template with {len(templates)} ads")
        print(f"  Saved to: {output_path}")


if __name__ == "__main__":
    print("Annotation tools loaded successfully!")
    print("\nAnnotation Schema:")
    print("  Masculine scale: 1-5")
    print("  Feminine scale: 1-5")
    print("  Gender class: 0=masculine, 1=feminine, 2=neutral")
