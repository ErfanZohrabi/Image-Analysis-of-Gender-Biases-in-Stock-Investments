"""
Configuration Management for Gender Bias Analysis System

This module centralizes all configuration parameters including:
- Model settings (CLIP, supervised classifiers)
- Data paths and dataset parameters
- Prompt templates for zero-shot classification
- Device management (CPU/GPU)
- Analysis parameters
"""

import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class ModelConfig:
    """Configuration for vision models"""
    
    # CLIP model settings
    clip_model_name: str = "openai/clip-vit-base-patch32"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 32
    
    # Prompts for zero-shot classification
    gender_prompts: List[str] = field(default_factory=lambda: [
        "an advertisement for a masculine brand",
        "an advertisement for a feminine brand",
        "an advertisement for a gender-neutral brand"
    ])
    
    # Alternative prompt variations for ensembling
    prompt_variations: Dict[str, List[str]] = field(default_factory=lambda: {
        "direct": [
            "a masculine brand advertisement",
            "a feminine brand advertisement", 
            "a neutral brand advertisement"
        ],
        "product": [
            "advertising for masculine products",
            "advertising for feminine products",
            "advertising for gender-neutral products"
        ],
        "style": [
            "masculine marketing imagery",
            "feminine marketing imagery",
            "neutral marketing imagery"
        ]
    })
    
    # Supervised classifier settings
    classifier_type: str = "logistic"  # logistic, mlp
    max_iter: int = 2000
    random_state: int = 42
    test_size: float = 0.2


@dataclass
class DataConfig:
    """Configuration for data loading and processing"""
    
    # Dataset settings
    dataset_name: str = "PeterBrendan/AdImageNet"
    dataset_split: str = "train"
    cache_dir: Optional[str] = None
    
    # Image preprocessing
    image_size: tuple = (224, 224)
    normalize: bool = True
    
    # Mapping files (to be created)
    brand_mapping_file: Optional[str] = None
    ticker_mapping_file: Optional[str] = None


@dataclass
class AnalysisConfig:
    """Configuration for bias auditing and analysis"""
    
    # Aggregation strategies
    aggregation_methods: List[str] = field(default_factory=lambda: [
        "mean", "median", "trimmed_mean"
    ])
    trim_percent: float = 0.1  # for trimmed mean
    
    # Bootstrap settings for confidence intervals
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    
    # Bias audit settings
    face_blur_kernel: int = 99  # kernel size for Gaussian blur
    attribution_method: str = "gradcam"  # gradcam, attention
    
    # Category confounding
    control_categories: bool = True
    min_category_size: int = 10  # minimum ads per category for comparison


@dataclass
class PathConfig:
    """Configuration for file paths"""
    
    project_root: Path = Path(__file__).parent.parent
    data_dir: Path = project_root / "data"
    results_dir: Path = project_root / "results"
    models_dir: Path = project_root / "models"
    
    # Output paths
    embeddings_dir: Path = data_dir / "embeddings"
    predictions_dir: Path = results_dir / "predictions"
    visualizations_dir: Path = results_dir / "visualizations"
    audit_reports_dir: Path = results_dir / "audit_reports"
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        for dir_path in [
            self.data_dir,
            self.results_dir,
            self.models_dir,
            self.embeddings_dir,
            self.predictions_dir,
            self.visualizations_dir,
            self.audit_reports_dir
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


class Config:
    """Main configuration class combining all configs"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.data = DataConfig()
        self.analysis = AnalysisConfig()
        self.paths = PathConfig()
    
    def print_config(self):
        """Print current configuration"""
        print("=" * 60)
        print("GENDER BIAS ANALYSIS SYSTEM - CONFIGURATION")
        print("=" * 60)
        print(f"\nDevice: {self.model.device}")
        print(f"CLIP Model: {self.model.clip_model_name}")
        print(f"Batch Size: {self.model.batch_size}")
        print(f"\nDataset: {self.data.dataset_name}")
        print(f"Project Root: {self.paths.project_root}")
        print(f"\nPrompts:")
        for i, prompt in enumerate(self.model.gender_prompts, 1):
            print(f"  {i}. {prompt}")
        print("=" * 60)


# Global config instance
config = Config()


if __name__ == "__main__":
    # Test configuration
    config.print_config()
