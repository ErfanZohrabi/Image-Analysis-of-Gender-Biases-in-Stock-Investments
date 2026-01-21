"""
Data Loading and Preprocessing Module

Handles:
- Loading AdImageNet dataset from HuggingFace
- Dataset profiling and statistics
- Image preprocessing and batching
- Train/validation/test splits
"""

import numpy as np
import pandas as pd
from PIL import Image
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import os

try:
    from datasets import load_dataset, Dataset
    from torch.utils.data import DataLoader
    import torch
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install datasets torch pillow")

from ..config import config


class AdImageNetLoader:
    """Loader for AdImageNet dataset"""
    
    def __init__(
        self,
        dataset_name: Optional[str] = None,
        split: str = "train",
        cache_dir: Optional[str] = None,
        streaming: bool = False
    ):
        """
        Initialize dataset loader
        
        Args:
            dataset_name: HuggingFace dataset name
            split: Dataset split to load
            cache_dir: Directory to cache dataset
            streaming: Whether to stream dataset (for large datasets)
        """
        self.dataset_name = dataset_name or config.data.dataset_name
        self.split = split
        self.cache_dir = cache_dir
        self.streaming = streaming
        self.dataset = None
        self.metadata_df = None
        
    def load(self, token: Optional[str] = None) -> Dataset:
        """
        Load the dataset from HuggingFace
        
        Args:
            token: HuggingFace access token for gated datasets
            
        Returns:
            Loaded dataset
        """
        print(f"Loading dataset: {self.dataset_name} (split: {self.split})")
        
        # Get token from environment if not provided
        if token is None:
            token = os.environ.get('HF_TOKEN')
        
        try:
            self.dataset = load_dataset(
                self.dataset_name,
                split=self.split,
                cache_dir=self.cache_dir,
                streaming=self.streaming,
                token=token
            )
            print(f"✓ Dataset loaded successfully")
            print(f"  Number of samples: {len(self.dataset) if not self.streaming else 'streaming'}")
            
            return self.dataset
            
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            print("\nTroubleshooting:")
            print("1. Check dataset name is correct")
            print("2. Ensure datasets library is installed: pip install datasets")
            print("3. Check internet connection")
            print("4. For gated datasets, ensure you're authenticated")
            raise
    
    def profile_dataset(self, num_samples: int = 100) -> Dict:
        """
        Profile the dataset to understand its structure
        
        Args:
            num_samples: Number of samples to examine
            
        Returns:
            Dictionary with profiling statistics
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load() first.")
        
        print("\n" + "="*60)
        print("DATASET PROFILING")
        print("="*60)
        
        # Get sample
        if self.streaming:
            samples = list(self.dataset.take(num_samples))
        else:
            samples = self.dataset[:num_samples]
        
        profile = {
            "total_samples": len(self.dataset) if not self.streaming else "streaming",
            "features": list(self.dataset.features.keys()) if hasattr(self.dataset, 'features') else [],
            "sample_keys": list(samples[0].keys()) if samples else [],
        }
        
        # Print feature information
        print(f"\nAvailable features: {profile['features']}")
        print(f"\nSample keys: {profile['sample_keys']}")
        
        # Check for common metadata fields
        metadata_fields = []
        for field in ['brand', 'category', 'product', 'text', 'caption']:
            if field in profile['sample_keys']:
                metadata_fields.append(field)
        
        profile['metadata_fields'] = metadata_fields
        print(f"\nMetadata fields found: {metadata_fields}")
        
        # Sample record
        if samples:
            print(f"\nSample record:")
            for key, value in samples[0].items():
                if key == 'image':
                    print(f"  {key}: <PIL.Image>")
                else:
                    value_str = str(value)[:100]
                    print(f"  {key}: {value_str}")
        
        print("="*60)
        
        return profile
    
    def get_sample_images(self, n: int = 5) -> List[Image.Image]:
        """
        Get sample images from dataset
        
        Args:
            n: Number of images to retrieve
            
        Returns:
            List of PIL Images
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load() first.")
        
        images = []
        
        if self.streaming:
            for i, sample in enumerate(self.dataset):
                if i >= n:
                    break
                images.append(sample['image'])
        else:
            for i in range(min(n, len(self.dataset))):
                images.append(self.dataset[i]['image'])
        
        return images
    
    def extract_metadata(self, max_samples: Optional[int] = None) -> pd.DataFrame:
        """
        Extract metadata into a pandas DataFrame
        
        Args:
            max_samples: Maximum number of samples to process (None for all)
            
        Returns:
            DataFrame with metadata
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load() first.")
        
        print(f"\nExtracting metadata...")
        
        metadata_records = []
        
        if self.streaming:
            for i, sample in enumerate(self.dataset):
                if max_samples and i >= max_samples:
                    break
                
                record = {k: v for k, v in sample.items() if k != 'image'}
                record['sample_id'] = i
                metadata_records.append(record)
                
                if (i + 1) % 1000 == 0:
                    print(f"  Processed {i+1} samples...")
        else:
            n_samples = len(self.dataset) if max_samples is None else min(max_samples, len(self.dataset))
            
            for i in range(n_samples):
                sample = self.dataset[i]
                record = {k: v for k, v in sample.items() if k != 'image'}
                record['sample_id'] = i
                metadata_records.append(record)
                
                if (i + 1) % 1000 == 0:
                    print(f"  Processed {i+1}/{n_samples} samples...")
        
        self.metadata_df = pd.DataFrame(metadata_records)
        print(f"✓ Metadata extracted: {len(self.metadata_df)} records")
        
        return self.metadata_df
    
    def save_metadata(self, output_path: Path):
        """Save metadata to CSV"""
        if self.metadata_df is None:
            raise ValueError("No metadata to save. Call extract_metadata() first.")
        
        self.metadata_df.to_csv(output_path, index=False)
        print(f"✓ Metadata saved to {output_path}")


def preprocess_image(image: Image.Image, size: tuple = (224, 224)) -> Image.Image:
    """
    Preprocess PIL image for model input
    
    Args:
        image: PIL Image
        size: Target size (width, height)
        
    Returns:
        Preprocessed PIL Image
    """
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize
    image = image.resize(size, Image.Resampling.LANCZOS)
    
    return image


if __name__ == "__main__":
    # Test the loader
    loader = AdImageNetLoader()
    
    try:
        dataset = loader.load()
        profile = loader.profile_dataset(num_samples=10)
        
        # Get sample images
        print("\nFetching sample images...")
        sample_images = loader.get_sample_images(n=3)
        print(f"✓ Retrieved {len(sample_images)} sample images")
        
    except Exception as e:
        print(f"\nTest failed: {e}")
        print("\nThis is expected if the dataset is not yet available.")
        print("The loader is ready to use when the dataset becomes accessible.")
