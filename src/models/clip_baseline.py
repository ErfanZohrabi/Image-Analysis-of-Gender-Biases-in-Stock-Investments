"""
CLIP-based Zero-Shot Gender Classification

This module implements the baseline approach using CLIP for:
- Zero-shot brand gender scoring via prompt similarity
- Prompt ensembling for more robust predictions
- Image embedding extraction for downstream models
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
from pathlib import Path

try:
    from transformers import CLIPProcessor, CLIPModel
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install transformers torch pillow tqdm")

from ..config import config


class CLIPGenderClassifier:
    """Zero-shot gender classification using CLIP"""
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        prompts: Optional[List[str]] = None
    ):
        """
        Initialize CLIP classifier
        
        Args:
            model_name: CLIP model name from HuggingFace
            device: Device to run on ('cuda' or 'cpu')
            prompts: Custom prompts (default: masc/fem/neutral)
        """
        self.model_name = model_name or config.model.clip_model_name
        self.device = device or config.model.device
        self.prompts = prompts or config.model.gender_prompts
        
        print(f"Loading CLIP model: {self.model_name}")
        print(f"Device: {self.device}")
        
        # Load model and processor
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        
        self.model.eval()  # Set to evaluation mode
        
        print(f"✓ Model loaded successfully")
        print(f"Prompts:")
        for i, prompt in enumerate(self.prompts, 1):
            print(f"  {i}. {prompt}")
    
    def predict_single(self, image: Image.Image) -> Dict[str, float]:
        """
        Predict gender probabilities for a single image
        
        Args:
            image: PIL Image
            
        Returns:
            Dictionary with 'masc', 'fem', 'neutral' probabilities and 'score'
        """
        # Process inputs
        inputs = self.processor(
            text=self.prompts,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image  # (1, num_prompts)
            probs = logits_per_image.softmax(dim=1).cpu().numpy().ravel()
        
        # Parse results
        result = {
            "masc": float(probs[0]),
            "fem": float(probs[1]),
            "neutral": float(probs[2]),
        }
        
        # Compute continuous score: fem - masc (range: -1 to 1)
        result["score"] = result["fem"] - result["masc"]
        
        # Confidence (inverse of entropy)
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(len(probs))
        result["confidence"] = 1.0 - (entropy / max_entropy)
        
        return result
    
    def predict_batch(
        self,
        images: List[Image.Image],
        batch_size: Optional[int] = None,
        show_progress: bool = True
    ) -> List[Dict[str, float]]:
        """
        Predict gender probabilities for multiple images
        
        Args:
            images: List of PIL Images
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            List of prediction dictionaries
        """
        batch_size = batch_size or config.model.batch_size
        results = []
        
        iterator = range(0, len(images), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Processing images")
        
        for i in iterator:
            batch = images[i:i+batch_size]
            
            # Process batch
            inputs = self.processor(
                text=self.prompts,
                images=batch,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image  # (batch_size, num_prompts)
                probs = logits_per_image.softmax(dim=1).cpu().numpy()
            
            # Parse results for each image in batch
            for j in range(len(batch)):
                prob_vector = probs[j]
                
                result = {
                    "masc": float(prob_vector[0]),
                    "fem": float(prob_vector[1]),
                    "neutral": float(prob_vector[2]),
                }
                
                result["score"] = result["fem"] - result["masc"]
                
                # Confidence
                entropy = -np.sum(prob_vector * np.log(prob_vector + 1e-10))
                max_entropy = np.log(len(prob_vector))
                result["confidence"] = 1.0 - (entropy / max_entropy)
                
                results.append(result)
        
        return results
    
    def extract_embeddings(
        self,
        images: List[Image.Image],
        batch_size: Optional[int] = None,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Extract CLIP image embeddings
        
        Args:
            images: List of PIL Images
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embeddings (num_images, embedding_dim)
        """
        batch_size = batch_size or config.model.batch_size
        embeddings = []
        
        iterator = range(0, len(images), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Extracting embeddings")
        
        for i in iterator:
            batch = images[i:i+batch_size]
            
            # Process images only
            inputs = self.processor(
                images=batch,
                return_tensors="pt"
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                # Normalize embeddings
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                embeddings.append(image_features.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def prompt_ensembling(
        self,
        image: Image.Image,
        prompt_sets: Optional[Dict[str, List[str]]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Test multiple prompt variations and ensemble results
        
        Args:
            image: PIL Image
            prompt_sets: Dictionary of prompt set names to prompts
            
        Returns:
            Dictionary mapping prompt set names to predictions
        """
        prompt_sets = prompt_sets or config.model.prompt_variations
        
        results = {}
        all_scores = []
        
        for name, prompts in prompt_sets.items():
            # Temporarily set prompts
            original_prompts = self.prompts
            self.prompts = prompts
            
            # Get prediction
            pred = self.predict_single(image)
            results[name] = pred
            all_scores.append(pred["score"])
            
            # Restore original prompts
            self.prompts = original_prompts
        
        # Ensemble prediction
        results["ensemble"] = {
            "score": float(np.mean(all_scores)),
            "std": float(np.std(all_scores)),
            "min": float(np.min(all_scores)),
            "max": float(np.max(all_scores))
        }
        
        return results


if __name__ == "__main__":
    # Test the classifier
    print("Testing CLIP Gender Classifier...\n")
    
    try:
        classifier = CLIPGenderClassifier()
        
        # Create a test image (solid color for demo)
        test_image = Image.new('RGB', (224, 224), color='pink')
        
        print("\nTesting single prediction...")
        result = classifier.predict_single(test_image)
        print(f"Results: {result}")
        
        print("\nTesting batch prediction...")
        test_images = [test_image] * 3
        results = classifier.predict_batch(test_images, show_progress=False)
        print(f"Batch results: {len(results)} predictions")
        
        print("\nTesting embedding extraction...")
        embeddings = classifier.extract_embeddings(test_images, show_progress=False)
        print(f"Embeddings shape: {embeddings.shape}")
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        print("\nThis is expected if dependencies are not installed.")
        print("Install with: pip install transformers torch pillow tqdm")
