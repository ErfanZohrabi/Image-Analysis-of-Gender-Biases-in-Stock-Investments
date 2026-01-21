"""
Supervised Calibration Model

Trains a classifier on CLIP embeddings using human labels.
This improves upon the zero-shot baseline with labeled data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pickle

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.calibration import CalibratedClassifierCV
except ImportError as e:
    print(f"Missing sklearn: {e}")

from ..config import config


class SupervisedGenderClassifier:
    """Supervised classifier trained on CLIP embeddings"""
    
    def __init__(
        self,
        classifier_type: str = 'logistic',
        calibrate: bool = True
    ):
        """
        Initialize supervised classifier
        
        Args:
            classifier_type: 'logistic' or 'mlp'
            calibrate: Whether to calibrate probabilities
        """
        self.classifier_type = classifier_type
        self.calibrate = calibrate
        self.model = None
        self.calibrated_model = None
        self.label_mapping = {0: 'masculine', 1: 'feminine', 2: 'neutral'}
        
    def train(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict:
        """
        Train the supervised classifier
        
        Args:
            embeddings: CLIP embeddings (n_samples, embedding_dim)
            labels: Integer labels (0=masc, 1=fem, 2=neutral)
            test_size: Fraction for test set
            random_state: Random seed
            
        Returns:
            Training results dictionary
        """
        print(f"\n{'='*60}")
        print("TRAINING SUPERVISED CLASSIFIER")
        print(f"{'='*60}")
        print(f"Classifier type: {self.classifier_type}")
        print(f"Calibration: {self.calibrate}")
        print(f"Training samples: {len(embeddings)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )
        
        print(f"Train set: {len(X_train)}, Test set: {len(X_test)}")
        
        # Create classifier
        if self.classifier_type == 'logistic':
            self.model = LogisticRegression(
                max_iter=config.model.max_iter,
                multi_class='multinomial',
                random_state=random_state
            )
        elif self.classifier_type == 'mlp':
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=config.model.max_iter,
                random_state=random_state,
                early_stopping=True
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
        
        # Train
        print("\nTraining...")
        self.model.fit(X_train, y_train)
        
        # Calibrate if requested
        if self.calibrate:
            print("Calibrating probabilities...")
            # Use fewer folds for small datasets
            cv_folds = min(3, len(X_train) // 3)
            if cv_folds < 2:
                print("  Warning: Too few samples for calibration, skipping...")
                self.calibrated_model = self.model
            else:
                self.calibrated_model = CalibratedClassifierCV(
                    self.model,
                    method='sigmoid',
                    cv=cv_folds
                )
                self.calibrated_model.fit(X_train, y_train)
        
        # Evaluate
        print("\nEvaluating...")
        model_to_use = self.calibrated_model if self.calibrate else self.model
        
        train_score = model_to_use.score(X_train, y_train)
        test_score = model_to_use.score(X_test, y_test)
        
        y_pred = model_to_use.predict(X_test)
        
        print(f"\nTrain accuracy: {train_score:.3f}")
        print(f"Test accuracy: {test_score:.3f}")
        
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=list(self.label_mapping.values())
        ))
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, embeddings, labels, cv=5
        )
        print(f"\nCross-validation scores: {cv_scores}")
        print(f"Mean CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
        
        results = {
            'train_accuracy': float(train_score),
            'test_accuracy': float(test_score),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        print(f"\n{'='*60}")
        
        return results
    
    def predict(self, embeddings: np.ndarray) -> List[Dict]:
        """
        Predict gender scores for embeddings
        
        Args:
            embeddings: CLIP embeddings
            
        Returns:
            List of prediction dictionaries
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        model_to_use = self.calibrated_model if self.calibrate else self.model
        
        # Get probabilities
        probs = model_to_use.predict_proba(embeddings)
        
        results = []
        for prob_vector in probs:
            result = {
                'masc': float(prob_vector[0]),
                'fem': float(prob_vector[1]),
                'neutral': float(prob_vector[2]),
                'score': float(prob_vector[1] - prob_vector[0]),  # fem - masc
            }
            
            # Confidence (inverse of entropy)
            entropy = -np.sum(prob_vector * np.log(prob_vector + 1e-10))
            max_entropy = np.log(len(prob_vector))
            result['confidence'] = 1.0 - (entropy / max_entropy)
            
            results.append(result)
        
        return results
    
    def save(self, filepath: Path):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        
        model_to_save = self.calibrated_model if self.calibrate else self.model
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': model_to_save,
                'classifier_type': self.classifier_type,
                'calibrate': self.calibrate,
                'label_mapping': self.label_mapping
            }, f)
        
        print(f"✓ Model saved to {filepath}")
    
    def load(self, filepath: Path):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        if data['calibrate']:
            self.calibrated_model = data['model']
        else:
            self.model = data['model']
        
        self.classifier_type = data['classifier_type']
        self.calibrate = data['calibrate']
        self.label_mapping = data['label_mapping']
        
        print(f"✓ Model loaded from {filepath}")


if __name__ == "__main__":
    print("Supervised Gender Classifier module loaded successfully!")
    print("\nUsage:")
    print("  from src.models.supervised_classifier import SupervisedGenderClassifier")
    print("  classifier = SupervisedGenderClassifier()")
    print("  results = classifier.train(embeddings, labels)")
