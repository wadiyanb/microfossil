"""
Feature Extraction Module
Uses EfficientNet as a feature extractor to generate embeddings
"""

import os

# Check for required dependencies
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms
    HAS_TORCH = True
except ImportError as e:
    HAS_TORCH = False
    raise ImportError(
        "PyTorch is required but not installed. Please install it with:\n"
        "  pip install torch torchvision\n"
        "Or install all requirements:\n"
        "  pip install -r requirements.txt"
    ) from e

from PIL import Image
import numpy as np
from typing import List, Tuple

try:
    import timm
except ImportError:
    raise ImportError(
        "timm is required but not installed. Please install it with:\n"
        "  pip install timm\n"
        "Or install all requirements:\n"
        "  pip install -r requirements.txt"
    )

from tqdm import tqdm


class EfficientNetFeatureExtractor:
    """Extracts features from images using EfficientNet"""
    
    def __init__(self, model_name: str = 'efficientnet_b0', device: str = None):
        """
        Initialize EfficientNet feature extractor
        
        Args:
            model_name: EfficientNet model variant (b0, b1, b2, etc.)
            device: Device to run on ('cuda' or 'cpu'). Auto-detects if None
        """
        self.model_name = model_name
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained EfficientNet
        self.model = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,  # Remove classification head
            global_pool=''  # Return feature maps instead of pooled features
        )
        
        # Add global average pooling to get fixed-size features
        self.model = nn.Sequential(
            self.model,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Image preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            dummy_output = self.model(dummy_input)
            self.feature_dim = dummy_output.shape[1]
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image tensor
        """
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img)
        return img_tensor.unsqueeze(0)  # Add batch dimension
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """
        Extract features from a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Feature vector as numpy array
        """
        with torch.no_grad():
            img_tensor = self.preprocess_image(image_path)
            img_tensor = img_tensor.to(self.device)
            
            features = self.model(img_tensor)
            features = features.cpu().numpy().flatten()
            
        return features
    
    def extract_features_batch(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Extract features from multiple images in batches
        
        Args:
            image_paths: List of image file paths
            batch_size: Number of images to process at once
            
        Returns:
            Array of feature vectors (n_images, feature_dim)
        """
        all_features = []
        
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting features"):
            batch_paths = image_paths[i:i + batch_size]
            
            # Preprocess batch
            batch_tensors = []
            for img_path in batch_paths:
                img_tensor = self.preprocess_image(img_path)
                batch_tensors.append(img_tensor)
            
            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                batch_features = self.model(batch_tensor)
                batch_features = batch_features.cpu().numpy()
            
            all_features.append(batch_features)
        
        return np.vstack(all_features)
    
    def get_feature_dim(self) -> int:
        """Get the dimensionality of extracted features"""
        return self.feature_dim


if __name__ == "__main__":
    import os
    # Test the feature extractor
    extractor = EfficientNetFeatureExtractor(model_name='efficientnet_b0')
    
    print(f"Using device: {extractor.device}")
    print(f"Feature dimension: {extractor.get_feature_dim()}")
    
    # Test with a sample image (if available)
    test_image = "../Clusters/Cluster1-Training/01865a.jpg"
    if os.path.exists(test_image):
        features = extractor.extract_features(test_image)
        print(f"\nExtracted features shape: {features.shape}")
        print(f"Feature vector sample (first 10): {features[:10]}")

