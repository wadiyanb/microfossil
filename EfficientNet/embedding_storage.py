"""
Embedding Storage Module
Handles saving and loading feature embeddings
"""

import numpy as np
import pickle
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import os


class EmbeddingStorage:
    """Manages storage and retrieval of feature embeddings"""
    
    def __init__(self, storage_dir: str = "embeddings"):
        """
        Initialize EmbeddingStorage
        
        Args:
            storage_dir: Directory to store embeddings
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
    
    def save_embeddings(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        image_paths: List[str],
        split: str = "train",
        metadata: Optional[Dict] = None
    ):
        """
        Save embeddings to disk
        
        Args:
            embeddings: Feature embeddings array (n_samples, feature_dim)
            labels: Cluster labels array (n_samples,)
            image_paths: List of image file paths
            split: Data split name ('train' or 'val')
            metadata: Optional metadata dictionary
        """
        # Save embeddings as numpy array
        embeddings_path = self.storage_dir / f"{split}_embeddings.npy"
        np.save(embeddings_path, embeddings)
        
        # Save labels
        labels_path = self.storage_dir / f"{split}_labels.npy"
        np.save(labels_path, labels)
        
        # Save image paths
        paths_path = self.storage_dir / f"{split}_paths.pkl"
        with open(paths_path, 'wb') as f:
            pickle.dump(image_paths, f)
        
        # Save metadata
        if metadata is None:
            metadata = {}
        
        metadata['n_samples'] = len(embeddings)
        metadata['feature_dim'] = embeddings.shape[1] if len(embeddings) > 0 else 0
        metadata['n_classes'] = len(np.unique(labels))
        
        metadata_path = self.storage_dir / f"{split}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved {split} embeddings:")
        print(f"  - Embeddings: {embeddings_path}")
        print(f"  - Labels: {labels_path}")
        print(f"  - Paths: {paths_path}")
        print(f"  - Metadata: {metadata_path}")
    
    def load_embeddings(self, split: str = "train") -> Tuple[np.ndarray, np.ndarray, List[str], Dict]:
        """
        Load embeddings from disk
        
        Args:
            split: Data split name ('train' or 'val')
            
        Returns:
            Tuple of (embeddings, labels, image_paths, metadata)
        """
        embeddings_path = self.storage_dir / f"{split}_embeddings.npy"
        labels_path = self.storage_dir / f"{split}_labels.npy"
        paths_path = self.storage_dir / f"{split}_paths.pkl"
        metadata_path = self.storage_dir / f"{split}_metadata.json"
        
        if not all(p.exists() for p in [embeddings_path, labels_path, paths_path, metadata_path]):
            raise FileNotFoundError(f"Embeddings for {split} not found. Run feature extraction first.")
        
        embeddings = np.load(embeddings_path)
        labels = np.load(labels_path)
        
        with open(paths_path, 'rb') as f:
            image_paths = pickle.load(f)
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        print(f"Loaded {split} embeddings:")
        print(f"  - Samples: {len(embeddings)}")
        print(f"  - Feature dim: {embeddings.shape[1]}")
        print(f"  - Classes: {metadata['n_classes']}")
        
        return embeddings, labels, image_paths, metadata
    
    def embeddings_exist(self, split: str = "train") -> bool:
        """
        Check if embeddings exist for a given split
        
        Args:
            split: Data split name
            
        Returns:
            True if embeddings exist, False otherwise
        """
        required_files = [
            f"{split}_embeddings.npy",
            f"{split}_labels.npy",
            f"{split}_paths.pkl",
            f"{split}_metadata.json"
        ]
        
        return all((self.storage_dir / f).exists() for f in required_files)
    
    def get_storage_info(self) -> Dict:
        """
        Get information about stored embeddings
        
        Returns:
            Dictionary with storage information
        """
        info = {
            'storage_dir': str(self.storage_dir),
            'available_splits': [],
            'files': []
        }
        
        if self.storage_dir.exists():
            for file_path in self.storage_dir.glob("*"):
                info['files'].append(file_path.name)
                
                # Extract split name
                if '_embeddings.npy' in file_path.name:
                    split = file_path.name.replace('_embeddings.npy', '')
                    if split not in info['available_splits']:
                        info['available_splits'].append(split)
        
        return info


if __name__ == "__main__":
    # Test the embedding storage
    storage = EmbeddingStorage()
    
    # Create dummy data for testing
    dummy_embeddings = np.random.randn(10, 1280)
    dummy_labels = np.array([1, 1, 2, 2, 3, 3, 1, 2, 3, 1])
    dummy_paths = [f"test_image_{i}.jpg" for i in range(10)]
    
    # Save
    storage.save_embeddings(
        dummy_embeddings,
        dummy_labels,
        dummy_paths,
        split="test"
    )
    
    # Load
    loaded_embeddings, loaded_labels, loaded_paths, metadata = storage.load_embeddings("test")
    
    print("\nStorage Info:")
    info = storage.get_storage_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

