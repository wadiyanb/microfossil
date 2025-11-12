"""
Data Preparation Module
Loads and organizes microfossil images from cluster directories
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict
from PIL import Image
import numpy as np


class DataLoader:
    """Handles loading and organizing image data from cluster directories"""
    
    def __init__(self, clusters_base_path: str):
        """
        Initialize DataLoader
        
        Args:
            clusters_base_path: Path to the Clusters directory
        """
        self.clusters_base_path = Path(clusters_base_path)
        self.cluster_dirs = {
            'Cluster1': {
                'training': self.clusters_base_path / 'Cluster1-Training',
                'validation': self.clusters_base_path / 'Cluster1-Validation',
                'augmented': self.clusters_base_path / 'Cluster1-Training-Augmented'
            },
            'Cluster3': {
                'training': self.clusters_base_path / 'Cluster3-Training',
                'validation': self.clusters_base_path / 'Cluster3-Validation'
            }
        }
    
    def load_images_from_dir(self, directory: Path) -> List[Tuple[str, int]]:
        """
        Load all images from a directory
        
        Args:
            directory: Path to directory containing images
            
        Returns:
            List of tuples (image_path, cluster_label)
        """
        if not directory.exists():
            return []
        
        images = []
        cluster_label = int(directory.name.split('-')[0].replace('Cluster', ''))
        
        for img_file in directory.glob('*.jpg'):
            images.append((str(img_file), cluster_label))
        
        return images
    
    def get_training_data(self, include_augmented: bool = True) -> List[Tuple[str, int]]:
        """
        Get all training images with their cluster labels
        
        Args:
            include_augmented: Whether to include augmented images from Cluster1
            
        Returns:
            List of (image_path, cluster_label) tuples
        """
        training_data = []
        
        for cluster_name, dirs in self.cluster_dirs.items():
            # For Cluster1: Only load augmented images (skip regular training)
            if cluster_name == 'Cluster1':
                if include_augmented:
                    aug_dir = dirs.get('augmented')
                    if aug_dir:
                        training_data.extend(self.load_images_from_dir(aug_dir))
            else:
                # For other clusters (e.g., Cluster3): Load regular training images
                train_dir = dirs.get('training')
                if train_dir:
                    training_data.extend(self.load_images_from_dir(train_dir))
        
        return training_data
    
    def get_validation_data(self) -> List[Tuple[str, int]]:
        """
        Get all validation images with their cluster labels
        
        Returns:
            List of (image_path, cluster_label) tuples
        """
        validation_data = []
        
        for cluster_name, dirs in self.cluster_dirs.items():
            val_dir = dirs.get('validation')
            if val_dir:
                validation_data.extend(self.load_images_from_dir(val_dir))
        
        return validation_data
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the dataset
        
        Returns:
            Dictionary with dataset statistics
        """
        train_data = self.get_training_data(include_augmented=False)
        train_aug = self.get_training_data(include_augmented=True)
        val_data = self.get_validation_data()
        
        stats = {
            'training': len(train_data),
            'training_with_augmented': len(train_aug),
            'validation': len(val_data),
            'augmented': len(train_aug) - len(train_data),
            'total': len(train_aug) + len(val_data)
        }
        
        # Count by cluster
        cluster_counts = {}
        for img_path, label in train_aug + val_data:
            cluster_key = f'Cluster{label}'
            if cluster_key not in cluster_counts:
                cluster_counts[cluster_key] = 0
            cluster_counts[cluster_key] += 1
        
        stats['by_cluster'] = cluster_counts
        
        return stats
    
    def load_image(self, image_path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Load and preprocess a single image
        
        Args:
            image_path: Path to image file
            target_size: Target size for resizing (width, height)
            
        Returns:
            Numpy array of the image
        """
        img = Image.open(image_path).convert('RGB')
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        return np.array(img)


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader("../Clusters")
    stats = loader.get_statistics()
    
    print("Dataset Statistics:")
    print("=" * 50)
    for key, value in stats.items():
        if key != 'by_cluster':
            print(f"{key}: {value}")
    
    print("\nBy Cluster:")
    for cluster, count in stats['by_cluster'].items():
        print(f"  {cluster}: {count}")

