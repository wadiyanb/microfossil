"""
Main Pipeline Script
EfficientNet Feature Extractor → KNN Classifier Pipeline
"""

import argparse
import os
from pathlib import Path
import numpy as np

from data_preparation import DataLoader
from feature_extraction import EfficientNetFeatureExtractor
from embedding_storage import EmbeddingStorage
from knn_classifier import KNNMicrofossilClassifier


def main():
    parser = argparse.ArgumentParser(description='EfficientNet + KNN Pipeline for Microfossil Classification')
    parser.add_argument('--clusters_path', type=str, default='../Clusters',
                       help='Path to Clusters directory')
    parser.add_argument('--model', type=str, default='efficientnet_b0',
                       choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2'],
                       help='EfficientNet model variant')
    parser.add_argument('--n_neighbors', type=int, default=5,
                       help='Number of neighbors for KNN')
    parser.add_argument('--find_optimal_k', action='store_true',
                       help='Find optimal k value using validation set')
    parser.add_argument('--skip_extraction', action='store_true',
                       help='Skip feature extraction if embeddings exist')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for feature extraction')
    parser.add_argument('--include_augmented', action='store_true', default=True,
                       help='Include augmented images in training')
    
    args = parser.parse_args()
    
    print("="*70)
    print("EfficientNet Feature Extractor → KNN Classifier Pipeline")
    print("="*70)
    
    # Initialize components
    print("\n[1/4] Initializing Data Loader...")
    data_loader = DataLoader(args.clusters_path)
    stats = data_loader.get_statistics()
    
    print("\nDataset Statistics:")
    for key, value in stats.items():
        if key != 'by_cluster':
            print(f"  {key}: {value}")
    print("\nBy Cluster:")
    for cluster, count in stats['by_cluster'].items():
        print(f"  {cluster}: {count}")
    
    # Initialize storage
    storage = EmbeddingStorage()
    
    # Feature Extraction
    print("\n[2/4] Feature Extraction...")
    extractor = EfficientNetFeatureExtractor(model_name=args.model)
    print(f"Using model: {args.model}")
    print(f"Feature dimension: {extractor.get_feature_dim()}")
    print(f"Device: {extractor.device}")
    
    # Extract training features
    if args.skip_extraction and storage.embeddings_exist('train'):
        print("Loading existing training embeddings...")
        X_train, y_train, train_paths, train_metadata = storage.load_embeddings('train')
    else:
        print("Extracting training features...")
        train_data = data_loader.get_training_data(include_augmented=args.include_augmented)
        train_paths, train_labels = zip(*train_data) if train_data else ([], [])
        
        if train_data:
            X_train = extractor.extract_features_batch(list(train_paths), batch_size=args.batch_size)
            y_train = np.array(train_labels)
            
            storage.save_embeddings(
                X_train, y_train, list(train_paths),
                split='train',
                metadata={'model': args.model, 'include_augmented': args.include_augmented}
            )
        else:
            raise ValueError("No training data found!")
    
    # Extract validation features
    if args.skip_extraction and storage.embeddings_exist('val'):
        print("Loading existing validation embeddings...")
        X_val, y_val, val_paths, val_metadata = storage.load_embeddings('val')
    else:
        print("Extracting validation features...")
        val_data = data_loader.get_validation_data()
        val_paths, val_labels = zip(*val_data) if val_data else ([], [])
        
        if val_data:
            X_val = extractor.extract_features_batch(list(val_paths), batch_size=args.batch_size)
            y_val = np.array(val_labels)
            
            storage.save_embeddings(
                X_val, y_val, list(val_paths),
                split='val',
                metadata={'model': args.model}
            )
        else:
            raise ValueError("No validation data found!")
    
    # KNN Classification
    print("\n[3/4] KNN Classification...")
    classifier = KNNMicrofossilClassifier(n_neighbors=args.n_neighbors)
    
    if args.find_optimal_k:
        print("Finding optimal k value...")
        best_k, best_acc = classifier.find_optimal_k(X_train, y_train, X_val, y_val)
        print(f"Using k={best_k} with validation accuracy: {best_acc:.4f}")
    else:
        classifier.train(X_train, y_train)
    
    # Evaluation
    print("\n[4/4] Evaluation...")
    results = classifier.evaluate(X_val, y_val, verbose=True)
    
    # Save model
    model_path = Path("models")
    model_path.mkdir(exist_ok=True)
    model_file = model_path / f"knn_{args.model}_k{args.n_neighbors}.pkl"
    classifier.save_model(str(model_file))
    
    print("\n" + "="*70)
    print("Pipeline completed successfully!")
    print("="*70)
    print(f"\nModel saved to: {model_file}")
    print(f"Embeddings stored in: {storage.storage_dir}")


if __name__ == "__main__":
    main()

