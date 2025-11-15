"""
Example Usage Script
Demonstrates how to use individual components of the pipeline
"""

import numpy as np
from data_preparation import DataLoader
from feature_extraction import EfficientNetFeatureExtractor
from embedding_storage import EmbeddingStorage
from knn_classifier import KNNMicrofossilClassifier


def example_data_loading():
    """Example: Loading and exploring the dataset"""
    print("\n" + "="*70)
    print("Example 1: Data Loading")
    print("="*70)
    
    loader = DataLoader("../Clusters")
    
    # Get statistics
    stats = loader.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        if key != 'by_cluster':
            print(f"  {key}: {value}")
    
    print("\nBy Cluster:")
    for cluster, count in stats['by_cluster'].items():
        print(f"  {cluster}: {count}")
    
    # Get training data
    train_data = loader.get_training_data(include_augmented=True)
    print(f"\nTraining samples: {len(train_data)}")
    
    # Get validation data
    val_data = loader.get_validation_data()
    print(f"Validation samples: {len(val_data)}")
    
    return loader, train_data, val_data


def example_feature_extraction():
    """Example: Extracting features from images"""
    print("\n" + "="*70)
    print("Example 2: Feature Extraction")
    print("="*70)
    
    # Initialize extractor
    extractor = EfficientNetFeatureExtractor(model_name='efficientnet_b0')
    print(f"Model: efficientnet_b0")
    print(f"Feature dimension: {extractor.get_feature_dim()}")
    print(f"Device: {extractor.device}")
    
    # Extract features from a single image
    test_image = "../Clusters/Cluster1-Training/01865a.jpg"
    try:
        features = extractor.extract_features(test_image)
        print(f"\nSingle image features shape: {features.shape}")
        print(f"Feature vector sample (first 5): {features[:5]}")
    except FileNotFoundError:
        print(f"\nTest image not found: {test_image}")
    
    return extractor


def example_embedding_storage():
    """Example: Saving and loading embeddings"""
    print("\n" + "="*70)
    print("Example 3: Embedding Storage")
    print("="*70)
    
    storage = EmbeddingStorage("embeddings")
    
    # Create dummy data for demonstration
    dummy_embeddings = np.random.randn(10, 1280)
    dummy_labels = np.array([1, 1, 2, 2, 3, 3, 1, 2, 3, 1])
    dummy_paths = [f"test_image_{i}.jpg" for i in range(10)]
    
    # Save embeddings
    print("\nSaving dummy embeddings...")
    storage.save_embeddings(
        dummy_embeddings,
        dummy_labels,
        dummy_paths,
        split="test",
        metadata={"example": True}
    )
    
    # Load embeddings
    print("\nLoading embeddings...")
    loaded_emb, loaded_lbl, loaded_paths, metadata = storage.load_embeddings("test")
    
    print(f"Loaded embeddings shape: {loaded_emb.shape}")
    print(f"Loaded labels: {loaded_lbl}")
    
    # Get storage info
    info = storage.get_storage_info()
    print(f"\nStorage directory: {info['storage_dir']}")
    print(f"Available splits: {info['available_splits']}")
    
    return storage


def example_knn_classifier():
    """Example: Training and using KNN classifier"""
    print("\n" + "="*70)
    print("Example 4: KNN Classifier")
    print("="*70)
    
    # Create dummy data
    np.random.seed(42)
    X_train = np.random.randn(100, 1280)
    y_train = np.random.randint(1, 4, size=100)
    X_test = np.random.randn(20, 1280)
    y_test = np.random.randint(1, 4, size=20)
    
    # Initialize and train classifier
    classifier = KNNMicrofossilClassifier(n_neighbors=5)
    classifier.train(X_train, y_train)
    
    # Make predictions
    predictions = classifier.predict(X_test)
    print(f"\nPredictions: {predictions[:10]}")
    print(f"True labels: {y_test[:10]}")
    
    # Get probabilities
    probabilities = classifier.predict_proba(X_test)
    print(f"\nProbability shape: {probabilities.shape}")
    print(f"Sample probabilities (first sample): {probabilities[0]}")
    
    # Evaluate
    results = classifier.evaluate(X_test, y_test, verbose=True)
    
    return classifier


def example_full_pipeline():
    """Example: Complete pipeline workflow"""
    print("\n" + "="*70)
    print("Example 5: Full Pipeline Workflow")
    print("="*70)
    
    print("\nThis demonstrates the complete workflow:")
    print("1. Load data")
    print("2. Extract features")
    print("3. Store embeddings")
    print("4. Train KNN")
    print("5. Evaluate")
    
    print("\nTo run the full pipeline, use:")
    print("  python main.py")
    print("\nOr with custom options:")
    print("  python main.py --model efficientnet_b1 --n_neighbors 7 --find_optimal_k")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("EfficientNet + KNN Pipeline - Example Usage")
    print("="*70)
    
    # Run examples
    try:
        loader, train_data, val_data = example_data_loading()
    except Exception as e:
        print(f"Error in data loading: {e}")
    
    try:
        extractor = example_feature_extraction()
    except Exception as e:
        print(f"Error in feature extraction: {e}")
    
    try:
        storage = example_embedding_storage()
    except Exception as e:
        print(f"Error in embedding storage: {e}")
    
    try:
        classifier = example_knn_classifier()
    except Exception as e:
        print(f"Error in KNN classifier: {e}")
    
    example_full_pipeline()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70)
