# EfficientNet + KNN Pipeline for Microfossil Classification

A complete pipeline for classifying microfossil images using EfficientNet as a feature extractor and K-Nearest Neighbors (KNN) as the classifier.

## 🧠 Pipeline Overview

The workflow consists of four main stages:

1. **Data Preparation** - Loads and organizes images from cluster directories
2. **Feature Extraction** - Uses pre-trained EfficientNet to extract feature embeddings
3. **Embedding Storage** - Saves/loads embeddings for efficient reuse
4. **Classification** - KNN classifier for cluster prediction

## 📁 Project Structure

```
EfficientNet_KNN_Pipeline/
├── data_preparation.py      # Data loading and organization
├── feature_extraction.py    # EfficientNet feature extractor
├── embedding_storage.py     # Embedding save/load utilities
├── knn_classifier.py        # KNN classifier implementation
├── main.py                  # Main pipeline script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

**Basic usage:**
```bash
python main.py
```

**With custom parameters:**
```bash
python main.py --model efficientnet_b1 --n_neighbors 7 --find_optimal_k
```

**Skip feature extraction if embeddings exist:**
```bash
python main.py --skip_extraction
```

## 📊 Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--clusters_path` | `../Clusters` | Path to Clusters directory |
| `--model` | `efficientnet_b0` | EfficientNet variant (b0, b1, b2) |
| `--n_neighbors` | `5` | Number of neighbors for KNN |
| `--find_optimal_k` | `False` | Find optimal k using validation set |
| `--skip_extraction` | `False` | Skip extraction if embeddings exist |
| `--batch_size` | `32` | Batch size for feature extraction |
| `--include_augmented` | `True` | Include augmented images in training |

## 🔧 Module Details

### Data Preparation (`data_preparation.py`)

- Loads images from cluster directories (Cluster1, Cluster2, Cluster3)
- Organizes training/validation splits
- Handles augmented images
- Provides dataset statistics

**Usage:**
```python
from data_preparation import DataLoader

loader = DataLoader("../Clusters")
train_data = loader.get_training_data(include_augmented=True)
val_data = loader.get_validation_data()
stats = loader.get_statistics()
```

### Feature Extraction (`feature_extraction.py`)

- Uses pre-trained EfficientNet models (b0, b1, b2)
- Extracts fixed-size feature vectors
- Supports batch processing
- Automatic GPU/CPU detection

**Usage:**
```python
from feature_extraction import EfficientNetFeatureExtractor

extractor = EfficientNetFeatureExtractor(model_name='efficientnet_b0')
features = extractor.extract_features("path/to/image.jpg")
batch_features = extractor.extract_features_batch(image_paths, batch_size=32)
```

### Embedding Storage (`embedding_storage.py`)

- Saves embeddings as numpy arrays
- Stores labels and image paths
- Includes metadata (feature dim, sample count, etc.)
- Enables fast reloading without re-extraction

**Usage:**
```python
from embedding_storage import EmbeddingStorage

storage = EmbeddingStorage("embeddings")
storage.save_embeddings(embeddings, labels, paths, split='train')
embeddings, labels, paths, metadata = storage.load_embeddings('train')
```

### KNN Classifier (`knn_classifier.py`)

- Implements K-Nearest Neighbors classification
- Supports distance-weighted voting
- Includes evaluation metrics
- Can find optimal k value automatically

**Usage:**
```python
from knn_classifier import KNNMicrofossilClassifier

classifier = KNNMicrofossilClassifier(n_neighbors=5)
classifier.train(X_train, y_train)
predictions = classifier.predict(X_test)
results = classifier.evaluate(X_test, y_test)
```

## 📈 Expected Output

The pipeline will:

1. Display dataset statistics
2. Extract features from all images (or load existing)
3. Train KNN classifier
4. Evaluate on validation set
5. Save the trained model
6. Display classification report and confusion matrix

**Example output:**
```
Dataset Statistics:
  training: 92
  training_with_augmented: 255
  validation: 96
  total: 351

[2/4] Feature Extraction...
Extracting training features...
Extracting features: 100%|████████| 8/8 [00:45<00:00,  5.67s/it]

[3/4] KNN Classification...
Training KNN classifier with 5 neighbors...

[4/4] Evaluation...
Accuracy: 0.8542 (85.42%)

Classification Report:
              precision    recall  f1-score   support
    Cluster1       0.89      0.85      0.87        41
    Cluster2       0.79      0.86      0.82        14
    Cluster3       0.88      0.88      0.88        41
```

## 💾 Output Files

After running the pipeline, you'll find:

- `embeddings/` - Directory containing:
  - `train_embeddings.npy` - Training feature vectors
  - `train_labels.npy` - Training cluster labels
  - `train_paths.pkl` - Training image paths
  - `train_metadata.json` - Training metadata
  - `val_embeddings.npy` - Validation feature vectors
  - `val_labels.npy` - Validation cluster labels
  - `val_paths.pkl` - Validation image paths
  - `val_metadata.json` - Validation metadata

- `models/` - Directory containing:
  - `knn_efficientnet_b0_k5.pkl` - Trained KNN model

## 🎯 Tips for Best Results

1. **Model Selection**: Larger models (b1, b2) may give better features but are slower
2. **Optimal K**: Use `--find_optimal_k` to automatically find the best k value
3. **Augmented Data**: Keep `--include_augmented` enabled for better training
4. **Batch Size**: Adjust `--batch_size` based on your GPU memory
5. **Skip Extraction**: Use `--skip_extraction` after first run to save time

## 🔍 Troubleshooting

**Out of Memory:**
- Reduce `--batch_size` (try 16 or 8)
- Use smaller EfficientNet model (b0 instead of b1/b2)

**Slow Feature Extraction:**
- Enable GPU if available (automatic)
- Use `--skip_extraction` after first run
- Reduce batch size if memory constrained

**Low Accuracy:**
- Try `--find_optimal_k` to find best k value
- Experiment with different EfficientNet models
- Check if augmented images are included

## 📝 Notes

- The pipeline automatically detects GPU/CPU
- Embeddings are saved to avoid re-extraction
- Cluster labels are: 1 (Cluster1), 2 (Cluster2), 3 (Cluster3)
- Augmented images are only available for Cluster1

## 🧪 Testing Individual Modules

Each module can be tested independently:

```bash
python data_preparation.py
python feature_extraction.py
python embedding_storage.py
python knn_classifier.py
```

