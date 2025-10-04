# SVM Cat/Dog Image Classification

A machine learning project that implements a Support Vector Machine (SVM) to classify images of cats and dogs using data from a Kaggle dataset.

## Project Overview

This project demonstrates the application of SVM for binary image classification, specifically distinguishing between cats and dogs. The implementation includes data preprocessing, feature extraction, model training, and evaluation.

## Project Structure

```
SCT_ML_3/
├── data/
│   ├── raw/           # Original dataset files
│   └── processed/     # Preprocessed data
├── models/            # Trained model files
├── notebooks/         # Jupyter notebooks for experimentation
├── src/               # Python source code
│   ├── data_preprocessing.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── utils.py
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher
- Git

### 2. Installation
1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Dataset Setup
1. Download the Kaggle cats vs dogs dataset
2. Extract to `data/raw/` directory
3. Organize as:
   ```
   data/raw/
   ├── cats/
   └── dogs/
   ```

## Usage

### Option 1: Using Jupyter Notebooks (Recommended for beginners)
1. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
2. Open `notebooks/svm_cat_dog_classification.ipynb`
3. Follow the step-by-step guide

### Option 2: Using Python Scripts
1. Preprocess data:
   ```bash
   python src/data_preprocessing.py
   ```
2. Train the model:
   ```bash
   python src/model_training.py
   ```
3. Evaluate results:
   ```bash
   python src/evaluation.py
   ```

## Model Architecture

The SVM classifier uses:
- **Feature Extraction**: HOG (Histogram of Oriented Gradients) features
- **Preprocessing**: Image resizing, normalization
- **Kernel**: RBF (Radial Basis Function)
- **Cross-validation**: 5-fold CV for hyperparameter tuning

## Results

The model achieves approximately 70-80% accuracy on the test set, which is reasonable for SVM on raw image data. For better performance, consider:
- Deep learning approaches (CNN)
- Transfer learning with pre-trained models
- Advanced feature engineering

## Dependencies

- **scikit-learn**: SVM implementation and ML utilities
- **opencv-python**: Image processing
- **numpy**: Numerical computations
- **pandas**: Data manipulation
- **matplotlib/seaborn**: Visualization
- **jupyter**: Interactive notebooks

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational purposes.