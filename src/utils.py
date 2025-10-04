"""
Utility functions for the SVM cat/dog classification project.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import classification_report
import joblib


def create_directories():
    """Create necessary project directories."""
    directories = [
        "data/raw/cats",
        "data/raw/dogs", 
        "data/processed",
        "models",
        "notebooks"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def download_sample_data():
    """
    Instructions for downloading the Kaggle dataset.
    """
    instructions = """
    To get the cat/dog dataset:
    
    1. Go to: https://www.kaggle.com/c/dogs-vs-cats/data
    2. Download train.zip
    3. Extract the images
    4. Organize them into:
       - data/raw/cats/ (put cat images here)
       - data/raw/dogs/ (put dog images here)
    
    Note: You'll need a Kaggle account to download the data.
    Alternatively, you can use any cat/dog image dataset with the same structure.
    """
    print(instructions)


def visualize_sample_images(data_dir="data/raw", n_samples=8):
    """
    Visualize sample images from the dataset.
    
    Args:
        data_dir (str): Directory containing the data
        n_samples (int): Number of sample images to show
    """
    fig, axes = plt.subplots(2, n_samples//2, figsize=(15, 6))
    
    cats_dir = os.path.join(data_dir, "cats")
    dogs_dir = os.path.join(data_dir, "dogs")
    
    # Show cat samples
    if os.path.exists(cats_dir):
        cat_files = [f for f in os.listdir(cats_dir) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:n_samples//2]
        
        for i, filename in enumerate(cat_files):
            img_path = os.path.join(cats_dir, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[0, i].imshow(img)
                axes[0, i].set_title(f"Cat {i+1}")
                axes[0, i].axis('off')
    
    # Show dog samples
    if os.path.exists(dogs_dir):
        dog_files = [f for f in os.listdir(dogs_dir) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:n_samples//2]
        
        for i, filename in enumerate(dog_files):
            img_path = os.path.join(dogs_dir, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[1, i].imshow(img)
                axes[1, i].set_title(f"Dog {i+1}")
                axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()


def predict_single_image(image_path, model_path="models/svm_model.pkl", 
                        feature_extractor_path="models/feature_extractor.pkl"):
    """
    Predict the class of a single image.
    
    Args:
        image_path (str): Path to the image
        model_path (str): Path to the trained model
        feature_extractor_path (str): Path to the feature extractor
        
    Returns:
        tuple: (prediction, confidence)
    """
    try:
        # Load model
        model_data = joblib.load(model_path)
        svm = model_data['svm']
        scaler = model_data['scaler']
        
        # Load feature extractor
        from feature_extraction import FeatureExtractor
        extractor = FeatureExtractor.load_feature_extractor(feature_extractor_path)
        
        # Load and preprocess image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Preprocess image (same as training)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = img.astype(np.float32) / 255.0
        
        # Extract features
        features = extractor.extract_features(np.array([img]))
        
        # Apply PCA if used during training
        if extractor.pca is not None:
            features = extractor.pca.transform(features)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = svm.predict(features_scaled)[0]
        confidence = svm.decision_function(features_scaled)[0]
        
        class_name = "Cat" if prediction == 0 else "Dog"
        
        return class_name, confidence
        
    except Exception as e:
        print(f"Error predicting image: {e}")
        return None, None


def evaluate_model_performance(y_true, y_pred, class_names=['Cat', 'Dog']):
    """
    Print detailed model performance metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): List of class names
    """
    print("Detailed Performance Report:")
    print("=" * 40)
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    
    # Calculate per-class accuracy
    for i, class_name in enumerate(class_names):
        class_mask = y_true == i
        class_accuracy = (y_pred[class_mask] == i).mean()
        print(f"{class_name} Accuracy: {class_accuracy:.4f}")


def check_data_balance(data_dir="data/raw"):
    """
    Check the balance of the dataset.
    
    Args:
        data_dir (str): Directory containing the data
    """
    cats_dir = os.path.join(data_dir, "cats")
    dogs_dir = os.path.join(data_dir, "dogs")
    
    n_cats = 0
    n_dogs = 0
    
    if os.path.exists(cats_dir):
        n_cats = len([f for f in os.listdir(cats_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if os.path.exists(dogs_dir):
        n_dogs = len([f for f in os.listdir(dogs_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    total = n_cats + n_dogs
    
    print(f"Dataset Balance:")
    print(f"Cats: {n_cats} ({n_cats/total*100:.1f}%)" if total > 0 else "Cats: 0")
    print(f"Dogs: {n_dogs} ({n_dogs/total*100:.1f}%)" if total > 0 else "Dogs: 0")
    print(f"Total: {total}")
    
    if total > 0 and abs(n_cats - n_dogs) / total > 0.1:
        print("Warning: Dataset is imbalanced (>10% difference)")
    else:
        print("Dataset appears balanced")


def main():
    """Main utility function."""
    print("SVM Cat/Dog Classification - Utility Functions")
    print("=" * 50)
    
    # Create directories
    create_directories()
    
    # Show data download instructions
    download_sample_data()
    
    # Check if data exists and show balance
    if os.path.exists("data/raw"):
        check_data_balance()
    
    # Show sample images if data exists
    if (os.path.exists("data/raw/cats") and os.path.exists("data/raw/dogs") and
        len(os.listdir("data/raw/cats")) > 0 and len(os.listdir("data/raw/dogs")) > 0):
        visualize_sample_images()


if __name__ == "__main__":
    main()