"""
Data preprocessing module for cat/dog image classification.
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib


class ImageDataProcessor:
    """Class for processing image data for SVM classification."""
    
    def __init__(self, data_dir="data/raw", target_size=(64, 64)):
        """
        Initialize the data processor.
        
        Args:
            data_dir (str): Directory containing raw data
            target_size (tuple): Target size for image resizing
        """
        self.data_dir = data_dir
        self.target_size = target_size
        self.images = []
        self.labels = []
        
    def load_images(self, max_images_per_class=1000):
        """
        Load and preprocess images from the dataset.
        
        Args:
            max_images_per_class (int): Maximum number of images per class
        """
        print("Loading images...")
        
        # Define class directories
        cats_dir = os.path.join(self.data_dir, "cats")
        dogs_dir = os.path.join(self.data_dir, "dogs")
        
        # Load cat images
        if os.path.exists(cats_dir):
            cat_files = os.listdir(cats_dir)[:max_images_per_class]
            for filename in tqdm(cat_files, desc="Loading cats"):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(cats_dir, filename)
                    img = self._preprocess_image(img_path)
                    if img is not None:
                        self.images.append(img)
                        self.labels.append(0)  # 0 for cats
        
        # Load dog images
        if os.path.exists(dogs_dir):
            dog_files = os.listdir(dogs_dir)[:max_images_per_class]
            for filename in tqdm(dog_files, desc="Loading dogs"):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(dogs_dir, filename)
                    img = self._preprocess_image(img_path)
                    if img is not None:
                        self.images.append(img)
                        self.labels.append(1)  # 1 for dogs
        
        print(f"Loaded {len(self.images)} images total")
        print(f"Cats: {sum(1 for label in self.labels if label == 0)}")
        print(f"Dogs: {sum(1 for label in self.labels if label == 1)}")
        
    def _preprocess_image(self, img_path):
        """
        Preprocess a single image.
        
        Args:
            img_path (str): Path to the image file
            
        Returns:
            np.ndarray: Preprocessed image or None if error
        """
        try:
            # Read image
            img = cv2.imread(img_path)
            if img is None:
                return None
                
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, self.target_size)
            
            # Convert to grayscale for HOG features
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            # Normalize pixel values
            img = img.astype(np.float32) / 255.0
            
            return img
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            return None
    
    def split_data(self, test_size=0.2, val_size=0.1, random_state=42):
        """
        Split data into train, validation, and test sets.
        
        Args:
            test_size (float): Proportion of test data
            val_size (float): Proportion of validation data
            random_state (int): Random seed
            
        Returns:
            tuple: Split data (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        if not self.images:
            raise ValueError("No images loaded. Call load_images() first.")
        
        X = np.array(self.images)
        y = np.array(self.labels)
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        print(f"Data split completed:")
        print(f"Train: {len(X_train)} samples")
        print(f"Validation: {len(X_val)} samples")
        print(f"Test: {len(X_test)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """
        Save processed data to disk.
        
        Args:
            X_train, X_val, X_test: Feature arrays
            y_train, y_val, y_test: Label arrays
        """
        os.makedirs("data/processed", exist_ok=True)
        
        # Save as compressed numpy arrays
        np.savez_compressed(
            "data/processed/processed_data.npz",
            X_train=X_train, X_val=X_val, X_test=X_test,
            y_train=y_train, y_val=y_val, y_test=y_test
        )
        
        print("Processed data saved to data/processed/processed_data.npz")


def main():
    """Main function to run data preprocessing."""
    # Initialize processor
    processor = ImageDataProcessor()
    
    # Load images (adjust max_images_per_class based on your needs)
    processor.load_images(max_images_per_class=1000)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = processor.split_data()
    
    # Save processed data
    processor.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test)


if __name__ == "__main__":
    main()