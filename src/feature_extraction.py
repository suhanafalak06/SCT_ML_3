"""
Feature extraction module for image classification.
"""

import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from tqdm import tqdm
import joblib


class FeatureExtractor:
    """Class for extracting features from images."""
    
    def __init__(self, method='hog'):
        """
        Initialize feature extractor.
        
        Args:
            method (str): Feature extraction method ('hog', 'pixel', 'combined')
        """
        self.method = method
        self.pca = None
        
    def extract_hog_features(self, images):
        """
        Extract HOG (Histogram of Oriented Gradients) features.
        
        Args:
            images (np.ndarray): Array of images
            
        Returns:
            np.ndarray: HOG features
        """
        hog_features = []
        
        for img in tqdm(images, desc="Extracting HOG features"):
            # Extract HOG features
            features = hog(
                img,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                visualize=False,
                feature_vector=True
            )
            hog_features.append(features)
        
        return np.array(hog_features)
    
    def extract_pixel_features(self, images):
        """
        Extract raw pixel features (flattened images).
        
        Args:
            images (np.ndarray): Array of images
            
        Returns:
            np.ndarray: Flattened pixel features
        """
        return images.reshape(len(images), -1)
    
    def extract_statistical_features(self, images):
        """
        Extract statistical features from images.
        
        Args:
            images (np.ndarray): Array of images
            
        Returns:
            np.ndarray: Statistical features
        """
        features = []
        
        for img in tqdm(images, desc="Extracting statistical features"):
            stats = [
                np.mean(img),      # Mean intensity
                np.std(img),       # Standard deviation
                np.median(img),    # Median intensity
                np.min(img),       # Minimum intensity
                np.max(img),       # Maximum intensity
                np.percentile(img, 25),  # 25th percentile
                np.percentile(img, 75),  # 75th percentile
            ]
            features.append(stats)
        
        return np.array(features)
    
    def extract_features(self, images):
        """
        Extract features using the specified method.
        
        Args:
            images (np.ndarray): Array of images
            
        Returns:
            np.ndarray: Extracted features
        """
        if self.method == 'hog':
            return self.extract_hog_features(images)
        elif self.method == 'pixel':
            return self.extract_pixel_features(images)
        elif self.method == 'statistical':
            return self.extract_statistical_features(images)
        elif self.method == 'combined':
            # Combine HOG and statistical features
            hog_feat = self.extract_hog_features(images)
            stat_feat = self.extract_statistical_features(images)
            return np.hstack([hog_feat, stat_feat])
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def apply_pca(self, X_train, X_val, X_test, n_components=0.95):
        """
        Apply PCA for dimensionality reduction.
        
        Args:
            X_train, X_val, X_test: Feature arrays
            n_components: Number of components or variance ratio to keep
            
        Returns:
            tuple: Transformed feature arrays
        """
        print(f"Applying PCA with {n_components} components...")
        
        # Fit PCA on training data
        self.pca = PCA(n_components=n_components)
        X_train_pca = self.pca.fit_transform(X_train)
        
        # Transform validation and test data
        X_val_pca = self.pca.transform(X_val)
        X_test_pca = self.pca.transform(X_test)
        
        print(f"PCA reduced features from {X_train.shape[1]} to {X_train_pca.shape[1]}")
        print(f"Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.3f}")
        
        return X_train_pca, X_val_pca, X_test_pca
    
    def save_feature_extractor(self, filename="models/feature_extractor.pkl"):
        """
        Save the feature extractor (including PCA if fitted).
        
        Args:
            filename (str): Path to save the extractor
        """
        extractor_data = {
            'method': self.method,
            'pca': self.pca
        }
        joblib.dump(extractor_data, filename)
        print(f"Feature extractor saved to {filename}")
    
    @classmethod
    def load_feature_extractor(cls, filename="models/feature_extractor.pkl"):
        """
        Load a saved feature extractor.
        
        Args:
            filename (str): Path to the saved extractor
            
        Returns:
            FeatureExtractor: Loaded extractor
        """
        extractor_data = joblib.load(filename)
        extractor = cls(method=extractor_data['method'])
        extractor.pca = extractor_data['pca']
        return extractor


def main():
    """Main function to run feature extraction."""
    # Load processed data
    data = np.load("data/processed/processed_data.npz")
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    
    print(f"Loaded data shapes:")
    print(f"Train: {X_train.shape}")
    print(f"Val: {X_val.shape}")
    print(f"Test: {X_test.shape}")
    
    # Initialize feature extractor
    extractor = FeatureExtractor(method='hog')
    
    # Extract features
    print("Extracting features...")
    X_train_features = extractor.extract_features(X_train)
    X_val_features = extractor.extract_features(X_val)
    X_test_features = extractor.extract_features(X_test)
    
    print(f"Feature shapes:")
    print(f"Train: {X_train_features.shape}")
    print(f"Val: {X_val_features.shape}")
    print(f"Test: {X_test_features.shape}")
    
    # Apply PCA (optional)
    X_train_pca, X_val_pca, X_test_pca = extractor.apply_pca(
        X_train_features, X_val_features, X_test_features
    )
    
    # Save features
    np.savez_compressed(
        "data/processed/features.npz",
        X_train=X_train_pca, X_val=X_val_pca, X_test=X_test_pca,
        y_train=data['y_train'], y_val=data['y_val'], y_test=data['y_test']
    )
    
    # Save feature extractor
    extractor.save_feature_extractor()
    
    print("Feature extraction completed!")


if __name__ == "__main__":
    main()