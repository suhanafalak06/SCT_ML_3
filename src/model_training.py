"""
Model training module for SVM cat/dog classification.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import os
import time


class SVMTrainer:
    """Class for training SVM models."""
    
    def __init__(self):
        """Initialize the SVM trainer."""
        self.svm = None
        self.scaler = StandardScaler()
        self.best_params = None
        
    def train_basic_svm(self, X_train, y_train, kernel='rbf', C=1.0, gamma='scale'):
        """
        Train a basic SVM model.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            kernel (str): SVM kernel type
            C (float): Regularization parameter
            gamma (str or float): Kernel coefficient
        """
        print("Training basic SVM...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Initialize and train SVM
        self.svm = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
        start_time = time.time()
        self.svm.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        print(f"Basic SVM training completed in {training_time:.2f} seconds")
        
    def hyperparameter_tuning(self, X_train, y_train, cv_folds=3):
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            cv_folds (int): Number of cross-validation folds
        """
        print("Starting hyperparameter tuning...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Define parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
            'kernel': ['rbf', 'linear']
        }
        
        # Perform grid search
        svm = SVC(random_state=42)
        grid_search = GridSearchCV(
            svm, param_grid, cv=cv_folds, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        start_time = time.time()
        grid_search.fit(X_train_scaled, y_train)
        tuning_time = time.time() - start_time
        
        # Store best model and parameters
        self.svm = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print(f"Hyperparameter tuning completed in {tuning_time:.2f} seconds")
        print(f"Best parameters: {self.best_params}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
    def cross_validate(self, X_train, y_train, cv_folds=5):
        """
        Perform cross-validation on the trained model.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            cv_folds (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation results
        """
        if self.svm is None:
            raise ValueError("No model trained. Call train_basic_svm() or hyperparameter_tuning() first.")
        
        print("Performing cross-validation...")
        
        # Scale features
        X_train_scaled = self.scaler.transform(X_train)
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            self.svm, X_train_scaled, y_train, 
            cv=cv_folds, scoring='accuracy'
        )
        
        results = {
            'cv_scores': cv_scores,
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std()
        }
        
        print(f"Cross-validation results:")
        print(f"Scores: {cv_scores}")
        print(f"Mean: {results['mean_score']:.4f} (+/- {results['std_score'] * 2:.4f})")
        
        return results
        
    def evaluate(self, X_val, y_val):
        """
        Evaluate the model on validation data.
        
        Args:
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation labels
            
        Returns:
            dict: Evaluation results
        """
        if self.svm is None:
            raise ValueError("No model trained. Call train_basic_svm() or hyperparameter_tuning() first.")
        
        print("Evaluating model on validation data...")
        
        # Scale features
        X_val_scaled = self.scaler.transform(X_val)
        
        # Make predictions
        y_pred = self.svm.predict(X_val_scaled)
        score = self.svm.score(X_val_scaled, y_val)
        
        # Generate reports
        class_report = classification_report(y_val, y_pred, target_names=['Cat', 'Dog'])
        conf_matrix = confusion_matrix(y_val, y_pred)
        
        results = {
            'accuracy': score,
            'predictions': y_pred,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix
        }
        
        print(f"Validation Accuracy: {score:.4f}")
        print("\nClassification Report:")
        print(class_report)
        print("\nConfusion Matrix:")
        print(conf_matrix)
        
        return results
    
    def save_model(self, filename="models/svm_model.pkl"):
        """
        Save the trained model and scaler.
        
        Args:
            filename (str): Path to save the model
        """
        if self.svm is None:
            raise ValueError("No model trained. Cannot save.")
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        model_data = {
            'svm': self.svm,
            'scaler': self.scaler,
            'best_params': self.best_params
        }
        
        joblib.dump(model_data, filename)
        print(f"Model saved to {filename}")
    
    @classmethod
    def load_model(cls, filename="models/svm_model.pkl"):
        """
        Load a saved model.
        
        Args:
            filename (str): Path to the saved model
            
        Returns:
            SVMTrainer: Loaded trainer with model
        """
        model_data = joblib.load(filename)
        
        trainer = cls()
        trainer.svm = model_data['svm']
        trainer.scaler = model_data['scaler']
        trainer.best_params = model_data.get('best_params')
        
        return trainer


def main():
    """Main function to run model training."""
    # Load features
    data = np.load("data/processed/features.npz")
    X_train = data['X_train']
    X_val = data['X_val']
    y_train = data['y_train']
    y_val = data['y_val']
    
    print(f"Loaded feature data:")
    print(f"Train: {X_train.shape}")
    print(f"Val: {X_val.shape}")
    
    # Initialize trainer
    trainer = SVMTrainer()
    
    # Option 1: Quick training with default parameters
    # trainer.train_basic_svm(X_train, y_train)
    
    # Option 2: Hyperparameter tuning (recommended but slower)
    trainer.hyperparameter_tuning(X_train, y_train, cv_folds=3)
    
    # Cross-validation
    cv_results = trainer.cross_validate(X_train, y_train)
    
    # Evaluation
    eval_results = trainer.evaluate(X_val, y_val)
    
    # Save model
    trainer.save_model()
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()