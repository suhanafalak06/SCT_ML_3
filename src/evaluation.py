"""
Evaluation module for the SVM cat/dog classifier.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, precision_recall_curve
)
from model_training import SVMTrainer
import os


class ModelEvaluator:
    """Class for evaluating trained models."""
    
    def __init__(self, model_path="models/svm_model.pkl"):
        """
        Initialize evaluator with a trained model.
        
        Args:
            model_path (str): Path to the saved model
        """
        self.trainer = SVMTrainer.load_model(model_path)
        
    def evaluate_test_set(self, X_test, y_test):
        """
        Evaluate the model on the test set.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Comprehensive evaluation results
        """
        print("Evaluating model on test set...")
        
        # Scale features
        X_test_scaled = self.trainer.scaler.transform(X_test)
        
        # Make predictions
        y_pred = self.trainer.svm.predict(X_test_scaled)
        y_prob = self.trainer.svm.decision_function(X_test_scaled)
        
        # Calculate metrics
        accuracy = self.trainer.svm.score(X_test_scaled, y_test)
        class_report = classification_report(
            y_test, y_pred, target_names=['Cat', 'Dog'], output_dict=True
        )
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(recall, precision)
        
        results = {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'predictions': y_pred,
            'probabilities': y_prob,
            'roc_curve': (fpr, tpr, roc_auc),
            'pr_curve': (precision, recall, pr_auc)
        }
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")
        
        return results
    
    def plot_confusion_matrix(self, conf_matrix, save_path="models/confusion_matrix.png"):
        """
        Plot and save confusion matrix.
        
        Args:
            conf_matrix (np.ndarray): Confusion matrix
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog']
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Confusion matrix saved to {save_path}")
    
    def plot_roc_curve(self, fpr, tpr, roc_auc, save_path="models/roc_curve.png"):
        """
        Plot and save ROC curve.
        
        Args:
            fpr (np.ndarray): False positive rates
            tpr (np.ndarray): True positive rates
            roc_auc (float): Area under ROC curve
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"ROC curve saved to {save_path}")
    
    def plot_precision_recall_curve(self, precision, recall, pr_auc, 
                                  save_path="models/pr_curve.png"):
        """
        Plot and save Precision-Recall curve.
        
        Args:
            precision (np.ndarray): Precision values
            recall (np.ndarray): Recall values
            pr_auc (float): Area under PR curve
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"PR curve saved to {save_path}")
    
    def generate_evaluation_report(self, results, save_path="models/evaluation_report.txt"):
        """
        Generate and save a comprehensive evaluation report.
        
        Args:
            results (dict): Evaluation results
            save_path (str): Path to save the report
        """
        report_lines = [
            "SVM Cat/Dog Classification - Evaluation Report",
            "=" * 50,
            "",
            f"Overall Accuracy: {results['accuracy']:.4f}",
            f"ROC AUC: {results['roc_curve'][2]:.4f}",
            f"PR AUC: {results['pr_curve'][2]:.4f}",
            "",
            "Classification Report:",
            "-" * 30,
        ]
        
        # Add classification report details
        class_report = results['classification_report']
        for class_name in ['0', '1']:  # Cat, Dog
            label = 'Cat' if class_name == '0' else 'Dog'
            if class_name in class_report:
                metrics = class_report[class_name]
                report_lines.extend([
                    f"{label}:",
                    f"  Precision: {metrics['precision']:.4f}",
                    f"  Recall: {metrics['recall']:.4f}",
                    f"  F1-score: {metrics['f1-score']:.4f}",
                    f"  Support: {metrics['support']}",
                    ""
                ])
        
        # Add macro/weighted averages
        for avg_type in ['macro avg', 'weighted avg']:
            if avg_type in class_report:
                metrics = class_report[avg_type]
                report_lines.extend([
                    f"{avg_type.title()}:",
                    f"  Precision: {metrics['precision']:.4f}",
                    f"  Recall: {metrics['recall']:.4f}",
                    f"  F1-score: {metrics['f1-score']:.4f}",
                    ""
                ])
        
        # Add confusion matrix
        conf_matrix = results['confusion_matrix']
        report_lines.extend([
            "Confusion Matrix:",
            "-" * 20,
            f"         Predicted",
            f"         Cat  Dog",
            f"Actual Cat {conf_matrix[0,0]:3d} {conf_matrix[0,1]:4d}",
            f"       Dog {conf_matrix[1,0]:3d} {conf_matrix[1,1]:4d}",
            ""
        ])
        
        # Save report
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        print(f"Evaluation report saved to {save_path}")


def main():
    """Main function to run model evaluation."""
    # Load test data
    data = np.load("data/processed/features.npz")
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"Loaded test data: {X_test.shape}")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate on test set
    results = evaluator.evaluate_test_set(X_test, y_test)
    
    # Generate visualizations
    evaluator.plot_confusion_matrix(results['confusion_matrix'])
    
    fpr, tpr, roc_auc = results['roc_curve']
    evaluator.plot_roc_curve(fpr, tpr, roc_auc)
    
    precision, recall, pr_auc = results['pr_curve']
    evaluator.plot_precision_recall_curve(precision, recall, pr_auc)
    
    # Generate comprehensive report
    evaluator.generate_evaluation_report(results)
    
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()