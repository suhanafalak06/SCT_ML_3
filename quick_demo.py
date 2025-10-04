"""
Quick Demo: SVM Cat/Dog Classification with Synthetic Data
This demonstrates the complete pipeline with proper output.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.datasets import make_classification
import seaborn as sns
import time
import os
import joblib

print("�🐶 SVM Cat/Dog Classification Demo")
print("=" * 50)

# Create directories
os.makedirs("models", exist_ok=True)

# Step 1: Generate synthetic image-like data
print("📊 Step 1: Generating synthetic image features...")
# Simulate HOG-like features (typical HOG produces ~3000+ features for 64x64 images)
X, y = make_classification(
    n_samples=2000,
    n_features=500,  # Simulating HOG features
    n_informative=300,
    n_redundant=100,
    n_clusters_per_class=1,
    random_state=42
)

print(f"✓ Generated {X.shape[0]} samples with {X.shape[1]} features")
print(f"✓ Classes: 0=Cat ({sum(y==0)} samples), 1=Dog ({sum(y==1)} samples)")
print(f"✓ Classes: {np.unique(y, return_counts=True)}")

# Step 2: Split the data
print("\n🔄 Step 2: Splitting data...")
print("-" * 40)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp
)

print(f"✓ Train set: {X_train.shape[0]} samples")
print(f"✓ Validation set: {X_val.shape[0]} samples") 
print(f"✓ Test set: {X_test.shape[0]} samples")

# Step 3: Feature scaling
print("\n⚙️ Step 3: Scaling features...")
print("-" * 40)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("✓ Features scaled using StandardScaler")

# Step 4: Train basic SVM
print("\n🤖 Step 4: Training basic SVM...")
print("-" * 40)

svm_basic = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
start_time = time.time()
svm_basic.fit(X_train_scaled, y_train)
basic_time = time.time() - start_time

basic_score = svm_basic.score(X_val_scaled, y_val)
print(f"✓ Basic SVM trained in {basic_time:.2f} seconds")
print(f"✓ Validation accuracy: {basic_score:.4f}")

# Step 5: Hyperparameter tuning
print("\n🔧 Step 5: Hyperparameter tuning...")
print("-" * 40)

param_grid = {
    'C': [0.1, 1, 10],
    'gamma': ['scale', 0.01, 0.1],
    'kernel': ['rbf', 'linear']
}

grid_search = GridSearchCV(
    SVC(random_state=42), 
    param_grid, 
    cv=3, 
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

start_time = time.time()
grid_search.fit(X_train_scaled, y_train)
tuning_time = time.time() - start_time

best_svm = grid_search.best_estimator_
tuned_score = best_svm.score(X_val_scaled, y_val)

print(f"✓ Hyperparameter tuning completed in {tuning_time:.2f} seconds")
print(f"✓ Best parameters: {grid_search.best_params_}")
print(f"✓ Best CV score: {grid_search.best_score_:.4f}")
print(f"✓ Validation accuracy: {tuned_score:.4f}")

# Step 6: Final evaluation on test set
print("\n📈 Step 6: Final evaluation...")
print("-" * 40)

# Predictions
y_pred = best_svm.predict(X_test_scaled)
y_prob = best_svm.decision_function(X_test_scaled)
test_accuracy = best_svm.score(X_test_scaled, y_test)

print(f"✓ Test accuracy: {test_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
class_report = classification_report(y_test, y_pred, target_names=['Cat', 'Dog'])
print(class_report)

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# Step 7: Generate visualizations
print("\n📊 Step 7: Generating visualizations...")
print("-" * 40)

# Plot confusion matrix
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.subplot(1, 3, 2)
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

# Feature importance (approximate using SVM weights for linear kernel)
if best_svm.kernel == 'linear':
    plt.subplot(1, 3, 3)
    weights = np.abs(best_svm.coef_[0])
    top_features = np.argsort(weights)[-20:]
    plt.barh(range(len(top_features)), weights[top_features])
    plt.title('Top 20 Feature Weights')
    plt.xlabel('Absolute Weight')
    plt.ylabel('Feature Index')
else:
    plt.subplot(1, 3, 3)
    plt.text(0.5, 0.5, f'Kernel: {best_svm.kernel}\nC: {best_svm.C}\nGamma: {best_svm.gamma}', 
             horizontalalignment='center', verticalalignment='center', 
             transform=plt.gca().transAxes, fontsize=12, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    plt.title('Best Model Parameters')
    plt.axis('off')

plt.tight_layout()
plt.savefig('models/svm_results.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 8: Save model and results
print("\n💾 Step 8: Saving model and results...")
print("-" * 40)

model_data = {
    'svm': best_svm,
    'scaler': scaler,
    'best_params': grid_search.best_params_,
    'best_score': grid_search.best_score_,
    'test_accuracy': test_accuracy
}

joblib.dump(model_data, 'models/svm_cat_dog_model.pkl')

# Save results summary
results_summary = f"""
SVM Cat/Dog Classification Results
================================

Model Performance:
- Test Accuracy: {test_accuracy:.4f}
- ROC AUC: {roc_auc:.4f}
- Best CV Score: {grid_search.best_score_:.4f}

Best Parameters:
{grid_search.best_params_}

Training Time:
- Basic SVM: {basic_time:.2f} seconds
- Hyperparameter Tuning: {tuning_time:.2f} seconds

Data Split:
- Train: {X_train.shape[0]} samples
- Validation: {X_val.shape[0]} samples  
- Test: {X_test.shape[0]} samples

Classification Report:
{class_report}

Confusion Matrix:
{conf_matrix}
"""

with open('models/results_summary.txt', 'w') as f:
    f.write(results_summary)

print("✓ Model saved to 'models/svm_cat_dog_model.pkl'")
print("✓ Results saved to 'models/results_summary.txt'")
print("✓ Visualization saved to 'models/svm_results.png'")

# Step 9: Demonstration of prediction
print("\n🎯 Step 9: Sample predictions...")
print("-" * 40)

# Test on a few samples
sample_indices = np.random.choice(len(X_test), 5, replace=False)
for i, idx in enumerate(sample_indices):
    sample_X = X_test_scaled[idx:idx+1]
    true_label = y_test[idx]
    pred_label = best_svm.predict(sample_X)[0]
    confidence = best_svm.decision_function(sample_X)[0]
    
    true_class = "Cat" if true_label == 0 else "Dog"
    pred_class = "Cat" if pred_label == 0 else "Dog"
    
    print(f"Sample {i+1}: True={true_class}, Predicted={pred_class}, Confidence={confidence:.3f}")

print("\n🎉 SVM Cat/Dog Classification Demo Complete!")
print("=" * 60)
print(f"Final Test Accuracy: {test_accuracy:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print("\nFiles generated:")
print("- models/svm_cat_dog_model.pkl (trained model)")
print("- models/results_summary.txt (detailed results)")
print("- models/svm_results.png (visualizations)")