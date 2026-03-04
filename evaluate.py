import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load your updated model and tensors
print("Loading model and testing data...")
X = np.load('data/processed_inputs.npy')
y = np.load('data/processed_labels.npy')
model = tf.keras.models.load_model('protein_model.h5')

# 2. Predict on the whole set to get final Q3 metrics
y_pred = np.argmax(model.predict(X), axis=1)

# 3. Generate Confusion Matrix for the paper
plt.figure(figsize=(8,6))
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['H', 'E', 'C'], yticklabels=['H', 'E', 'C'])
plt.title('Confusion Matrix: Predicted vs Actual Secondary Structure')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('confusion_matrix.png')
print("Confusion Matrix saved as confusion_matrix.png")

# 4. Print the final IEEE Q3 Report
print("\n--- FINAL IEEE Q3 EVALUATION REPORT ---")
print(classification_report(y, y_pred, target_names=['Helix (H)', 'Sheet (E)', 'Coil (C)']))
