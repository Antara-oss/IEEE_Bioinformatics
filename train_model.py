import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Input
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Load your synchronized tensors (4603 residues)
X = np.load('data/processed_inputs.npy')
y = np.load('data/processed_labels.npy')

# 2. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Define the Bi-LSTM Architecture
model = Sequential([
    Input(shape=(17, 21)), # Sliding window of 17, 21 features
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.3), # Regularization to prevent overfitting
    Dense(32, activation='relu'),
    Dense(3, activation='softmax') # 3 output neurons for Helix, Sheet, Coil
])

# 4. Compile with Adam Optimizer and Cross-Entropy loss
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# 5. Train the model
print("Initializing Bi-LSTM training on Linux environment...")
history = model.fit(X_train, y_train, 
                    epochs=20, 
                    batch_size=32, 
                    validation_split=0.1)

# 6. Save the results
model.save('protein_model.h5')
print("Model trained and saved as protein_model.h5")

# 7. Generate Figure for IEEE Manuscript
plt.figure(figsize=(10,6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy Curves')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.savefig('accuracy_plot.png')
print("Accuracy plot saved as accuracy_plot.png")
