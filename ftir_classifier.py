# 03_ftir_classifier.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# --- Configuration ---
DATA_PATH = 'data/'
SPECTRA_FILE = 'ftir_spectra_clean.csv'  # Output from 02_data_preprocessor.py
LABELS_FILE = 'ftir_labels.csv'    # Output from 01_label_generator.py
N_FUNCTIONAL_GROUPS = 10 

GROUP_NAMES = [
    'Carbonyl (C=O)', 'Hydroxyl (OH)', 'Amine (NH2/NH)', 'Nitrile (C≡N)', 
    'Alkyne (C≡C)', 'Alkene (C=C)', 'Aromatic', 'Halide (C-X)', 
    'Siloxane (Si-O)', 'Carboxylic Acid (OH_Acid)'
]
# --------------------

# === 1. Data Loading: Final Inputs ===
print("1. Loading Final Cleaned CSV Files...")
try:
    X_df = pd.read_csv(os.path.join(DATA_PATH, SPECTRA_FILE))
    y_df = pd.read_csv(os.path.join(DATA_PATH, LABELS_FILE))
    
    # Convert to NumPy
    X = X_df.values
    y = y_df[GROUP_NAMES].values 

except FileNotFoundError as e:
    print(f"FATAL ERROR: Cannot find input CSVs. Ensure 01_label_generator.py and 02_data_preprocessor.py ran successfully.")
    exit()
    
N_SAMPLES, N_POINTS = X.shape
print(f"   Spectra loaded: {N_SAMPLES}, Data points per spectrum: {N_POINTS}")
print("-" * 40)


# === 2. Reshaping for 1D-CNN ===
# Final step before CNN: Add channel dimension
X_processed = X.reshape(N_SAMPLES, N_POINTS, 1)


# === 3. Data Splitting ===
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)
print(f"3. Data Split: Train Samples={X_train.shape[0]}, Test Samples={X_test.shape[0]}")
print("-" * 40)


# === 4. Define the Deep 1D-CNN Model ===
print("4. Defining Deep 1D-CNN Model...")
model = Sequential([
    # Input Layer (must match N_POINTS)
    Conv1D(filters=64, kernel_size=100, activation='relu', input_shape=(N_POINTS, 1)),
    BatchNormalization(),  
    MaxPooling1D(pool_size=8),
    Dropout(0.3),

    Conv1D(filters=128, kernel_size=50, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=8),
    Dropout(0.3),

    Conv1D(filters=256, kernel_size=20, activation='relu'),
    MaxPooling1D(pool_size=4),
    Dropout(0.3),
    
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),

    # Output Layer: Multi-Label Classification
    Dense(N_FUNCTIONAL_GROUPS, activation='sigmoid') 
])


# === 5. Compile and Train the Model ===
print("-" * 40)
print("5. Compiling and Training Model...")

if not os.path.exists('results'): os.makedirs('results')

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('results/best_model.h5', monitor='val_loss', save_best_only=True)
]

model.compile(optimizer=Adam(learning_rate=0.0005), 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    epochs=50,         
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)
print("-" * 40)


# === 6. Evaluation and Prediction ===
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"6. Model Evaluation Complete.")
print(f"   Overall Accuracy (Exact Match): {accuracy*100:.2f}%")

# Prediction function (for final list output)
def predict_functional_groups(spectrum_data, model, group_names, threshold=0.6):
    input_spectrum = spectrum_data.reshape(1, N_POINTS, 1)
    probabilities = model.predict(input_spectrum, verbose=0)[0] 
    predictions = (probabilities >= threshold).astype(int)
    
    results = []
    for name, prob, pred in zip(group_names, probabilities, predictions):
        status = "PRESENT" if pred == 1 else "ABSENT"
        results.append(f"{name}: {status} (Confidence: {prob:.3f})")
    
    return results

# Example prediction on a test sample
sample_index = np.random.randint(0, len(X_test))
sample_spectrum = X_test[sample_index]
actual_labels = y_test[sample_index]

print(f"\n--- Sample Prediction ---")
print(f"Actual Labels: {actual_labels}")

prediction_list = predict_functional_groups(sample_spectrum, model, GROUP_NAMES, threshold=0.6)
print(f"\nPredicted Functional Groups List:")
for result in prediction_list:
    print(f"  {result}")

model.save('results/final_ftir_classifier.h5')
