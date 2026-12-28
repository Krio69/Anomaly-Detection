
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Point relatively to MediaPipeSkeleton/custom_dataset
DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "custom_dataset")
TARGET_TIMESTEPS = 30  
FEATURE_DIMENSION = 132  

def parse_custom_coordinate_tracks():
    X_sequences = []
    y_labels = []
    categories = ['Normal', 'Abnormal']
    
    for category_idx, category_name in enumerate(categories):
        class_folder_path = os.path.join(DATASET_PATH, category_name)
        if not os.path.exists(class_folder_path):
            continue
            
        for track_folder in os.listdir(class_folder_path):
            track_path = os.path.join(class_folder_path, track_folder)
            coords_file = os.path.join(track_path, "skeleton_coords.txt")
            
            if os.path.exists(coords_file):
                try:
                    coordinate_matrix = np.loadtxt(coords_file)
                    if len(coordinate_matrix) < TARGET_TIMESTEPS:
                        continue
                        
                    for start_idx in range(0, len(coordinate_matrix) - TARGET_TIMESTEPS + 1, 3):
                        sub_sequence = coordinate_matrix[start_idx : start_idx + TARGET_TIMESTEPS]
                        X_sequences.append(sub_sequence)
                        y_labels.append(category_idx)
                except Exception as e:
                    print(f"Error parsing file {coords_file}: {e}")
                    
    return np.array(X_sequences), np.array(y_labels)

def main():
    X, y = parse_custom_coordinate_tracks()
    if len(X) == 0:
        print(f"[CRITICAL] Dataset path empty at {DATASET_PATH}! Sort your track folders there first.")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_train_cat = to_categorical(y_train, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)
    
    model = Sequential([
        Input(shape=(TARGET_TIMESTEPS, FEATURE_DIMENSION)),
        LSTM(64, return_sequences=True),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(2, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train_cat, epochs=30, batch_size=16, validation_data=(X_test, y_test_cat))
    
    model_dir = os.path.join(os.path.dirname(DATASET_PATH), "models")
    os.makedirs(model_dir, exist_ok=True)
    model.save(os.path.join(model_dir, "custom_hac_lstm_model.h5"))
    print(f"[SUCCESS] Model saved to {model_dir}/custom_hac_lstm_model.h5")

if __name__ == "__main__":
    main()