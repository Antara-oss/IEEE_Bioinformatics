import pandas as pd
import numpy as np
import os

# --- Configuration ---
WINDOW_SIZE = 17
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
aa_to_int = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
DATA_PATH = 'data/2018-06-06-ss.cleaned.csv'
OUTPUT_PATH = 'data/processed_inputs.npy'

def window_and_encode(sequence, window_size=17):
    padding = (window_size - 1) // 2
    padded_seq = "X" * padding + sequence + "X" * padding
    windows = []
    for i in range(len(sequence)):
        window = padded_seq[i:i + window_size]
        encoding = np.zeros((window_size, 21))
        for j, aa in enumerate(window):
            if aa in aa_to_int:
                encoding[j, aa_to_int[aa]] = 1
            else:
                encoding[j, 20] = 1 # 'X' padding
        windows.append(encoding)
    return np.array(windows)

def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    print(f"Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Scaling to 5000 sequences to fix Helix (H) class imbalance
    print("Starting Feature Engineering on 5000 sequences...")
    encoded_windows = []
    for seq in df['seq'][:5000]: 
        encoded_windows.append(window_and_encode(seq, WINDOW_SIZE))

    X = np.concatenate(encoded_windows)
    print(f"Features generated. Final Tensor Shape: {X.shape}") 
    np.save(OUTPUT_PATH, X)

if __name__ == "__main__":
    main()
