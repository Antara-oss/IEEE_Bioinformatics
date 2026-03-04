import pandas as pd
import numpy as np

# Load and match sequence count to 5000
df = pd.read_csv('data/2018-06-06-ss.cleaned.csv')
print("Processing labels for 5000 sequences...")

labels_raw = "".join(df['sst3'][:5000].tolist())
label_map = {'H': 0, 'E': 1, 'C': 2}
y = np.array([label_map[l] for l in labels_raw])

print(f"Labels successfully processed. Shape: {y.shape}")
np.save('data/processed_labels.npy', y)
