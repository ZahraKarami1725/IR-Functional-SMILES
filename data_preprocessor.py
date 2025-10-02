# 02_data_preprocessor.py
import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter

# --- Configuration ---
DATA_PATH = 'data/'
# NOTE: Replace with your actual file containing all IR data points. 
# Assume it's a CSV where one column is 'ID' and others are wave numbers (e.g., 4000, 3999, ... 600)
IR_RAW_FILE = 'chemotion_ir_spectra_raw.csv' 
SPECTRA_OUTPUT_FILE = 'ftir_spectra_clean.csv'

# Define the final uniform wave number range (standard for FT-IR)
MIN_WAVE_NUMBER = 600
MAX_WAVE_NUMBER = 4000
WAVE_NUMBER_STEP = 1  # Interpolate to 1 cm-1 steps
# Total points in the final clean spectrum
N_POINTS = int((MAX_WAVE_NUMBER - MIN_WAVE_NUMBER) / WAVE_NUMBER_STEP) + 1
FINAL_WAVE_NUMBERS = np.linspace(MAX_WAVE_NUMBER, MIN_WAVE_NUMBER, N_POINTS)
# --------------------

def process_and_align_spectra(raw_df):
    """
    Cleans, smooths, and aligns all spectra to a uniform wave number grid.
    """
    processed_spectra = []
    
    # Extract actual spectrum columns (assuming first column is ID/SMILES)
    spectrum_cols = [col for col in raw_df.columns if col not in ['ID', 'SMILES']]
    
    total_samples = len(raw_df)
    print(f"Starting spectra processing for {total_samples} samples...")

    # The raw wave numbers are the column headers of the input file
    raw_wave_numbers = np.array([float(col) for col in spectrum_cols if col.replace('.', '', 1).isdigit()])
    
    for i in range(total_samples):
        # 1. Extract the raw intensity values for the current spectrum
        raw_intensities = raw_df.iloc[i][spectrum_cols].values.astype(float)
        
        # 2. Smoothing (Savitzky-Golay Filter) - Essential for real-world IR data
        # Adjust window_length and polyorder based on noise level (must be odd)
        smoothed_intensities = savgol_filter(raw_intensities, window_length=11, polyorder=3)
        
        # 3. Interpolation/Alignment: Map the spectrum to the final uniform grid
        # Use linear interpolation (np.interp)
        aligned_spectrum = np.interp(
            FINAL_WAVE_NUMBERS, # The target (uniform) x-axis
            raw_wave_numbers,   # The source (raw) x-axis
            smoothed_intensities # The source y-axis
        )
        
        # 4. Final Normalization (MinMaxScaler is often applied before CNN)
        # Ensure values are between 0 and 1
        min_val = np.min(aligned_spectrum)
        max_val = np.max(aligned_spectrum)
        normalized_spectrum = (aligned_spectrum - min_val) / (max_val - min_val + 1e-8)
        
        processed_spectra.append(normalized_spectrum)
        
        if (i + 1) % 1000 == 0:
            print(f"   Processed {i+1}/{total_samples} spectra...")

    # Create the final DataFrame
    return pd.DataFrame(processed_spectra, columns=[f'{int(wn)}' for wn in FINAL_WAVE_NUMBERS])

if __name__ == '__main__':
    if not os.path.exists(DATA_PATH): os.makedirs(DATA_PATH)
    
    try:
        # Load the raw IR data
        raw_ir_data = pd.read_csv(os.path.join(DATA_PATH, IR_RAW_FILE))
        
        # 1. Process and Align Spectra
        clean_spectra_df = process_and_align_spectra(raw_ir_data)
        
        # 2. Save Output
        clean_spectra_df.to_csv(os.path.join(DATA_PATH, SPECTRA_OUTPUT_FILE), index=False)
        
        print("\n--- SPECTRA PREPROCESSING SUCCESS ---")
        print(f"Cleaned spectra saved to: {DATA_PATH}{SPECTRA_OUTPUT_FILE}")
        print(f"Final shape: {clean_spectra_df.shape}")
        
    except FileNotFoundError:
        print(f"\nFATAL ERROR: Raw IR file '{IR_RAW_FILE}' not found in '{DATA_PATH}'.")
        print("Please place your raw Chemotion IR data in this location.")