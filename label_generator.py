import pandas as pd
from rdkit import Chem
import os

# --- Configuration ---
DATA_PATH = 'data/'
# NOTE: Replace 'chemotion_smiles_raw.csv' with the actual file name containing SMILES from your Chemotion download
SMILES_INPUT_FILE = 'chemotion_smiles_raw.csv' 
LABELS_OUTPUT_FILE = 'ftir_labels.csv'
SMILES_COLUMN_NAME = 'SMILES' # Ensure this matches your column name

# 10 Functional Groups using SMARTS Patterns
SMARTS_PATTERNS = {
    'Carbonyl (C=O)': '[CX3](=O)[#6]',          
    'Hydroxyl (OH)': '[#8H]',                   
    'Amine (NH2/NH)': '[NX3;H1,H2]',            
    'Nitrile (C≡N)': '[C]#[N]',                 
    'Alkyne (C≡C)': '[C]#[C]',                  
    'Alkene (C=C)': '[C]=[C]',                  
    'Aromatic': 'c1ccccc1',                     
    'Halide (C-X)': '[#6][#9,#17,#35,#53]',     
    'Siloxane (Si-O)': '[Si][#8]',              
    'Carboxylic Acid (OH_Acid)': '[CX3](=O)[OX1H1]' 
}
GROUP_NAMES = list(SMARTS_PATTERNS.keys())
# --------------------

def assign_functional_group_labels(smiles_series):
    """
    Uses RDKit to analyze SMILES and assign binary labels based on SMARTS patterns.
    """
    label_data = {name: [] for name in GROUP_NAMES}
    compiled_patterns = {name: Chem.MolFromSmarts(pattern) for name, pattern in SMARTS_PATTERNS.items()}

    total_mols = len(smiles_series)
    print(f"Starting RDKit analysis for {total_mols} molecules...")

    for i, smiles in enumerate(smiles_series):
        if (i + 1) % 1000 == 0:
            print(f"   Processed {i+1}/{total_mols} molecules...")
            
        mol = Chem.MolFromSmiles(smiles)
        
        if mol is None:
            # Assign 0 if SMILES is invalid
            labels = [0] * len(GROUP_NAMES)
        else:
            labels = [1 if mol.HasSubstructMatch(pattern) else 0 
                      for pattern in compiled_patterns.values()]

        for j, name in enumerate(GROUP_NAMES):
            label_data[name].append(labels[j])

    return pd.DataFrame(label_data)

if __name__ == '__main__':
    if not os.path.exists(DATA_PATH): os.makedirs(DATA_PATH)
    
    try:
        raw_data = pd.read_csv(os.path.join(DATA_PATH, SMILES_INPUT_FILE))
        smiles_data = raw_data[SMILES_COLUMN_NAME].astype(str)
        
        # 1. Generate Labels
        labels_df = assign_functional_group_labels(smiles_data)
        
        # 2. Save Output
        labels_df.to_csv(os.path.join(DATA_PATH, LABELS_OUTPUT_FILE), index=False)
        
        print("\n--- RDKit SUCCESS ---")
        print(f"Binary labels saved to: {DATA_PATH}{LABELS_OUTPUT_FILE}")
        
    except FileNotFoundError:
        print(f"\nFATAL ERROR: SMILES input file '{SMILES_INPUT_FILE}' not found in '{DATA_PATH}'.")
        print("Please place your raw Chemotion SMILES data in this location.")