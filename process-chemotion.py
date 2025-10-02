import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import os
import json

# dataset directory
dataset_folder = r'C:\Users\s\IR-P\data~'  

# path meta_data.json
meta_path = os.path.join(dataset_folder, 'meta_data.json')

# read meta_data.json
try:
    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    print("files were readed successfully!")
except FileNotFoundError:
    print(f"file was not fuond: {meta_path}. please check the path.")

# list SMILES و ID (if file readed)
if 'metadata' in locals():
    smiles_list = []
    sample_ids = []
    for entry in metadata:
        if entry and entry.get('cano_smiles'):
            smiles_list.append(entry['cano_smiles'])
            sample_ids.append(entry.get('sample_id', 'unknown'))
    print(f"number of valid smiles: {len(smiles_list)}")