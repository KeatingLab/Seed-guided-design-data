import os
import csv
from Bio import PDB
from tqdm import tqdm  # Progress bar library

# Define path to folder and output CSV
folder1 = "./batch_1/20251028_4/rele_binder_design/RFD_control/structs/"
output_csv = "./batch_1/20251028_4/rele_binder_design/RFD_control/protein_lengths.csv"

# Initialize PDB parser
parser = PDB.PDBParser(QUIET=True)

# Function to calculate the number of residues in chain A
def calculate_protein_length(pdb_file):
    try:
        structure = parser.get_structure("structure", pdb_file)
        chain = structure[0]['A']  # Assume model 0, chain A
        residues = [res for res in chain.get_residues() if PDB.is_aa(res, standard=True)]
        return len(residues)
    except KeyError:
        print(f"Error: Chain A not found in {pdb_file}. Skipping.")
        return None
    except Exception as e:
        print(f"Error parsing {pdb_file}: {e}")
        return None

# Collect all PDB files in Folder1
files1 = [f for f in os.listdir(folder1) if f.endswith(".pdb")]

# Prepare results
results = []

# Loop through files with a progress bar
with tqdm(total=len(files1), desc="Calculating protein lengths", unit="file") as pbar:
    for file1 in files1:
        pdb_path = os.path.join(folder1, file1)
        length = calculate_protein_length(pdb_path)
        if length is not None:
            results.append((file1, length))
            #print(f"Protein length for {file1}: {length} residues")
        pbar.update(1)

# Write results to a CSV file
with open(output_csv, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["File", "Residue_Count"])
    writer.writerows(results)

print(f"Protein length calculations completed. Results saved to {output_csv}.")

