# Python script to compute contacts with specific residues, with variable residue numbering in Chain B
import pandas as pd
import sys
from Bio.PDB import PDBParser
import glob

# Function to find the starting residue number of chain B
def get_chain_b_start(chain_a):
    """
    Calculates the starting residue number of chain B.
    """
    last_residue_a = max(res.id[1] for res in chain_a)
    return last_residue_a + 1

# Function to find contacts with specific residues
def find_specific_contacts(structure, chain_a, chain_b, target_offsets, cutoff=3.0):
    """
    Finds the number of contacts between Chain A and specific residues in Chain B.
    """
    # Get the starting residue number of chain B
    chain_b_start = get_chain_b_start(structure[0][chain_a])
    target_residues = [chain_b_start + offset for offset in target_offsets]

    total_contacts = 0
    atoms_a = [atom for res in structure[0][chain_a] for atom in res]
    atoms_b = [
        atom for res in structure[0][chain_b]
        if res.id[1] in target_residues
        for atom in res
    ]

    for atom_a in atoms_a:
        for atom_b in atoms_b:
            if atom_a - atom_b < cutoff:
                total_contacts += 1
                break  # Only count each residue once per chain A residue

    return total_contacts

# Main script
name = sys.argv[1]
path_name = "SwanSeeds_binder_design/" + name
target_offsets = [43, 50, 59]  # Target residue offsets in Chain B

contact_data = {'backbone': [], 'total_contacts': []}

print("Script starting...")

# Parse PDB files and compute contacts
parser = PDBParser(QUIET=True)
for backbone in glob.glob("./" + path_name + "/structs/*.pdb"):
    print(f"Processing: {backbone}")
    backbone_name = backbone.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    
    struct = parser.get_structure('structure', backbone)
    
    # Compute contacts
    total_contacts = find_specific_contacts(struct, chain_a='A', chain_b='B', target_offsets=target_offsets)
    
    contact_data['backbone'].append(backbone_name)
    contact_data['total_contacts'].append(total_contacts)

# Save results to a CSV
dataframe = pd.DataFrame(contact_data)
output_file = f"./{path_name}/{name}_specific_contacts_3A.csv"
dataframe.to_csv(output_file, index=False)

print(f"Contacts data saved to {output_file}")

