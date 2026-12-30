# Python script to compute contacts with specific residues
import pandas as pd
import sys
from Bio.PDB import PDBParser
import glob

# Function to find contacts with specific residues
def find_specific_contacts(structure, chain_a, chain_b, target_residues, cutoff=3.0):
    """
    Finds the number of contacts between Chain A and specified residues in Chain B.
    """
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
target_residues = [136, 107, 99]  # Specific residues to track

contact_data = {'backbone': [], 'total_contacts': []}

print("Script starting...")

# Parse PDB files and compute contacts
parser = PDBParser(QUIET=True)
for backbone in glob.glob("./" + path_name + "/structs/*.pdb"):
    print(f"Processing: {backbone}")
    backbone_name = backbone.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    
    struct = parser.get_structure('structure', backbone)
    
    # Compute contacts
    total_contacts = find_specific_contacts(struct, chain_a='A', chain_b='B', target_residues=target_residues)
    
    contact_data['backbone'].append(backbone_name)
    contact_data['total_contacts'].append(total_contacts)

# Save results to a CSV
dataframe = pd.DataFrame(contact_data)
output_file = f"./{path_name}/{name}_specific_contacts.csv"
dataframe.to_csv(output_file, index=False)

print(f"Contacts data saved to {output_file}")

