import pandas as pd
import shutil
import os
import glob

# Define the path to the CSV file and the destination directory
csv_file = './SwanSeeds_Dustin_5/SwanSeeds_5_total_analysis_designable_specific.csv'
destination_dir = os.path.expanduser('~/SwanSeeds/FinalFilter5/SwanSeeds5/')

# Create the destination directory if it doesn't exist
os.makedirs(destination_dir, exist_ok=True)

# Load the CSV file into a DataFrame
df = pd.read_csv(csv_file)

# Iterate through the DataFrame
for index, row in df.iterrows():
    # Compound condition to simplify logic
    if (
        row['Residue_Count'] < 87 and
        row['pae_interaction'] < 20 and
        row['RLA'] > 0.2441057562828064 and
        row['plddt_binder'] > 70 and
        row['total_contacts'] > 4 and
        row['RMSD_NonDesignable'] < 10
    ):
        # Construct file paths and search patterns
        print(row['total_contacts'])
        part_path = row['base_pattern']
        full_path = '/'.join(row['models'].split('/')[:-1]) + '/' + part_path
        directory_path = os.path.dirname(full_path).replace("backbones", "structs")
        filename_prefix = os.path.basename(full_path)
        search_pattern = os.path.join(directory_path, f"{filename_prefix}*")

        # Debugging: Print paths being checked
        #print(f"Checking in directory: {directory_path}")
        #print(f"Searching for files with pattern: {search_pattern}")

        # Use glob to find all files matching the prefix
        matching_files = glob.glob(search_pattern)

        if not matching_files:
            print(f"No matching files found for prefix: {filename_prefix}")
            continue

        # Copy all matching files to the destination directory
        for file_path in matching_files:
            try:
                shutil.copy(file_path, destination_dir)
                print(f"Copied: {file_path} to {destination_dir}")
            except Exception as e:
                print(f"Error copying file {file_path}: {e}")

print("File copying completed.")

