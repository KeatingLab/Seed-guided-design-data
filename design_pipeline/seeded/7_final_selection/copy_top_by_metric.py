import pandas as pd
import shutil
import os
import glob
import re

# Define the path to the CSV file and the destination directory
csv_file = './SwanSeeds_Dustin_6/SwanSeeds_6_total_analysis.csv'  # Update with the path to your CSV file
destination_dir = os.path.expanduser('~/SwanSeeds/below6pae_Swan6/')

# Create the destination directory if it doesn't exist
os.makedirs(destination_dir, exist_ok=True)

# Load the CSV file into a DataFrame
df = pd.read_csv(csv_file)

# Iterate through the DataFrame
for index, row in df.iterrows():
    # Check if the pae_interaction score is less than 10
    if row['pae_interaction'] < 6:
        # Get the full path from the last column
        #full_path = row['LastColumn']
        #part_path = row['description']
        part_path = row['base_pattern']
        #full_path='/path/to/workdir/SwanSeeds/SwanSeeds_Dustin_4/SwanSeeds_binder_design/SwanSeeds_HSs_1/backbones/'+part_path
        full_path = '/'.join(row['models'].split('/')[:-1]) + '/' + part_path
        # Extract the directory path (everything except the last part of the path)
        directory_path = os.path.dirname(full_path)
        
        # Replace "backbones" with "structs"
        directory_path = directory_path.replace("backbones", "structs")
        
        # Extract the last part of the path, which is the filename prefix
        filename_prefix = os.path.basename(full_path)

        # Construct the search pattern for the filename in the new directory
        search_pattern = os.path.join(directory_path, f"{filename_prefix}*")

        # Debugging: Print paths being checked
        print(f"Checking in directory: {directory_path}")
        print(f"Searching for files with pattern: {search_pattern}")

        # Use glob to find all files matching the prefix
        matching_files = glob.glob(search_pattern)

        # Check if matching files were found
        if not matching_files:
            print(f"No matching files found for prefix: {filename_prefix}")
        
        # Copy all matching files to the destination directory
        for file_path in matching_files:
            try:
                shutil.copy(file_path, destination_dir)
                print(f"Copied: {file_path} to {destination_dir}")
            except Exception as e:
                print(f"Error copying file {file_path}: {e}")

print("File copying completed.")
