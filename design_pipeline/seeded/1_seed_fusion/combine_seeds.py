import os
import subprocess
import shutil  # Import shutil for copying files

def prepare_pdb_file(file_path, temp_path):
    """Remove lines after the first 'TER', print the sixth column, and save a temporary version."""
    with open(file_path, 'r') as pdb_file:
        lines = pdb_file.readlines()

    # Remove lines after the first "TER" and store the last valid line before "TER"
    cleaned_lines = []
    last_residue_number = None
    ter_found = False

    for line in lines:
        if line.startswith("TER"):
            ter_found = True
            break
        if line.startswith(("ATOM", "HETATM")):
            cleaned_lines.append(line)
            columns = line.split()
            last_residue_number = int(columns[5])  # Get the sixth column (residue number)

    # Print the residue number from the last line before "TER"
    if last_residue_number is not None:
        print(f"The residue number in the sixth column of the last row before the first 'TER' is: {last_residue_number}")

    # Save the cleaned lines into a temporary file
    with open(temp_path, 'w') as temp_file:
        temp_file.writelines(cleaned_lines)

    return last_residue_number

def update_residue_numbers_in_file(temp_file, increment):
    """Update the residue numbers in column 6 for lines in file before concatenation."""
    with open(temp_file, 'r') as file:
        lines = file.readlines()

    updated_lines = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            columns = line.split()

            # Update the sixth column (residue number) with the increment
            columns[5] = str(int(columns[5]) + increment)

            # Construct the updated line while maintaining spacing
            updated_line = line[:22] + columns[5].rjust(4) + line[26:]  # Update column 6

            updated_lines.append(updated_line)
        else:
            updated_lines.append(line)

    # Write the updated lines back to the file
    with open(temp_file, 'w') as file:
        file.writelines(updated_lines)

def replace_column5_with_B(output_file):
    """Replace the '0' in column 5 with 'B' in the final output file prior to the first 'TER'."""
    with open(output_file, 'r') as file:
        lines = file.readlines()

    updated_lines = []
    ter_found = False
    for line in lines:
        if line.startswith("TER"):
            ter_found = True  # Stop changing column 5 after 'TER'
            updated_lines.append(line)
            continue
        if not ter_found and line.startswith(("ATOM", "HETATM")):
            # Construct the line as a fixed-width PDB format line
            # Replace the value in column 5 with 'B' and ensure proper spacing
            updated_line = line[:21] + "B" + line[22:]  # Set column 5 to 'B'
            updated_lines.append(updated_line)
        else:
            updated_lines.append(line)

    # Write the updated lines back to the output file
    with open(output_file, 'w') as file:
        file.writelines(updated_lines)

def update_residue_numbers_after_ter(output_file, increment):
    """Update the residue numbers in the sixth column after the first 'TER'."""
    with open(output_file, 'r') as file:
        lines = file.readlines()

    updated_lines = []
    ter_found = False
    for line in lines:
        if line.startswith("TER"):
            ter_found = True
            updated_lines.append(line)
            continue
        if ter_found and line.startswith(("ATOM", "HETATM")):
            # Split the line by whitespace, update the sixth column (residue number)
            columns = line.split()
            columns[5] = str(int(columns[5]) + increment)  # Increment the residue number
            updated_line = line[:22] + columns[5].rjust(4) + line[26:]  # Keep formatting intact
            updated_lines.append(updated_line)
        else:
            updated_lines.append(line)

    # Write the updated lines back to the output file
    with open(output_file, 'w') as file:
        file.writelines(updated_lines)

def combine_pdb_files(folder1, folder2, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    # Get all PDB files from both folders
    pdb_files1 = [f for f in os.listdir(folder1) if f.endswith('.pdb')]
    pdb_files2 = [f for f in os.listdir(folder2) if f.endswith('.pdb')]

    for file1 in pdb_files1:
        pdb1_path = os.path.join(folder1, file1)
        temp_pdb1_path = os.path.join(output_folder, f"temp_{file1}")  # Temporary cleaned file for file1

        # Prepare the first PDB file and save to a temporary file
        increment = prepare_pdb_file(pdb1_path, temp_pdb1_path)

        for file2 in pdb_files2:
            pdb2_path = os.path.join(folder2, file2)
            temp_pdb2_path = os.path.join(output_folder, f"temp_{file2}")  # Temporary file for file2

            # Copy file2 to a temporary location
            shutil.copy(pdb2_path, temp_pdb2_path)

            # Update the residue numbers in file2 before concatenation
            update_residue_numbers_in_file(temp_pdb2_path, increment)

            # Create a combined file using the shell command 'cat'
            output_filename = f"{os.path.splitext(file1)[0]}_{os.path.splitext(file2)[0]}_combined.pdb"
            output_path = os.path.join(output_folder, output_filename)

            # Use subprocess to run the cat command on the temporary pdb1 and pdb2
            with open(output_path, 'w') as output_file:
                subprocess.run(['cat', temp_pdb1_path, temp_pdb2_path], stdout=output_file)

            # Update residue numbers after the first "TER" with the increment
            update_residue_numbers_after_ter(output_path, increment)

            # Replace '0' in column 5 with 'B' before the first 'TER'
            replace_column5_with_B(output_path)

            print(f"Combined {file1} and {file2} into {output_filename}")

    # Clean up temporary files
    if os.path.exists(temp_pdb1_path):
        os.remove(temp_pdb1_path)
    if os.path.exists(temp_pdb2_path):
        os.remove(temp_pdb2_path)

# Specify your folders
folder1 = 'side1Seeds'  # Update with your folder path
folder2 = 'side2Seeds'  # Update with your folder path
output_folder = 'combinedSeeds'  # Update with your output folder path

combine_pdb_files(folder1, folder2, output_folder)