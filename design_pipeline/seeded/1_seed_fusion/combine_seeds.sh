#!/bin/bash
#SBATCH --job-name=RFdiffusion     # Job name
#SBATCH --ntasks=1                  # Number of tasks
#SBATCH --time=02:00:00             # Time limit hrs:min:sec
#SBATCH --mem=4G                    # Memory limit

# Load necessary modules (if any)

# Define directories containing input files
FOLDER1="./side1Seeds"   # Replace with the path to the first folder
FOLDER2="./side2Seeds"  # Replace with the path to the second folder
OUTPUT_DIR="./combinedSeeds"  # Replace with the path to the output folder

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Get the list of files in both folders
FILES1=("$FOLDER1"/*)  # All files in the first folder
FILES2=("$FOLDER2"/*)  # All files in the second folder

# Get the total number of files in each folder
N_FILES1=${#FILES1[@]}
N_FILES2=${#FILES2[@]}

# Calculate the index of the current job
index=$SLURM_ARRAY_TASK_ID

# Get the corresponding file from both folders
file1="${FILES1[$((index / N_FILES2))]}"
file2="${FILES2[$((index % N_FILES2))]}"

# Check if both files exist
if [[ -f "$file1" && -f "$file2" ]]; then
    # Extract the last number from the sixth column before the first TER from file1
    last_number=$(awk '/^TER/{exit} {last=$6} END{print last}' "$file1")
    increment_value=$((last_number + 1))

    # Define the output filename
    output_file="$OUTPUT_DIR/$(basename "$file1" .pdb)_$(basename "$file2" .pdb)_combined.pdb"

    # Create a new PDB file with lines from file1 and lines from file2 before the first TER
    {
        # Print lines from file1 until the first TER
        awk '/^TER/{print; exit} {print}' "$file1"

        # Append lines from file2 with modified columns
        awk -v inc="$increment_value" -v start=1 '{
            # Modify the second column to be continuously increasing
            $2 = start++;
            # Modify the sixth column to increase by increment_value
            $6 += inc;
            print
        }' "$file2"
    } > "$output_file"

    echo "Combined PDB file created: $output_file"
else
    echo "Error: One of the files does not exist."
fi

