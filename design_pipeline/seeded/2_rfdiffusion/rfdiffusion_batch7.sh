#!/bin/bash

# Slurm sbatch options
#SBATCH -o /path/to/workdir/SwanSeeds/logfiles/1_RFD.sh.log-%j	#logfile name
#SBATCH -c 30			                #cpus (per node) 	
#SBATCH --gres=gpu:volta:1
#Seed-guided binder backbones: two scaffolded seed segments with sampled N-terminal, inter-seed and C-terminal spans. Parameters are on the run_inference call below.


# Define directories containing input files
FOLDER1="/path/to/workdir/SwanSeeds/SebastianPicks/leftover_combinedSeeds_mod_short"   # Replace with the path to the first folder


# Get the list of files in both folders
FILES1=("$FOLDER1"/*)  # All files in the first folder


# Get the total number of files in each folder
N_FILES1=${#FILES1[@]}


# Calculate the index of the current job
index=$SLURM_ARRAY_TASK_ID

# Get the corresponding file from both folders
file1="${FILES1[$index]}"


# Loading the required module
module load anaconda

# loading conda
source /path/to/env/rfdiffusion/bin/activate
# Do the extra step to make 'conda activate' possible inside a script
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

#name="SwanSeeds_${SLURM_ARRAY_TASK_ID}"

#test echo
echo $name


#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

# Loop over all files in FOLDER1
for file1 in "${FILES1[@]}"; do
    # Check if the file exists
    if [[ -f "$file1" ]]; then
        # Extract the last number from the sixth column before the first TER from file1
        last_number=$(awk '/^TER/{exit} {last=$6} END{print last}' "$file1")
        
        # Debug: Print the selected file and last number
        echo "Processing file: $file1"
        echo "Last number from file: $last_number"

        name="SwanSeeds_$(basename "$file1" .pdb)"

        #name="SwanSeeds_$(basename "$file1" .pdb)"
        output_prefix="./Swan7_output_leftovers/$name"

        # Check if any file in the output folder contains the basename of file1
        if ls ./Swan7_output_leftovers/*"$name"* 1> /dev/null 2>&1; then
            echo "Output file for $file1 already exists in Swan6_output. Skipping to avoid overwriting."
            continue
        fi

	# running binder backbone designs
        time {                                                    
            /path/to/RFdiffusion/scripts/run_inference.py \
            inference.output_prefix=./Swan7_output_leftovers/$name \
            'contigmap.contigs=[10-30/B1-7/10-40/B8-14/10-30/0 E16-97]' \
            inference.input_pdb=$file1 \
            inference.num_designs=5 \
            inference.ckpt_override_path=/path/to/RFdiffusion/models/Complex_beta_ckpt.pt
        }
    else
        echo "Error: File $file1 does not exist."
    fi
done
