#!/bin/bash

# Slurm sbatch options
#SBATCH -o output_%j.txt #redirect output to output_JOBID.txt
#SBATCH -e error_%j.txt #redirect errors to error_JOBID.txt
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -p pi_keating

#Generate protein designs using lengths 30-35, 36-40, 41-45, 46-50, 51-55, 56-60 and full hotspot, HS1, HS2, and HS1+HS2


nvcc --version

# loading conda
# conda setup
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

# Initialize conda for your shell
/path/to/conda/bin/conda init bash

# Reload your shell configuration
source ~/.bashrc

conda activate proteinmpnn_binder_design

name=RFD_control

#test echo
echo $name

#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

direct=/path/to/workdir/batch_1/"20251007_1"
batch="batch_1"

python contacts_filter_target_dynamic.py
