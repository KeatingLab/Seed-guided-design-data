#!/bin/bash
#SBATCH -N 1
#SBATCH -p pi_keating
#SBATCH --mem=20G #Request 2G of memory per CPU
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -o output_%j.txt #redirect output to output_JOBID.txt
#SBATCH -e error_%j.txt #redirect errors to error_JOBID.txt
#SBATCH --mail-type=END #Mail when job starts and ends
#SBATCH --mail-user=drb763@mit.edu #email recipient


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

direct=/path/to/workdir/batch_1/"20251012_1"
batch="batch_1"

time { 
	/path/to/workdir/software/silent_tools/silentfrompdbs $direct/rele_binder_design/RFD_control/backbones/*.pdb > $direct/rele_binder_design/RFD_control/backbones_batch_1.silent

	cd $direct/rele_binder_design/RFD_control
	/path/to/dl_binder_design/mpnn_fr/dl_interface_design.py -silent $direct/rele_binder_design/RFD_control/backbones_batch_1.silent -outsilent $direct/rele_binder_design/RFD_control/seq_batch_1.silent -seqs_per_struct 1 -relax_cycles 0
}
