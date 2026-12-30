#!/bin/bash

# Slurm sbatch options
#SBATCH -o /path/to/workdir/SwanSeeds/logfiles/mpnn.sh.log-%j	#logfile name
#SBATCH -c 20			                #cpus (per node) 	
#SBATCH --gres=gpu:volta:1
#SBATCH --array=1 # Job array, dynamically calculated
#Generate protein designs using lengths 30-35, 36-40, 41-45, 46-50, 51-55, 56-60 and full hotspot, HS1, HS2, and HS1+HS2


# Compute indices for the current array job
index_file1=$(($SLURM_ARRAY_TASK_ID / ${#file2_array[@]}))
index_file2=$(($SLURM_ARRAY_TASK_ID % ${#file2_array[@]}))

# Extract arguments for this job
arg1=${file1_array[$index_file1]}
arg2=${file2_array[$index_file2]}

escaped_arg1=$(printf '%q' "$arg1")
escaped_arg2=$(printf '%q' "$arg2")

# PART 1: Generating RFDiffusion Backbones

name="SwanSeeds_HSs_${SLURM_ARRAY_TASK_ID}"
target=SwanSeeds

#direct=/path/to/workdir/rele_testings/rele_Dustin_4

# PART 1.5: Filtering RFDiffusion Backbones with RLA

#binder_path=rele_testings/rele_Dustin_4
full_path=/path/to/workdir/$target/$target"_Dustin_10"/$target"_binder_design"

module purge
# Loading the required module
#module load anaconda

# Activate Conda environment
#source /path/to/env/rla/bin/activate
# Do the extra step to make 'conda activate' possible inside a script
# running proteinmpnn 
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

source /path/to/conda/bin/activate  # adjust path if needed
conda activate proteinmpnn_binder_design

#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

#cd /path/to/workdir/rele_Repeat_jgan/rele_binder_design/$name/rla_filtered/
/path/to/dl_binder_design/include/silent_tools/silentfrompdbs $full_path/$name/backbones_split2/*.pdb > $full_path/backbones2_$name.silent

cd $full_path
time /path/to/dl_binder_design/mpnn_fr/dl_interface_design.py -silent backbones2_$name.silent -outsilent seq_backbones2_$name.silent -seqs_per_struct 1 -relax_cycles 0

