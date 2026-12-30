#!/bin/bash

# Slurm sbatch options
#SBATCH -o /path/to/workdir/SwanSeeds/logfiles/af2.sh.log-%j	#logfile name
#SBATCH -c 20			                #cpus (per node) 	
#SBATCH --gres=gpu:volta:1
#SBATCH --array=1 # Job array, dynamically calculated

#Generate protein designs using lengths 30-35, 36-40, 41-45, 46-50, 51-55, 56-60 and full hotspot, HS1, HS2, and HS1+HS2
module purge
module load cuda/11.8

escaped_arg2=$(printf '%q' "$arg2")

# PART 1: Generating RFDiffusion Backbones

name="SwanSeeds_HSs_${SLURM_ARRAY_TASK_ID}"
target=SwanSeeds
#direct=/path/to/workdir/rele_testings/rele_Dustin_4


#binder_path=rele_testings/rele_Dustin_4
full_path=/path/to/workdir/$target/$target"_Dustin_10"/$target"_binder_design"

# Loading the required module
#module load anaconda

# Activate Conda environment
#source /path/to/env/rla/bin/activate
# Do the extra step to make 'conda activate' possible inside a script
# running af2

# conda setup
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

source /path/to/conda/bin/activate  # adjust path if needed
conda activate alphafold_binder_design

#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

time {
    cd $full_path
    ## cat backbones/*/seq_hs-*.silent > seq_$name.silent
    # calculating AF2 predictions of sequences
    /path/to/dl_binder_design/af2_initial_guess/predict.py -silent $full_path/seq_backbones2_$name.silent -outsilent af2_backbones2_$name.silent
    cd $full_path/$name/structs
    /path/to/dl_binder_design/include/silent_tools/silentextract $full_path/af2_backbones2_$name.silent
    cd ../../
}
