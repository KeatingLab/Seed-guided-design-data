#!/bin/bash

# Slurm sbatch options
#SBATCH -o /path/to/workdir/SwanSeeds/logfiles/rla.sh.log-%j	#logfile name
#SBATCH -c 20			                #cpus (per node) 	
#SBATCH --array=1 # Job array, dynamically calculated
#SBATCH --gres=gpu:volta:1
#SBATCH -p debug-gpu
#Generate protein designs using lengths 30-35, 36-40, 41-45, 46-50, 51-55, 56-60 and full hotspot, HS1, HS2, and HS1+HS2

name="SwanSeeds_HSs_${SLURM_ARRAY_TASK_ID}"
target=SwanSeeds
# Define directories containing input files
FOLDER1="/path/to/workdir/SwanSeeds/stitch/Part1/output"   # Replace with the path to the first folder

direct="/path/to/workdir/SwanSeeds/SwanSeeds_Dustin_10"
binder_path=$target/$target"_Dustin_10"
rla_path=$target/$target"_Dustin_10"/$target"_binder_design"
full_path=/path/to/workdir/$target/$target"_Dustin_10"/$target"_binder_design"
#/path/to/workdir/SwanSeeds/SwanSeeds_Dustin_1

# Get the list of files in both folders
FILES1=("$FOLDER1"/*)  # All files in the first folder


# Get the total number of files in each folder
N_FILES1=${#FILES1[@]}


# Calculate the index of the current job
index=$SLURM_ARRAY_TASK_ID

# Get the corresponding file from both folders
file1="${FILES1[$index]}"

# Activate Conda environment
#source /path/to/env/rla/bin/activate
# Do the extra step to make 'conda activate' possible inside a script
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

#Remove previous modules
#module purge
# Loading the required module
#module load anaconda
# Loading the required module
#module load anaconda

source /path/to/conda/bin/activate  # adjust path if needed
conda activate rla-test

#name="SwanSeeds_${SLURM_ARRAY_TASK_ID}"

#test echo
echo $name



# setting up

time {

#python write_WDS.py $name
cd ~/rla_shared/
python write_WDS_2.py $name $rla_path               # writing out the RLA wds input files
python run_RLA.py $name $rla_path                 # calculating the RLA values
cd $full_path
#python $direct/rla_filter.py $name $full_path            # moving the enriched binders (top 25 % rla binders)

}

