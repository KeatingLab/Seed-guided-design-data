#!/bin/bash

# Slurm sbatch options
#SBATCH -o rla.sh.log-%j	#logfile name
#SBATCH -c 20			                #cpus (per node) 	
#SBATCH --gres=gpu
#SBATCH -p mit_normal_gpu
#Generate protein designs using lengths 30-35, 36-40, 41-45, 46-50, 51-55, 56-60 and full hotspot, HS1, HS2, and HS1+HS2

name="RFD_control"
#target=SwanSeeds
# Define directories containing input files
FOLDER1="/path/to/workdir/batch_1/20251007_1/rele_binder_design/RFD_control/backbones"   # Replace with the path to the first folder

#direct="/path/to/workdir/SwanSeeds/SwanSeeds_Dustin_9"
#binder_path=$target/$target"_Dustin_9"
rla_path=RFDiffusion_control_RelE/batch_1/20251007_1/rele_binder_design
full_path=/path/to/workdir/batch_1/20251007_1/rele_binder_design

# loading conda
# conda setup
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"

# Initialize conda for your shell
/path/to/conda/bin/conda init bash

# Reload your shell configuration
source ~/.bashrc

conda activate rla

name=RFD_control

#test echo
echo $name

#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"
#name="SwanSeeds_${SLURM_ARRAY_TASK_ID}"

#test echo
echo $name



# setting up

time {

#python write_WDS.py $name
cd ../rla/
python write_WDS.py $name $rla_path               # writing out the RLA wds input files
python run_RLA.py $name $rla_path                 # calculating the RLA values
#cd $full_path
#python $direct/rla_filter.py $name $full_path            # moving the enriched binders (top 25 % rla binders)

}

