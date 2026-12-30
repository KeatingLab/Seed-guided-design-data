#!/bin/bash
#SBATCH -N 1
#SBATCH -p pi_keating
#SBATCH --mem-per-cpu=5G #Request 5G of memory per CPU
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -o output_%j.txt #redirect output to output_JOBID.txt
#SBATCH -e error_%j.txt #redirect errors to error_JOBID.txt
#SBATCH --mail-type=END #Mail when job starts and ends
#SBATCH --mail-user=drb763@mit.edu #email recipient

module purge

# Loading the required module
#module load anaconda/Python-ML-2024a
#module load cuda/12.4.0

nvcc --version

# loading conda
# conda setup
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"
# Initialize conda for your shell
/path/to/conda/bin/conda init bash
# Reload your shell configuration
source ~/.bashrc

conda activate af2_binder_design_CPU_to_GPU

# Set GPU visibility
export CUDA_VISIBLE_DEVICES=0

# Test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

# Verify GPU is accessible to JAX
python -c "
import jax
import jax.numpy as jnp
print('JAX version:', jax.__version__)
print('JAX devices:', jax.devices())
print('GPU test:', jnp.ones(10).devices())
"

# Verify predict.py exists
python -c "
import os
predict_path = '/path/to/dl_binder_design/af2_initial_guess/predict.py'
print('predict.py exists:', os.path.exists(predict_path))
print('predict.py path:', predict_path)
"

direct=/path/to/workdir/batch_1/"20251012_1"/rele_binder_design/RFD_control

time {
    #cd $direct/
    ## cat backbones/*/seq_hs-*.silent > seq_$name.silent
    # calculating AF2 predictions of sequences
    /path/to/dl_binder_design/af2_initial_guess/predict.py -silent ./bindcraft_accept_pdbs_swapped_3.silent -outsilent af2_bindcraft_accept_swap_3.silent -scorefilename swap_out_3.sc
    cd ./structs_swap_AF2init_3
    /path/to/workdir/software/silent_tools/silentextract ../af2_bindcraft_accept_swap_3.silent
    cd ../../
}
