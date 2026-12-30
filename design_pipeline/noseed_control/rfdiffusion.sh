#!/bin/bash

# RFdiffusion binder design against RelE without seeds. Run twice, as batch 1
# and batch 2, giving the 1_RFD_control and 2_RFD_control design sets. The
# parameters are those recorded in the .trb files written beside the backbones.

# Slurm sbatch options
#SBATCH -o rfd_control.log-%j	#logfile name
#SBATCH -c 20			                #cpus (per node)
#SBATCH --gres=gpu
#SBATCH -p mit_normal_gpu

name="RFD_control"
direct=/path/to/workdir/batch_1/rele_binder_design/$name

# loading conda
__conda_setup="$('/path/to/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
eval "$__conda_setup"
conda activate SE3nv

mkdir -p $direct/backbones
cd $direct/backbones

time {
    /path/to/RFdiffusion/scripts/run_inference.py \
    inference.input_pdb=/path/to/workdir/2kc8_A_trunc.pdb \
    'contigmap.contigs=[A1-82/0 44-114]' \
    'ppi.hotspot_res=[A15,A22,A26,A27,A44,A53,A60]' \
    inference.num_designs=6000 \
    inference.ckpt_override_path=/path/to/RFdiffusion/models/Base_ckpt.pt \
    inference.output_prefix=./$name
}
