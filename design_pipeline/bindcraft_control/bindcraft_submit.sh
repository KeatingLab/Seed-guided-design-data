#!/bin/bash
#!/bin/bash
#SBATCH -N 1
#SBATCH -p mit_normal_gpu
#SBATCH --mem=20G
#SBATCH -c 16
#SBATCH -o output_%j.txt
#SBATCH -e error_%j.txt
#SBATCH --mail-type=END
#SBATCH --mail-user=drb763@mit.edu

echo "=== SLURM GPU Debug ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Partition: $SLURM_JOB_PARTITION"
echo "GPU Request: $SLURM_GPUS"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

echo "=== Node Hardware ==="
hostname
lspci | grep -i nvidia
ls -la /dev/nvidia*

echo "=== NVIDIA Tools ==="
which nvidia-smi
nvidia-smi -L
nvidia-smi

echo "=== SLURM GPU Info ==="
scontrol show job $SLURM_JOB_ID | grep -i gpu
EOF

# Set CUDA environment variables FIRST
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/usr/local/cuda"

# Check GPU status
nvcc --version
nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# conda setup - FIXED PATH
__conda_setup="$('/nfs/home2/drb763/localcolabfold-1.5.5/localcolabfold/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/nfs/home2/drb763/localcolabfold-1.5.5/localcolabfold/conda/etc/profile.d/conda.sh" ]; then
        . "/nfs/home2/drb763/localcolabfold-1.5.5/localcolabfold/conda/etc/profile.d/conda.sh"
    else
        export PATH="/nfs/home2/drb763/localcolabfold-1.5.5/localcolabfold/conda/bin:$PATH"
    fi
fi
unset __conda_setup

# REMOVE THIS BROKEN LINE:

# Set AlphaFold weights location

conda activate BindCraft

# Test JAX GPU
python -c "import jax; print(f'JAX devices: {jax.devices()}')"

#test active environment
echo "Active Conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

# alternatively you can source the environment directly
#source /path/to/mambaforge/bin/activate /path/to/mambaforge/envs/BindCraft

# Get the directory where the bindcraft script is located
#SCRIPT_DIR=$(dirname "$0")
SCRIPT_DIR="/nfs/home2/drb763/BindCraft"

# Parsing command line options
SETTINGS=""
FILTERS=""
ADVANCED=""
TEMP=$(getopt -o s:f:a: --long settings:,filters:,advanced: -n 'bindcraft.slurm' -- "$@")
eval set -- "$TEMP"

while true ; do
    case "$1" in
        -s|--settings) SETTINGS="$2" ; shift 2 ;;
        -f|--filters) FILTERS="$2" ; shift 2 ;;
        -a|--advanced) ADVANCED="$2" ; shift 2 ;;
        --) shift ; break ;;
        *) echo "Invalid Option" ; exit 1 ;;
    esac
done

echo "Running the BindCraft pipeline"
echo "Running binder design for target ${SETTINGS}"
echo "Design settings used: ${ADVANCED}"
echo "Filtering designs based on ${FILTERS}"
python -u "${SCRIPT_DIR}/bindcraft.py" --settings "${SETTINGS}" --filters "${FILTERS}" --advanced "${ADVANCED}"
