# Add miniconda installation 
conda create -n dtrak python=3.10 -y

source /home/dipam.goswami/miniconda/etc/profile.d/conda.sh
# # Activate environment
conda activate dtrak

pip install --no-cache torch==2.5.1 torchvision==0.20.1 traker
export CUDA_HOME=$CONDA_PREFIX
conda install nvidia/label/cuda-12.1.0::cuda-toolkit -c nvidia/label/cuda-12.1.0 -y
pip install --no-cache fast-jl
pip install --no-cache tensorboard einops pandas torchinfo omegaconf matplotlib lightning
