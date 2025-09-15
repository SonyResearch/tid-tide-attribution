# Add miniconda installation 
# conda create -n dtrak python=3.11 -y

source /home/dipam.goswami/miniconda/etc/profile.d/conda.sh
# Activate environment
conda activate dtrak

pip install --no-cache torch==2.5.0 torchvision==0.20.0 transformers==4.35.2 accelerate==0.25.0 traker==0.3.2 scipy==1.16.1
export CUDA_HOME=$CONDA_PREFIX
conda install nvidia/label/cuda-12.1.0::cuda-toolkit -c nvidia/label/cuda-12.1.0
pip install --no-cache fast-jl
pip install --no-cache tensorboard einops pandas torchinfo omegaconf matplotlib lightning
