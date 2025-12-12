# 1) quit your current environment
# 2) install miniconda 3 if not done
# 3) comment the conda lines in your .bashrc (optional)

# Then:

source ~/miniconda3/etc/profile.d/conda.sh
conda create -n trak python=3.10.12 -y
conda activate trak

# pip install --no-cache torch==2.5.1 torchvision==0.20.1 traker
# export CUDA_HOME=$CONDA_PREFIX
# conda install nvidia/label/cuda-12.1.0::cuda-toolkit -c nvidia/label/cuda-12.1.0 -y
# pip install --no-cache fast-jl

conda install pip=22.3.1
pip install --no-cache torch==2.5.1 torchvision==0.20.1
export CUDA_HOME=$CONDA_PREFIX
conda install nvidia/label/cuda-12.1.0::cuda-toolkit -c nvidia/label/cuda-12.1.0 -y
pip install traker[fast]

pip install --no-cache tensorboard einops pandas torchinfo omegaconf matplotlib lightning
