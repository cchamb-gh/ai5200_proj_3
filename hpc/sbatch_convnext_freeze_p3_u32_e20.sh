#!/bin/bash
# Request a gpu node
#SBATCH --account=ai4200-001-2026f
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=1
#SBATCH --mem=64G
#SBATCH --time=00-04:00:00
#SBATCH --nodes=1

spack unload
spack load py-jupyter
spack load py-torch@2.13
spack load py-python-dotenv
spack load py-torchvision@0.28

env_path="/work/classes/ai4200-001-2026f/bcchambers43/ai4200-p1"
. ${env_path}/bin/activate

cd /work/classes/ai4200-001-2026f/bcchambers43/ai5200-p3

PKG_NAME="ai5200_proj_3"
REPO_URL="https://github.com/cchamb-gh/ai5200_proj_3"
pip uninstall -y ${PKG_NAME} || true
pip install --no-build-isolation --no-deps --force-reinstall "git+${REPO_URL}"

PATCH_SIZE=3
UPSAMPLE=32
EPOCHS=20
RUN_NAME=convnext_freeze_p${PATCH_SIZE}_u${UPSAMPLE}_e${EPOCHS}

python -m model_api.train \
	--run-name $RUN_NAME \
	--model-type generalist \
	--freeze-backbone \
	--data-dir "data/cropped" \
	--patch-size $PATCH_SIZE \
	--upsample-size $UPSAMPLE \
	--batch-size 1024 \
	--epochs $EPOCHS

