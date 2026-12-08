# getting data

## setup google account

using bcchambers43@tntech.edu address

registered for non-commercial use

created bucket ai5200_proj3_bucket

mamba install gsutil

project-f391ca4a-db69-4172-92d

gcloud auth login --no-launch-browser

gcloud config configurations list

gcloud config configurations create bcchambers43-earth-engine-work

gcloud config set account bcchambers43@tntech.edu

gcloud config set project project-f391ca4a-db69-4172-92d

performed various actions in the browser to create the project, the bucket, auth APIs

gemini created script to download sample imagery using gee. 

installed earthengine-api, gsutil, and gcloud CLI tools

python src\util\gee_download.py

gcloud storage ls -l gs://ai5200_proj3_bucket/dw_run_01/

gcloud storage cp -r gs://ai5200_proj3_bucket/dw_run_01/ data\

## setup google earth engine project







# Monday
- download new AOIs from GEE
- get data onto HPC
- loss curves
- sample data from multiple AOIs
- generalist model!



# Generalist
pip install timm peft

python -c "import torch; from torchvision.models import resnet18, ResNet18_Weights; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; m = resnet18(weights=ResNet18_Weights.DEFAULT).to(dev).eval(); x = torch.randn(2, 3, 64, 64, device=dev); y = m(x); print('Device:', dev, 'Output shape:', y.shape)"

python -c "import torchvision; from PIL import Image; print('OK')"

mamba create -n s2-cuda pytorch-gpu=2.13  torchvision pillow numpy rasterio ipykernel -y

python -m model_api.train --run-name convnext_frozen_p3 --model-type generalist --freeze-backbone --patch-size 3 --upsample-size 64
python -m model_api.train --run-name convnext_ft_p3 --model-type generalist --patch-size 3 --upsample-size 64