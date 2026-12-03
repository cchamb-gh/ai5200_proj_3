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