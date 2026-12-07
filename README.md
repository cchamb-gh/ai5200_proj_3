# AI 5200 - Project 3: Specialist vs Generalist
Clay Chambers
---
## Submission Checklist

- [ ] Code
    - [ ] data prep
    - [ ] specialist model
    - [ ] generalist model
    - [ ] specialist training
    - [ ] generalist training
    - [ ] evaluation
    - [ ] HPC scripts
    - [ ] seed constants
- [ ] trained weights
- [ ] submit github URL on Canvas

---
## Instal, Train, and Run commands

### Install

    pip install git+https://github.com/cchamb-gh/ai5200_proj_3

### Run

# TODO run instructions

    python -m src.model_api.train --run-name spec_p3_s42 --data-dir data/cropped

---

## Problem

Analysis-ready satellite imagery is readily available and free to the public from several global agencies including NASA, ESA, and JAXA. To faciliate using that imagery in machine learning applications, it's often helpful to have accompanying landcover classification data to segment the imagery into classes like trees, grass, developed, bare ground, water, etc.

There are a few pre-built landcover products already available:

- WorldCover - https://esa-worldcover.org/en - works very well but hasn't been updated since 2021
- ESRI Land Cover - https://www.arcgis.com/home/item.html?id=cfcb7609de5f478eb7666240902d4d3d#overview - has global coverage and is updated annually, but it seems to smooth out cover areas missing smaller pockets of landcover. Some areas of sparse trees get classified as rangeland, for example.
- Annual National Land Cover Database - https://www.usgs.gov/centers/eros/science/national-land-cover-database - updated annually but only covers USA
- Google Dynamic World - https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1 - updated as a time series; reflects seasonal changes well, but difficult to download in bulk.

For my project, I want to build a landcover classifier that's comparable to the products above using what I've learned in AI 5200. Assuming I've already got S2 imagery downloaded, I want to run a classifier on that data rather than downloading labels from a different source. I don't expect to beat the industry-standard products, but I may get close on a small scale.

Then I'll compare my model to a generalist model not built specifically for landcover classification. 


## Data

For this experiment, I'll use freely available Sentinel-2 Harmonized Surface Reflectance imagery, which can be downloaded from Google Earth Engine. (The data is also available from ESA via Copernicus, but I'll use GEE for convenience.) The imagery will be a composite from mid- to late-summer 2026.

https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED

For my labeled training data, I'll use Google's Dynamic World data set with a date window that matches my S2 imagery download.

https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1

Both datasets are downloaded in 10m resolution.


# TODO: The source, its size, and how you split into training, validation, and test sets

## Metric

Measure overall accuracy for the test areas. Then measure class-specific accuracy to ensure all classes meet expectations.

## Work that influenced your approach

https://rangelands.app/products#cover

https://essd.copernicus.org/articles/14/1735/2022/

https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.13564

https://livingatlas.arcgis.com/landcover/


How others have solved this problem or similar ones



## Specialist Model

- The architecture and how each design choice follows from the data.
- the task and its invariances
- how I trained it
    - augmentation
    - regularlization
    - learning-rate schedule
    - early stopping
- training and validation curves

## Generalist Model

- Which foundation model and why it's the most appropriate
- the adaptation method
- what was trained and what was frozen

## Results

Test performance, parameters trained and compute used for both models.

performance against training-set size (e.g. 10, 25, 50%, etc. of the data)

## Interpretation

## Generative AI Use

The author acknowledge the utilization of [Gemini](https://gemini.google.com), a language model developed by Google, in the preparation of this assignment. Gemini was employed in the following manner(s) within this assignment:
- brainstorming
- Q&A about foundation models
- after prototyping, Gemini was used in reorganizing a large, monolithic jupyter notebook into reusable components
- generating code for these parts:
    - command line argument handling
    - plotting loss curves
    - creating confusing matrix plot
    - pip installation troubleshooting
    - reading and writing GeoTIFF data