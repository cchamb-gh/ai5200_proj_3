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
    
    python -m model_api.train --run-name convnext_freeze_p3_u32_e20 \
      --model-type generalist --freeze-backbone --data-dir "data/cropped" \
      --patch-size 3 --upsample-size 32 --batch-size 1024 --epochs 20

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

With a specialist approach, we can take what we know of the natural world and satellite imagery to build a model that can pick up on key differences and similarities between pixels.

We know that water, vegetation, bare earth, roads, buildings all have different spectral signatures. For example, a living tree has leaves filled with chlorophyl that the tree uses for photosynthesis. When the chlorophyl is active, it absorbs energy from the sun in the red wavelength, but it will reflect energy in the green and near-infrared wavelengths. The living leaves appear green. When the leaves turn dormant or die, the chlorophyl no longer absorbs red wavelength, which causes the appearance of the leaf to change color. We see the leaf as yellow, red, orange, brownn. Imagery satellites measure reflectance in discrete wavelengths. We can look at the ratio of those wavelengths to determine whether the reflectance indicates active photosynthesis (where red is absorbed but NIR is reflected) or just a painted green surface (where red and NIR are absorbed at the same rate).

We also know that pixels that exist near each other have a high correlation. We'll evaluate each pixel in the context of a patch, which can be 3x3, 5x5, 7x7, or higher. 

https://www.jessetnroberts.com/torch-canvas/#zip=xVbRjps6EP0VNE-9lXcFNiGEhz70vf2BahUZ7AQnYBMDSXZX-ffKJAt2vM1uFak3L0SGw5w5zJyZV5C05pDBD8V4FQOC9rnOVdVC9gocshQBWwoJGcYYwQqyBQIFWRQiEHJZlFRKbh6O5ghy2nLrKIkRyL5eFhVtW94O0CI6nxf4ciWXawxZhKCMIItwiqDEkC1OCKRiBvnrFQSDDCTh6T6pAUH33BjWQjZ9BwiOkEVx9BgjeIYsCUMEDdW0HrK4JHg0uZV0gHEUWOxRQFBAzEtFV5nbcDqht4g4KV8aNkUslNxfB5zhxA5o5HLUQaD6zmAjQLCFDEywttOCmTeaw4ayy79c0BayFa1ajqDTVLaNajkbjy7Z2GwR7Km-ps06nKuJNi08mcg8tVmvDOtWVD0gYKKGDB6iD6OsCV6L2-KQMPbEGYS4aIL_nSYibbbNTU2iWXK3JrU-bNa3NUmxLwmeJCH_ThK1WRf9TUkekvsl6es0PE5RVN-NbUvm8SMOrd_svaq5pKMG1HttSmZ1y_IphFS6vs4knjmyb4U00O-0K8qfSteYjSkN9bnWqm_awQK5uZrcPikrmYtmfbjNJv0sF3Inl1T3enubCybhZ9ngO9mUTUE3ExvNz558qxauKrChXce1KUMeFEEZHIKHbwEPvgz__zMtI174GyvVfYrVZraeWyZfCcmpvkkq9TuYfCVfydjFpdemQgpzg_EV7StTyOZgSfX6TOuFa7U8Azrd8zN4eQENGfC_k3on2538q6Su6mBIq5y8usT_d0p6m-rdO3b1p4-E77Uu0h5qrqeITKtGfeBdV0OkgSx8xB_l-ISAs7W97HA83--0ma4rrWp3-1HOatIo3UEWjqw5SeJjNbOQ0xajHLf0kQvdJM92zNFYlbNX-Eja7hZHO-a4gihnV_CRua5JYyPHtUI5DuYjizTJtc12NDvlTHwfyQ5Jh-2Y43KgnCnuI3lV7g42chz4yvF-H7kK9VbabMcxoZxh7CPFkUkbOc1t5biqj9yGjDnfczRg5Tifj-w2UcFs5GiSyulFH9knh42t0NS2yukpH7nPuXixkWP7KcfSfORhQZvERo7up5wV5A35NI2xX08I8koVW9OuJwT8eH7o9XT6DQ

### Data Augmentation

We normally think of imagery in terms of visible wavelengths. Usually that takes the form of combining three channels: red, green, and blue.

Sentinel-2 Harmonized Surfance Reflectance imagery, on the other hand, includes both visible and invisible wavelengths. 

#### TODO: put band descriptions here

Although the individual bands are useful, we can tell a lot more by looking at the proportional relationship of certain bands in the form of spectral indices. The most well known is NDVI, Normalized Difference Vegetation Index.

$$
NDVI = \frac{NIR - Red}{NIR + Red}
$$

High NDVI indicates dense, healthy vegetation, which absorbs red light but reflects NIR. An NDVI near zero usually indicates bare ground, sand, or buildings. A negative NDVI indicates water, snow, or clouds.


#### TODO: mention other spectral index bands here

- The architecture and how each design choice follows from the data.

I started with the simplest CNN I could make, which is basically 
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