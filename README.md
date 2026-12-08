# AI 5200 - Project 3: Specialist vs Generalist
Clay Chambers
---
## Submission Checklist

- [ ] Code
    - [X] data prep
    - [X] specialist model
    - [X] generalist model
    - [X] specialist training
    - [X] generalist training
    - [ ] evaluation
    - [X] HPC scripts
    - [X] seed constants
- [ ] trained weights
- [ ] submit github URL on Canvas

---
## Instal, Train, and Run commands

### Install

    pip install git+https://github.com/cchamb-gh/ai5200_proj_3

### Run

#### Train Specialist Model
    python -m model_api.train --run-name spec_p3_e20 \
      --model-type specialist --data-dir "data/cropped" \
      --patch-size 3 --batch-size 1024 --epochs 20


#### Train Generalist Model
    
    python -m model_api.train --run-name convnext_freeze_p3_u32_e20 \
      --model-type generalist --freeze-backbone --data-dir "data/cropped" \
      --patch-size 3 --upsample-size 32 --batch-size 1024 --epochs 20

---

## Problem

### Introduction 

Land cover classification is a task that takes multi-spectral satellite imagery of the earth's surface and applies a label to each pixel in an area of interest. Depending on the use case, it can be very general (e.g. vegetation, water, buildings) or more domain specific (e.g. specific forest compositions, distinct crops, urban areas or suburbs).

### Why

There are several land cover products available for download or purchase from both public agencies and commercial entities. The US Department of Agriculture, European Space Agency, Google, ESRI, and just a few who have developed algorithms and published maps to address this task. However, each of those products requires either a large data download, is out of date, or has some other issue making it less than ideal for my specific use case of analyzing trees and forests. 

Some of the existing products and their limitations:

- ESA WorldCover - https://esa-worldcover.org/en - From the European Space Agency. Works very well for my use case but hasn't been updated since 2021
- ESRI Land Cover - https://www.arcgis.com/home/item.html?id=cfcb7609de5f478eb7666240902d4d3d#overview - Has global coverage and is updated annually, but it seems to smooth out cover areas. Areas with sparse tree cover are classified as rangeland, for example.
- Annual National Land Cover Database - https://www.usgs.gov/centers/eros/science/national-land-cover-database - updated annually but only covers USA
- Google Dynamic World - https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1 - parametric land cover layer that works really well for custom date ranges. Classifies well, but it can be difficult to download in bulk for larger areas of interest.

For this project, I propose to build and train my own Deep Learning network for the task as well as fine tuning a imagery classification foundation model. Then I'll compare results to Google's Dynamic World land cover product. If I can get comparable results to Google Dynamic World from a model built exclusively from imagery, this project will be a success.


## Data

To train the models, I'll use surface reflectance imagery from the [ESA Sentinel-2 mission](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2), which provides multi-spectral imagery at 10m resolution globally.

| Name | Scale | Pixel Size | Wavelength | Description |
| :--- | :--- | :--- | :--- | :--- |
| B1 | 0.0001 | 60 meters | 443.9nm (S2A) / 442.3nm (S2B) | Aerosols |
| B2 | 0.0001 | 10 meters | 496.6nm (S2A) / 492.1nm (S2B) | Blue |
| B3 | 0.0001 | 10 meters | 560nm (S2A) / 559nm (S2B) | Green |
| B4 | 0.0001 | 10 meters | 664.5nm (S2A) / 665nm (S2B) | Red |
| B5 | 0.0001 | 20 meters | 703.9nm (S2A) / 703.8nm (S2B) | Red Edge 1 |
| B6 | 0.0001 | 20 meters | 740.2nm (S2A) / 739.1nm (S2B) | Red Edge 2 |
| B7 | 0.0001 | 20 meters | 782.5nm (S2A) / 779.7nm (S2B) | Red Edge 3 |
| B8 | 0.0001 | 10 meters | 835.1nm (S2A) / 833nm (S2B) | NIR |
| B8A | 0.0001 | 20 meters | 864.8nm (S2A) / 864nm (S2B) | Red Edge 4 |
| B9 | 0.0001 | 60 meters | 945nm (S2A) / 943.2nm (S2B) | Water vapor |
| B11 | 0.0001 | 20 meters | 1613.7nm (S2A) / 1610.4nm (S2B) | SWIR 1 |
| B12 | 0.0001 | 20 meters | 2202.4nm (S2A) / 2185.7nm (S2B) | SWIR 2 |

The land cover label data comes from [Google Dynamic World](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) and features 9 land cover classification probabilities. I'll treat probability like a softmax and assign the label with the highest probability to the pixel.

| Name | Min | Max | Pixel Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| water | 0 | 1 | 10 meters | Estimated probability of complete coverage by water |
| trees | 0 | 1 | 10 meters | Estimated probability of complete coverage by trees |
| grass | 0 | 1 | 10 meters | Estimated probability of complete coverage by grass |
| flooded_vegetation | 0 | 1 | 10 meters | Estimated probability of complete coverage by flooded vegetation |
| crops | 0 | 1 | 10 meters | Estimated probability of complete coverage by crops |
| shrub_and_scrub | 0 | 1 | 10 meters | Estimated probability of complete coverage by shrub and scrub |
| built | 0 | 1 | 10 meters | Estimated probability of complete coverage by built |
| bare | 0 | 1 | 10 meters | Estimated probability of complete coverage by bare |
| snow_and_ice | 0 | 1 | 10 meters | Estimated probability of complete coverage by snow and ice |

Although the Sentinel-2 imagery can be downloaded directly from ESA, I will instead use [Google Earth Engine](https://earthengine.google.com/) to create a mostly cloud-free composite from a given date range using [S2 surface reflectance image composite](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED). Then I'll align the S2 composite with the Dynamic World label layer and export them at 10m spatial resolution. GEE makes this pretty simple.

The GEE script is included in the project source code. The S2 composite and the Dynamic World layers are both stored as GeoTIFFs.

### Areas of Interest

I chose two 400km^2 areas as primary areas of interest. The training/validation area is in western Kentucky, and the test area is in west Tennessee. I selected them because they have a good combination of land cover types including trees, crops, bare earth, water, and flooded vegetation.

![primary areas of interest in west TN](doc/assets/proj3_areas_of_interest.png)


### Data Splits

The training and validation data comes from the AOI near Paris, Kentucky. I use the upper 70% of the image for training and the lower 30% for validation. This equates to 2.8 million training pixels and 1.2 million validation pixels.

The test area is in west Tennessee and is also around 400km^2.



## Metric

Since land cover classes aren't distributed uniformly, measuring total accuracy alone isn't sufficient. I also need to measure per-class accuracy for the minority class types.


## Work that influenced your approach

I have used remote sensing including S2 imagery for forest analysis in prior and ongoing work projects, so I do have some background with getting and using the imagery. However, this will be the first time I've focused on land cover classification and the first time ever using a deep learning network. All my previous experience comes from tree-based algorithms.

As mentioned in the introduction, land cover classification is a well-studied problem with many solutions readily available. In addition to reviewing those product guides, I also reviewed these.

- https://rangelands.app/products#cover

- https://essd.copernicus.org/articles/14/1735/2022/

- https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.13564

- https://livingatlas.arcgis.com/landcover/



## Specialist Model

The specialist model is trained on a 3x3 or 5x5 patch of pixels and predicts the landcover label value of only the center pixel. This allows the model to have a small window of spatial context when assigning a classification. We know that spatially adjacent pixels will have high autocorrelation, which will influence whether a green pixel is labeled as grass or tree.

The model itself is a fairly simple CNN with three convolutions. I used Torch Canvas to design the model.

![Specialist Model v4](doc/assets/model_4.png)


[Specialist Model on Torch Canvas](https://www.jessetnroberts.com/torch-canvas/#zip=xVbRjps6EP0VNE-9lXcFNiGEhz70vf2BahUZ7AQnYBMDSXZX-ffKJAt2vM1uFak3L0SGw5w5zJyZV5C05pDBD8V4FQOC9rnOVdVC9gocshQBWwoJGcYYwQqyBQIFWRQiEHJZlFRKbh6O5ghy2nLrKIkRyL5eFhVtW94O0CI6nxf4ciWXawxZhKCMIItwiqDEkC1OCKRiBvnrFQSDDCTh6T6pAUH33BjWQjZ9BwiOkEVx9BgjeIYsCUMEDdW0HrK4JHg0uZV0gHEUWOxRQFBAzEtFV5nbcDqht4g4KV8aNkUslNxfB5zhxA5o5HLUQaD6zmAjQLCFDEywttOCmTeaw4ayy79c0BayFa1ajqDTVLaNajkbjy7Z2GwR7Km-ps06nKuJNi08mcg8tVmvDOtWVD0gYKKGDB6iD6OsCV6L2-KQMPbEGYS4aIL_nSYibbbNTU2iWXK3JrU-bNa3NUmxLwmeJCH_ThK1WRf9TUkekvsl6es0PE5RVN-NbUvm8SMOrd_svaq5pKMG1HttSmZ1y_IphFS6vs4knjmyb4U00O-0K8qfSteYjSkN9bnWqm_awQK5uZrcPikrmYtmfbjNJv0sF3Inl1T3enubCybhZ9ngO9mUTUE3ExvNz558qxauKrChXce1KUMeFEEZHIKHbwEPvgz__zMtI174GyvVfYrVZraeWyZfCcmpvkkq9TuYfCVfydjFpdemQgpzg_EV7StTyOZgSfX6TOuFa7U8Azrd8zN4eQENGfC_k3on2538q6Su6mBIq5y8usT_d0p6m-rdO3b1p4-E77Uu0h5qrqeITKtGfeBdV0OkgSx8xB_l-ISAs7W97HA83--0ma4rrWp3-1HOatIo3UEWjqw5SeJjNbOQ0xajHLf0kQvdJM92zNFYlbNX-Eja7hZHO-a4gihnV_CRua5JYyPHtUI5DuYjizTJtc12NDvlTHwfyQ5Jh-2Y43KgnCnuI3lV7g42chz4yvF-H7kK9VbabMcxoZxh7CPFkUkbOc1t5biqj9yGjDnfczRg5Tifj-w2UcFs5GiSyulFH9knh42t0NS2yukpH7nPuXixkWP7KcfSfORhQZvERo7up5wV5A35NI2xX08I8koVW9OuJwT8eH7o9XT6DQ)

Whereas many image analysis models work with just RGB, my model will expect 17 channels of input to match the S2 image plus the additional spectral indices detailed below in the augmentation section.

The convolutional layers take those 17 input channels in patches of 3x3 or 5x5 and evaluate the pixels in context. As we learned in class, "what a pixel means depends on its neighbors". I use the conv2d layer to turn those 17 channels into 64 channels to identify patterns. Additional convolutional layers later in the model should help identify larger features and provide more context when identifying, for example, a body of water inside a forest based on edges of brown, green, and blue.


### Data Augmentation

With satellite imagery, we're not limited to the visible bands of red, green, and blue. A lot of information is captured through invisible bands like near-infrared and short wave infrared bands. Each of those are available in the S2 geotiffs. Each band is valuable either as a standalone channel or when used in combination and propotion to the other bands.

For example, we can calcualte a spectral index called NDVI (Normalized Difference Vegetation Index) from the red and near infrared bands.

$$
NDVI = \frac{NIR - Red}{NIR + Red}
$$

NDVI tells us a lot about the growing vigor of a plant. When NDVI is high, the plant is actively absorbing the red wavelength from sunlight for photosynthesis. As the plant begins to grow dormant, it absorbs less red wavelength (meaning it reflects more of that wavelength), which leads to a lower NDVI.

Pixels that are not covered by living or active vegetation will have a zero or negative NDVI.

Likewise, other objects in the environment like buildings and bodies of water, will have their own unique spectral signatures that our model can learn to classify.

I used the following spectral indices:

| # | Index | Sentinel-2 Bands (Approx.) | Formula |
| :--- | :--- | :--- | :--- |
| 1 | NDVI | B8 (NIR) & B4 (Red) | `(B8 - B4) / (B8 + B4)` |
| 2 | NDRE | B8A (Narrow NIR) & B5 (Red Edge 1) | `(B8A - B5) / (B8A + B5)` |
| 3 | MNDWI | B3 (Green) & B11 (SWIR 1) | `(B3 - B11) / (B3 + B11)` |
| 4 | NDBI | B11 (SWIR 1) & B8 (NIR) | `(B11 - B8) / (B11 + B8)` |
| 5 | NDMI | B8 (NIR) & B11 (SWIR 1) | `(B8 - B11) / (B8 + B11)` |


## Generalist Model

For comparison, I searched for a foundation model that would also use convolutions on small patches of imagery and found [ConvNeXt](https://github.com/facebookresearch/ConvNeXt). This model is advertised as a good generalist for image classification. The Tiny variation is the closest fit to my specialist model, which works on 3x3 or 5x5 patches.

I compared full fine tuning and frozen backbone approaches and found similar performance from each.

ConvNeXt expects RGB images, so I had to add a conv2d layer at the input layer to go from my 17 channels down to 3.


## Results

More work is required here to summarize results. I just ran out of time.


![specialist loss](doc/assets/spec_model4_p3_curves.png)

![generalist loss](doc/assets/convnext_fft_p3_u32_curves.png)

![confusion matrix](doc/assets/confusion_matrix_4126cb3.png)





## Interpretation

The specialist model out-performed the generalist model in this task. It was much faster to train, faster to execute when predicting new areas of interest, and more accurate.

It's possible that a different image classification model like ViT would have worked better, but those are geared more toward whole image classification. It's also possible a pre-trained geospatial specialist model like Prithvi would have done better, but I didn't have time to test further.

I was surprised how well the simple CNN matched the outputs from Google Dynamic World. Although I used a relatively small training area limited to the southeastern US, it may be feasible to train region-specific models on small, labeled areas of interest and apply that to larger areas that share climate and geography.

### Subjective success

Judging a land cover classification is done within the context of the use case. Going back to the example of ESRI's land cover layer that labels sparse tree cover as rangeland, that's arguably the correct label in their context. But for studying trees and forestry, it overlooks isolated pockets of trees and those sparse habitats when looking to apply a land cover mask at a large scale. Definitions of shrub, scrub, rangeland, etc. all depend on the use case.

To truly get an idea of how effective a landcover mask is, you'd need to predict an

## Conclusion

Althought land cover classification is a well studied problem, there's room for customization and improvment. In my limited test, I showed that a small model trained on a relatively small area is useful and could be a viable solution for some use cases where a pre-built land cover product isn't readily available.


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

