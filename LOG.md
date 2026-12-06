## 2026-12-02 - Change 1 - #

Spent some time getting data downloaded onto my laptop. Needed to use GEE to get Google Dynamic World landcover layer. Also got matching sentinel-2 composite imagery. Chose an area in Kentucky with good representation of several landcover classes including plenty of water, cropland, trees, grass, and flooded vegetation. Took a little while to get my google project and bucket configured. I used the GEE Google Dynamic World tutorial to get me started with the GEE JavaScript console, and then I had Gemini translate that into a python script for easier export to my cloud storage bucket.

https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED#bands

https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1

tutorial: https://developers.google.com/earth-engine/tutorials/community/introduction-to-dynamic-world-pt-1


## 2026-12-04 - Change 2 - #

Stepped back through class notes and slides from week 9.1 looking at the ResCNN.
https://www.jessetnroberts.com/lectures/AI4200/week9.1-slides.html#/7/0/0

Trying to get a better handle on CNNs and how they work with channels, pooling, and norming. Also stepping through the PyTorch tutorial on CNNs.
https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html


## 2026-12-05 - Change 3 - #

Using torch canvas to learn the tool and to reconstruct the ResCNN from slide 7 in Week 9.1

## 2026-12-05 - Change 4 - #

Add map viewer notebook to ensure I can see and explore the S2 imagery and the Dynamic World labels

## 2026-12-05 - Change 5 - #

Fix artifacts along edges of label rasters. They're reporting zero for their nodata value, but zero is a valid class (water). Trim off the edges.




