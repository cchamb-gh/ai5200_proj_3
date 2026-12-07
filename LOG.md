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


## 2026-12-06 - Change 6 - #e2f89c2d 

Input Augmentation: add 5 spectral indices that are relevant to landcover classification. Compare before and after accuracy. Expecting improvement of 1 - 2% in test accuracy in general with possibly better accuracy in the land/water boundaries.

    After:
    ```
    starting epoch  1
    train loss 0.23972721517768586
    Epoch 01/04 | Train Loss: 0.2397 | Val Acc: 0.8796
    starting epoch  2
    train loss 0.20922222921978412
    Epoch 02/04 | Train Loss: 0.2092 | Val Acc: 0.8802
    starting epoch  3
    train loss 0.20198797997512266
    Epoch 03/04 | Train Loss: 0.2020 | Val Acc: 0.8804
    starting epoch  4
    train loss 0.19757623259337823
    Epoch 04/04 | Train Loss: 0.1976 | Val Acc: 0.8896
    ```

    Overall Accuracy: 0.8680 (86.80%) | 3,179,689/3,663,392 pixels

### On the test image:

    ID  Class                    Support    Recall  Precision
    ---------------------------------------------------------
    0  water                    637,963    0.9601     0.9724
    1  trees                  2,503,396    0.9928     0.8590
    2  grass                    307,473    0.0868     0.6115
    3  flooded vegetation         1,995    0.0000     0.0000
    4  crops                     86,129    0.0837     0.6017
    5  shrub and scrub           27,440    0.0270     0.1521
    6  built                     71,644    0.5878     0.5830
    7  bare                      27,139    0.1822     0.6848
    8  snow and ice                 213    0.0000        N/A

    Macro-Averaged Recall: 0.3245

Confusion matrix shows I did even better than Google Dynamic World on my test image because it had mislabeled some pixels as snow/ice, but the image was from summer in Tennessee. My model didn't make that mistake.


## 2026-12-06 - Change 7 - #26d0e6e1

Once I had the model training and running with test data at an acceptable rate, I switched gears to project organization in preparation for larger HPC runs. I updated README. Then I used AI to help separate all the code in my "one big jupyter notebook" into separate train, model, evaluate scripts that can be driven from CLI or notebook. Delegating that aspect of code organization will allow me to focus on the training regimen and specialist model design.

I started populating the README with the key info about what problem I'm solving, other approaches to this problem, where the data is from, etc.

