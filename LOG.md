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

With the intro CNN, I get these values with an 80/20 train/val split:
train loss 0.24864692459567475
Epoch 01/02 | Train Loss: 0.2486 | Val Acc: 0.9127
starting epoch  2
train loss 0.2268604905318973
Epoch 02/02 | Train Loss: 0.2269 | Val Acc: 0.9140

https://www.jessetnroberts.com/torch-canvas/#zip=rVbLjuI4FP0VdFfdJVcpbyCLWfS-5wdarchJnOAi8U3ZJhUo8e8j80hsQlFS96wIJsfn3Ne5fICgLYMUfmLJmggIqH2bY6Mg_QAG6YpAmXEBaRAEBCpI1wQQUt8jwEVWbKgQzLzsLwnkVDHrKIkIiF2bFQ1ViilI10cCAkvz-OsDeAkpiJCt-qQFAnrfGRlcdDsNBAZI_ch_iQjsIU08j0BHJW1Psi6KByN2Q08wRhaWHLIIySI0l3LdmJ_heCQjYxXoajkxFij6W8I4SGxCE78TLgHcaUhvIiawhRQMr9KSl-ZyH8w95eUp51RBWtFGMQJaUqE6VKwcjy6BGUW-rZ5AT-VtGBs_apspDIGyvQ0jigM7jC0XBvqD6mLzL8o2KIFAyds7gdQSd506lZ-ZT6Phos4Qfa3uNXmN2aSOFrOihsuVLa4yOZas2Y2anu-yDA5NI7dR8riWoRfNankb7p1qPgX_az2DLzPW-YF-f5gxP07-PmN9HLx6E00pscP5xD0nDlUHqfcSjAFNoC_Ihm2-jCeyhgtG5YzLj7xZhb7dFOP7U_gUjpWybeVaBi13zJgSNy-UrKK7xig0BxmV9VnkgUnMnLKZL9kFdQqIOd1eFV8W7lB7yWEKEnf6joU9B350x8NusmhdGwWci-7xfAeh9yfzfWrtv53wKOZDYNW2Q2xu9a3u2Q_t68tk-fZkjYNlmlPxw3XaHotYxq9KTCIkOy-EWx1OL1OtmTQ9xhbFYrN4Xzz_s2CLb6fn7xfya0JQs2tfPJJBVzLprT5Hpc4awuVnDXCa3kKiUhkTWmK3BwItnnJR856ZqBqasyZTLaLecHFpYV4LlCzjomTD-aRkjaYmXS8md--M1xt9yV5L1TbrJOYmsS9-fD066f6s84quXSd3V3IUjuGs77Xz3l7J7vW_CbCytnc_C-s3GZubK4mt-2cAnU3dodSQeqNEFvI33axt5LjU0VmOc-QW91rYyHGPorO45sj2ILZbGznuOHR20Ry57_t1ZSNHE0bHJmfIyPNjkdvI0VHR8Z45MsRD29vIcVWiYy9zZCSCfLCQkxOhs6jmyMRf073NOe40dCxjjlypfL2zOUd3QWfO58i191banTBZAjqpniNzPkTl57kdh3qOLIeqbmzOcWLuIX3T-1e7_fWbQN5gsTVjcyTAhvNLH8fjfw


## 2026-12-06 - Change 8 - #

Tweaking model from the initial simple model Gemini proposed to something even simpler as a baseline. Added BareBones CNN. Even barebones is predicting with over 90% accuracy. maybe that's just because most of the area is easy to predict? or maybe 64 channels captures a lot of detail?  I may need to measure each category's performance rather than having a single accuracy metric.

Also updated GEE download script to get more data.

## 2026-12-07 - Change 9 - #1c5686d7

Working on generalist. Looks like ResNet18 is a simple one to begin with and has pre-trained weights. Adapting it to my sentinel-2 task.

Also installing gcloud CLI on HPC so that I can download imagery from my GEE bucket.

## 2026-12-07 - Change 10 - #

