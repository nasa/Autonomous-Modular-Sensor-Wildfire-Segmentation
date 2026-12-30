## Authors & Contact Information
Yajvan Ravan (NASA Langley Intern): yajvanravan@gmail.com

Aref Malek (NASA Langley Intern): malek.aref1@gmail.com

Chester Dolph (NASA Langley): chester.v.dolph@nasa.gov

Nikhil Behari (NASA Langley Intern): nikhilbehari@gmail.com


## Creating Environment
To run the code, first create a Conda environment with the necessary dependencies by running the following code at the terminal

    conda create --file windows_environment.yml

Replace the yaml file with the mac one if you are using a mac (the only difference is the usage of cuda)

## Dataset

[Download the dataset and model weights from Google Drive](https://drive.google.com/drive/folders/1-u4vs9rqwkwgdeeeoUhftCxrfe_4QPTn). Place the extracted `data` folder at the repository root so that `data/ams_data/processed_images_new/` and `data/model_weights/` are available. If a Git checkout contains small Git LFS pointer files, use the Drive download to obtain the images and masks.

Each full scene is a 12-channel TIFF with a manually annotated PNG fire mask. Each patch is a 256 × 256 pixel crop paired with its mask. The [scene folders](https://drive.google.com/drive/folders/1wLKez6puQpO8vvLZzGSdKm9tIFTv6pa1) also include three-channel views (`visual_spectrum`, `color_infrared`, `fire_emphasizing`) and individual bands (`infrared`, `swir`, `thermal`).

The released patch counts agree with the saved output in the [classifier training notebook](train_classifier.ipynb). [Section 3.1 of the paper](https://arxiv.org/html/2601.14475#S3.SS1) reports one additional patch in each split.

| Split | Instrument | Full scenes | Released patch pairs | Reported in the paper |
| --- | --- | ---: | ---: | ---: |
| Training | AMS | 18 | 4,258 | 4,259 |
| Test | MASTER | 2 | 84 | 85 |

Use the [released patches](https://drive.google.com/drive/folders/1OicDEboL0FsARFoRUXH2cKc9mWfSzsGD) to reproduce the split. Rerunning the [patching notebook](patch_dataset.ipynb) overwrites files. Training crops are sampled randomly and can overlap. The [validity filter](dataset_patching.py#L10-L13) retained crops from 10 of the 18 AMS scenes. Test crops come from a fixed, non-overlapping grid, with 75 valid crops from the 2016 scene and 9 from the 2019 scene.

### Matching scenes, masks and source granules

Under `data/ams_data/processed_images_new/`, pair [full scenes](https://drive.google.com/drive/folders/1yupZ78Acmcx4ZkhiSo3r_-dys0HH254a) in `labelled_images/complete_images/{train,test}/` with [fire masks](https://drive.google.com/drive/folders/1Ke3p2djFe_pB7SrazTiZJg7vQlMSq_H0) in `ground_truth_masks/{train,test}/` by matching the filename before the extension.

To recover the original Level 1B filename, remove the `CLEANTIF_TIF_` prefix and replace `.tif` or `.png` with `.hdf`. All 20 filenames are listed in [the processing code](AMS_dataset_processing.py#L80-L111) and [normalization_constants.json](https://drive.google.com/file/d/1HxCYxo0QYZaEkw0uw9jfMXcG1pIXOnI0/view). The masks align with the processed scenes. Mapping them to native Level 1B pixels requires accounting for the [resampling and cropping](AMS_dataset_processing.py#L300-L335).

- **AMS** — The 18 scenes cover 16 flights. Look up each flight in the [NASA AMS mission browser](https://asapdata.arc.nasa.gov/AMS/missions.html) and [request the data](https://asapdata.arc.nasa.gov/AMS/order.html) by flight number, flight date and track. For example, `AMSL1B_1280105_05_20111019_2128_2132_V01.hdf` identifies flight 12-801-05, track 05, on October 19, 2011.
- **MASTER** — Download the original HDF files from ORNL DAAC with an Earthdata Login. The test scenes come from [SARP 2016](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_SARP_2016/data/MASTERL1B_1662900_12_20160617_2204_2219_V01.hdf) and [FIREX-AQ 2019](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_FIREX_AQ_JulySept_2019/data/MASTERL1B_1981718_09_20190804_0020_0023_V01.hdf).

## Data Preprocessing

1. AMS_dataset_processing.py
2. dataset_patching.py
3. process_ams_data.ipynb
4. patch_dataset.ipynb
5. dataset_utils.py 

The preprocessing code reorients, resamples and normalizes the source images. [The annotation notebook](generate_data_for_annotation.ipynb) prepares images for manual labeling in Roboflow. The patching code crops images and masks together, and `dataset_utils.py` loads the resulting pairs into TensorFlow.

## Models
1. classifier_model.py
2. segmentation_model.py
3. combined_algorithm.py

These files contain the network architectures for our model and the last one combines the networks into a complete wildfire localization model. 

## Training/Testing
1. training_utils.py
2. train_classifier.ipynb
3. train_segmenter.ipynb
4. optimize_classifier_hyperparameters.ipynb
5. test_models.ipynb
6. combine_models.ipynb
7. simulation.py

These files contain code to train, test, and combine our models. 1 contains utilities to visualize training metrics. 2 and 3 were used to train our networks. 4 was used to optimize network hyperparameters. 5 was used for testing. 6 and 7 were used to combine the networks and simulate the entire model. Trained model weights are in the data folder. The simulation can be run with 7 (simulation.py), and the model weights & image can be changed if desired.

## Benchmarking/Results
1. generate_figures.ipynb
2. benchmark_landsat_results.ipynb

These files contain code to generate figures and results for our paper. The latter contains a reference to a file 'pereira_segmentation_models.py' that uses code from *[Active Fire Detection in Landsat-8 Imagery: a Large-Scale Dataset and a Deep-Learning Study](https://github.com/pereira-gha/activefire)* to compare our results. The file itself has been removed for copyright, but the code can be found in the original authors' Github


