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

Cloning this repository downloads the code without the dataset or model weights. Git LFS is no longer required for a fresh clone.

[Download the dataset and weights from Google Drive](https://drive.google.com/drive/folders/1-u4vs9rqwkwgdeeeoUhftCxrfe_4QPTn) and place `ams_data/` and `model_weights/` inside the repository's `data/` directory. See the [data guide](data/README.md) for the directory layout, patch counts and source observations.

> **Updating an older checkout?** Back up your existing `data/` directory outside the repository before pulling this change. Git can remove previously tracked files during the update. Restore your local data afterward.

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


