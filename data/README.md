# Wildfire dataset and model weights

[Download the data folder from Google Drive](https://drive.google.com/drive/folders/1-u4vs9rqwkwgdeeeoUhftCxrfe_4QPTn). Extract all parts of the download and place `ams_data/` and `model_weights/` next to this README. Run the notebooks from the repository root.

```text
data/
├── ams_data/
│   ├── template.tif
│   └── processed_images_new/
│       ├── ground_truth_masks/
│       ├── labelled_images/
│       └── patches/
└── model_weights/
```

The processed dataset and weights are separate from the original Level 1B observations. Training on the released patches does not require the original HDF files. To process the observations again, see [the source instructions below](#matching-scenes-masks-and-source-granules).

## Released data

Each full scene is a 12-channel TIFF with a manually annotated PNG fire mask. Each patch is a 256 × 256 pixel crop paired with its mask. The [scene folders](https://drive.google.com/drive/folders/1wLKez6puQpO8vvLZzGSdKm9tIFTv6pa1) also include three-channel views (`visual_spectrum`, `color_infrared`, `fire_emphasizing`) and individual bands (`infrared`, `swir`, `thermal`).

The released patch counts agree with the saved output in the [classifier training notebook](../train_classifier.ipynb). [Section 3.1 of the paper](https://arxiv.org/html/2601.14475#S3.SS1) reports one additional patch in each split. The hidden macOS `.DS_Store` file in each local image directory accounts for the extra entry in each split that was erroneously included in the original version of the paper.

| Split | Instrument | Full scenes | Released patch pairs | Reported in the original paper |
| --- | --- | ---: | ---: | ---: |
| Training | AMS | 18 | 4,258 | 4,259 |
| Test | MASTER | 2 | 84 | 85 |

Use the [released patches](https://drive.google.com/drive/folders/1OicDEboL0FsARFoRUXH2cKc9mWfSzsGD) to reproduce the split. Rerunning the [patching notebook](../patch_dataset.ipynb) overwrites files. Training crops are sampled randomly and can overlap. The [validity filter](../dataset_patching.py#L10-L13) retained crops from 10 of the 18 AMS scenes. Test crops come from a fixed, non-overlapping grid, with 75 valid crops from the 2016 scene and 9 from the 2019 scene.

### Matching scenes, masks and source granules

Under `data/ams_data/processed_images_new/`, pair [full scenes](https://drive.google.com/drive/folders/1yupZ78Acmcx4ZkhiSo3r_-dys0HH254a) in `labelled_images/complete_images/{train,test}/` with [fire masks](https://drive.google.com/drive/folders/1Ke3p2djFe_pB7SrazTiZJg7vQlMSq_H0) in `ground_truth_masks/{train,test}/` by matching the filename before the extension.

To recover the original Level 1B filename, remove the `CLEANTIF_TIF_` prefix and replace `.tif` or `.png` with `.hdf`. All 20 filenames are listed in [the processing code](../AMS_dataset_processing.py#L80-L111) and [normalization_constants.json](https://drive.google.com/file/d/1HxCYxo0QYZaEkw0uw9jfMXcG1pIXOnI0/view). The masks align with the processed scenes. Mapping them to native Level 1B pixels requires accounting for the [resampling and cropping](../AMS_dataset_processing.py#L300-L335).

- **AMS** — The 18 scenes cover 16 flights. Look up each flight in the [NASA AMS mission browser](https://asapdata.arc.nasa.gov/AMS/missions.html) and [request the data](https://asapdata.arc.nasa.gov/AMS/order.html) by flight number, flight date and track. For example, `AMSL1B_1280105_05_20111019_2128_2132_V01.hdf` identifies flight 12-801-05, track 05, on October 19, 2011.
- **MASTER** — Download the original HDF files from ORNL DAAC with an Earthdata Login. The test scenes come from [SARP 2016](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_SARP_2016/data/MASTERL1B_1662900_12_20160617_2204_2219_V01.hdf) and [FIREX-AQ 2019](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_FIREX_AQ_JulySept_2019/data/MASTERL1B_1981718_09_20190804_0020_0023_V01.hdf).
