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

The processed dataset and weights are separate from the original Level 1B observations. Training on the released patches does not require the original HDF files. To process the observations again, see [the source instructions below](#accessing-the-original-level-1b-data).

## Released data

Each full scene is a 12-channel TIFF with a manually annotated PNG fire mask. Each patch is a 256 × 256 pixel crop paired with its mask. The [scene folders](https://drive.google.com/drive/folders/1wLKez6puQpO8vvLZzGSdKm9tIFTv6pa1) also include three-channel views (`visual_spectrum`, `color_infrared`, `fire_emphasizing`) and individual bands (`infrared`, `swir`, `thermal`).

The released patch counts agree with the saved output in the [classifier training notebook](../train_classifier.ipynb). [Section 3.1 of the original paper](https://arxiv.org/html/2601.14475v1#S3.SS1) reports one additional patch in each split. The hidden macOS `.DS_Store` file in each local image directory accounts for the extra entry in each split that was erroneously included in the original version of the paper.

| Split | Instrument | Full scenes | Released patch pairs | Reported in the original paper |
| --- | --- | ---: | ---: | ---: |
| Training | AMS | 18 | 4,258 | 4,259 |
| Test | MASTER | 2 | 84 | 85 |

Use the [released patches](https://drive.google.com/drive/folders/1OicDEboL0FsARFoRUXH2cKc9mWfSzsGD) to reproduce the split. Rerunning the [patching notebook](../patch_dataset.ipynb) overwrites files. Training crops are sampled randomly and can overlap. The [validity filter](../dataset_patching.py#L10-L13) retained crops from 10 of the 18 AMS scenes. Test crops come from a fixed, non-overlapping grid, with 75 valid crops from the 2016 scene and 9 from the 2019 scene.

### Matching scenes, masks and source granules

Under `data/ams_data/processed_images_new/`, pair [full scenes](https://drive.google.com/drive/folders/1yupZ78Acmcx4ZkhiSo3r_-dys0HH254a) in `labelled_images/complete_images/{train,test}/` with [fire masks](https://drive.google.com/drive/folders/1Ke3p2djFe_pB7SrazTiZJg7vQlMSq_H0) in `ground_truth_masks/{train,test}/` by matching the filename before the extension.

All 20 filenames are listed in [the processing code](../AMS_dataset_processing.py#L80-L111) and [normalization_constants.json](https://drive.google.com/file/d/1HxCYxo0QYZaEkw0uw9jfMXcG1pIXOnI0/view). The masks align with the processed scenes. Mapping them to native Level 1B pixels requires accounting for the [resampling and cropping](../AMS_dataset_processing.py#L300-L335).

### Accessing the original Level 1B data

- **AMS** — Browse the [NASA AMS flight archive](https://asapdata.arc.nasa.gov/AMS/missions.html) and [request the original data from NASA Ames](https://asapdata.arc.nasa.gov/AMS/order.html). Include the flight number, date and track for each scene in the [training table](#ams-training-scenes).
- **MASTER** — Sign in with an Earthdata Login to download the two test observations from ORNL DAAC for [SARP 2016](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_SARP_2016/data/MASTERL1B_1662900_12_20160617_2204_2219_V01.hdf) and [FIREX-AQ 2019](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_FIREX_AQ_JulySept_2019/data/MASTERL1B_1981718_09_20190804_0020_0023_V01.hdf).

### Source granule IDs

#### AMS training scenes

The 18 training scenes come from 16 flights. Each flight number links to its NASA mission summary.

| Flight | Date (UTC) | Track | Level 1B granule filename |
| --- | --- | --- | --- |
| [0700103](https://asapdata.arc.nasa.gov/AMS/sum/0700103.sum) | 2006-10-28 | 01 | `AMSL1B_0700103_01_20061028_0048_0056_V02.hdf` |
| [0700202](https://asapdata.arc.nasa.gov/AMS/sum/0700202.sum) | 2007-06-02 | 07 | `AMSL1B_0700202_07_20070602_1850_1854_V02.hdf` |
| [0704200](https://asapdata.arc.nasa.gov/AMS/sum/0704200.sum) | 2007-08-16 | 01 | `AMSL1B_0704200_01_20070816_1450_1456_V02.hdf` |
| [0704300](https://asapdata.arc.nasa.gov/AMS/sum/0704300.sum) | 2007-08-29 | 01 | `AMSL1B_0704300_01_20070829_0152_0157_V02.hdf` |
| [0704400](https://asapdata.arc.nasa.gov/AMS/sum/0704400.sum) | 2007-09-08 | 19 | `AMSL1B_0704400_19_20070908_1452_1458_V02.hdf` |
| [0805000](https://asapdata.arc.nasa.gov/AMS/sum/0805000.sum) | 2007-10-24 | 10 | `AMSL1B_0805000_10_20071024_1840_1846_V02.hdf` |
| [0805100](https://asapdata.arc.nasa.gov/AMS/sum/0805100.sum) | 2007-10-25 | 13 | `AMSL1B_0805100_13_20071025_1935_1939_V02.hdf` |
| [0805200](https://asapdata.arc.nasa.gov/AMS/sum/0805200.sum) | 2007-10-26 | 30 | `AMSL1B_0805200_30_20071026_2228_2235_V02.hdf` |
| [0805300](https://asapdata.arc.nasa.gov/AMS/sum/0805300.sum) | 2007-10-28 | 11 | `AMSL1B_0805300_11_20071028_1816_1825_V02.hdf` |
| [0805300](https://asapdata.arc.nasa.gov/AMS/sum/0805300.sum) | 2007-10-28 | 18 | `AMSL1B_0805300_18_20071028_1914_1918_V02.hdf` |
| [0806600](https://asapdata.arc.nasa.gov/AMS/sum/0806600.sum) | 2008-07-08 | 13 | `AMSL1B_0806600_13_20080708_1757_1807_V02.hdf` |
| [0806600](https://asapdata.arc.nasa.gov/AMS/sum/0806600.sum) | 2008-07-08 | 32 | `AMSL1B_0806600_32_20080708_2244_2247_V02.hdf` |
| [0806700](https://asapdata.arc.nasa.gov/AMS/sum/0806700.sum) | 2008-07-19 | 07 | `AMSL1B_0806700_07_20080719_1858_1903_V02.hdf` |
| [0807000](https://asapdata.arc.nasa.gov/AMS/sum/0807000.sum) | 2008-09-19 | 01 | `AMSL1B_0807000_01_20080919_1552_1555_V01.hdf` |
| [1180104](https://asapdata.arc.nasa.gov/AMS/sum/1180104.sum) | 2011-07-22 | 05 | `AMSL1B_1180104_05_20110722_2000_2003_V01.hdf` |
| [1180107](https://asapdata.arc.nasa.gov/AMS/sum/1180107.sum) | 2011-07-26 | 02 | `AMSL1B_1180107_02_20110726_2234_2244_V01.hdf` |
| [1280104](https://asapdata.arc.nasa.gov/AMS/sum/1280104.sum) | 2011-10-18 | 02 | `AMSL1B_1280104_02_20111018_1738_1741_V01.hdf` |
| [1280105](https://asapdata.arc.nasa.gov/AMS/sum/1280105.sum) | 2011-10-19 | 05 | `AMSL1B_1280105_05_20111019_2128_2132_V01.hdf` |

#### MASTER test scenes

The filenames link to the HDF downloads. The granule IDs link to the NASA catalog records.

| Campaign | Level 1B granule filename | NASA CMR granule ID |
| --- | --- | --- |
| SARP 2016 | [`MASTERL1B_1662900_12_20160617_2204_2219_V01.hdf`](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_SARP_2016/data/MASTERL1B_1662900_12_20160617_2204_2219_V01.hdf) | [`G2993071435-ORNL_CLOUD`](https://cmr.earthdata.nasa.gov/search/concepts/G2993071435-ORNL_CLOUD.umm_json) |
| FIREX-AQ 2019 | [`MASTERL1B_1981718_09_20190804_0020_0023_V01.hdf`](https://data.ornldaac.earthdata.nasa.gov/protected/master/MASTER_FIREX_AQ_JulySept_2019/data/MASTERL1B_1981718_09_20190804_0020_0023_V01.hdf) | [`G2732136805-ORNL_CLOUD`](https://cmr.earthdata.nasa.gov/search/concepts/G2732136805-ORNL_CLOUD.umm_json) |
