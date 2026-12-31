# Data folder (nothing here is uploaded to GitHub)

## 1. CBIS-DDSM (public)
Download the JPEG version from Kaggle ("CBIS-DDSM: Breast Cancer Image Dataset"). Unzip so that you have:

```
data/cbis-ddsm/
  csv/mass_case_description_train_set.csv
  csv/mass_case_description_test_set.csv
  csv/calc_case_description_train_set.csv
  csv/calc_case_description_test_set.csv
  csv/dicom_info.csv
  jpeg/<SeriesInstanceUID>/*.jpg
```

Then: `python -m src.prepare_cbis --root data/cbis-ddsm --out data/cbis_cache`
