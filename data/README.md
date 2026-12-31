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

## 2. Ethiopian local data (CONFIDENTIAL)
Only after ethics approval and data-sharing agreement. Only on the approved secure computer.
Never copy to GitHub, Google Drive, email or any cloud service.

Make a CSV with columns: `patient_id, image_path, label (0 benign/normal, 1 malignant), laterality (L/R)`
using pseudonymised IDs only, then:

`python -m src.prepare_local --csv local_list.csv --out data/local_cache`
