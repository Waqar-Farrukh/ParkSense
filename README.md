# ParkSense: Parking Space Occupancy Classification

AIC354 Machine Learning Fundamentals · Assignment 4 · COMSATS University Islamabad, Lahore

**Live app:** https://parksense-smart-parking.streamlit.app

ParkSense looks at a parking-lot image and its marked spaces, and labels every space as occupied or vacant.
Three models are compared: HOG + Linear SVM, a Small CNN and ResNet18.

## Results
| Model | PKLot test (same cameras, new days) | Open-Space (different dataset) |
|---|---|---|
| HOG + Linear SVM | 98.81% | 80.31% |
| Small CNN | 99.87% | 86.13% |
| ResNet18 | 99.85% | 89.46% |

- PKLot: 693,755 labelled spaces, split by acquisition day (500,721 train / 112,405 validation / 80,629 test). Scores use a 20,000-crop test sample.
- Open-Space: 69 test images, 5,236 spaces, never used for training. Always answering "occupied" scores 73.64% on it.
- Open-Space figures are the stored Colab evaluation. The app crop/JPEG pipeline can shift results slightly; an earlier app re-run gave 86.08% (CNN), 89.82% (ResNet18) and 82.47% (HOG). HOG is more sensitive to small crop/JPEG differences. The results remain cross-dataset test results, not a claim of broad real-world generalisation.

## Re-run the external evaluation
From the project root, run `python scripts/evaluate_xml_folder.py data_external/OpenSpace_test`. This evaluates the saved models without retraining.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository (use Git or GitHub Desktop). `.gitignore` already skips the large training files.
2. On share.streamlit.io choose Create app, pick the repository, branch `main`, main file `app.py`.
3. Paste the live link at the top of this file and at the top of the notebook.

## Folder guide
- `app.py` Streamlit application
- `models/` trained models (`.onnx` and `.joblib` are used by the app, `.pt` are the PyTorch checkpoints)
- `samples/` demo images with their XML files (PKLot and Open-Space)
- `layouts/` saved space layouts for PUCPR and UFPR05
- `results/` model comparison, split summary and Open-Space results
- `data_external/OpenSpace_test/` all 69 Open-Space test images and matching XML files (YOLO labels converted to ParkSense XML)
- `data_external/OpenSpace_ParkSense_Test.zip` the original 69-image/69-XML archive, included alongside the extracted folder for convenient transfer
- `scripts/` data preparation, training helpers, ONNX export, layout/sample generation and external evaluation scripts. The layout/sample-generation helpers require `artifacts/split_metadata.csv`, which is recreated by the training notebook and intentionally not committed because it is very large.
- `ParkSense_Training.ipynb` training notebook (run in Colab; download the executed copy for submission)

## Scope
The app needs the outlines of the parking spaces (PKLot-style XML or a saved layout). It does not find spaces by itself, works on still images, and has been tested on two datasets only.

## Data and citation
PKLot: Almeida et al. (2015), Expert Systems with Applications 42(11), 4937-4949. CC BY 4.0.
https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/
Dataset download: http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz (4.9 GB, not included).
Open-Space Parking Occupancy Dataset (GitHub), used for external testing only.
