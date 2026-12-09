# Skin Lesion Classifier (Research Demo)

> **Research and educational demo only.** This is not a medical device and does not provide a diagnosis. Do not use it to make health decisions.

A PyTorch image classifier for seven types of pigmented skin lesions, served through a FastAPI web app with a simple upload page.

## What it does

- Fine-tunes a pretrained ResNet18 on the HAM10000 dermatoscopic dataset (10,015 images, 7 classes)
- Splits data by lesion, not by image, to prevent train/test leakage
- Handles heavy class imbalance with a class-weighted loss and macro-F1 as the selection metric
- Serves predictions through a REST API (`/predict`) and a browser upload page

## Results (validation set, 1,532 images)

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Frozen backbone (baseline) | 0.581 | 0.372 |
| Last block fine-tuned | 0.680 | 0.496 |

Melanoma recall is 0.68 and basal cell carcinoma recall is 0.56. The best epoch was chosen on this same validation set, so these numbers are slightly optimistic. A one-time test-set evaluation is planned.

## Results (validation and test)

ResNet18 fine-tuned on HAM10000 (7 classes), using lesion-level splits so images of the same lesion never appear in both training and evaluation.

| Split | Images | Accuracy | Macro-F1 | Macro-recall |
|---|---|---|---|---|
| Validation | 1,532 | 0.680 | 0.496 | 0.588 |
| Test (run once) | 1,502 | 0.692 | 0.541 | 0.642 |

Macro-F1 is the primary metric. Accuracy is misleading here because nevus makes up about 67% of the data.

Class-weighted training favors recall on rare classes (test: basal cell carcinoma 0.79, actinic keratosis 0.75, vascular lesions 0.81) at the cost of precision (0.38 to 0.53). Melanoma recall is 0.62, and about 13% of nevi are misclassified as melanoma. Dermatofibroma and vascular lesion results rest on only 20 and 21 test images, so they are noisy. Full per-class reports are in `outputs/`.

**This is a research and educational demo, not a diagnostic tool.**

## Project structure

- `src/config.py` - paths and settings
- `src/dataset.py` - metadata, lesion-level splits, augmentation, data loaders
- `src/model.py` - ResNet18 with a new classification head
- `src/train.py` - training loop (baseline and fine-tuning)
- `src/evaluate.py` - per-class report and confusion matrix
- `src/predict.py`, `src/api.py` - inference and the web API
- `static/index.html` - upload page

## Setup

1. Create and activate a virtual environment, then install dependencies:

```
   pip install -r requirements.txt
```

2. Download HAM10000 from the Harvard Dataverse. Put all images in `data/raw/images/` and the metadata file at `data/raw/HAM10000_metadata.csv`.

3. Train the baseline, then fine-tune:

```
   python -m src.train --epochs 5
   python -m src.train --finetune --epochs 4
```

4. Evaluate and run the app:

```
   python -m src.evaluate --split val --checkpoint best_finetuned.pt
   uvicorn src.api:app --port 8000
```

Model weights and data are not stored in this repository.

## Run with Docker

Place the fine-tuned checkpoint at `outputs/checkpoints/best_finetuned.pt`, then:

```
docker build -t skin-lesion-api .
docker run --rm -p 8000:8000 skin-lesion-api
```

Open http://127.0.0.1:8000/ in a browser.

## Deployment (AWS)

The Docker image was pushed to Amazon ECR and run on a single EC2 instance (t3.small), then terminated after testing.

- **No stored credentials:** the instance pulled the image using an IAM role, not access keys or passwords.
- **Restricted access:** web port 80 was open to a single IP address only, with no SSH access.
- **HTTP only:** there was no encryption, so the demo should only receive public dataset images, never real patient photos.
- **Cost controls:** an account spending limit was set, and the instance was shut down after verification.

## Limitations

- Trained on dermatoscopic images; it performs poorly on ordinary phone photos.
- Rare classes have very few validation images, so their scores are noisy.
- Confidence values are not calibrated medical probabilities.
- HAM10000 is licensed for non-commercial use, so this project is for learning and demonstration only.

## Status

Trained, evaluated, containerized with Docker, and deployed to AWS (ECR + EC2). The instance has since been terminated to avoid cost. Next: error analysis and improvements, then a vision-language extension.