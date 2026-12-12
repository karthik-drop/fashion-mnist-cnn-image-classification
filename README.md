# Image Classification on Fashion-MNIST (CNN, PyTorch)

22DS52E1OJ Live Project – MBA Data Science
Name: Reddy Krishna Sri Karthik Chowdary | ID: 25924080076

A CNN trained from scratch on Fashion-MNIST reaches **93.34% test accuracy** (10,000 unseen images).

## Contents
- `fashion_mnist_classifier.py` – full pipeline: data, CNN, training, evaluation, prediction (cells marked `# %%`)
- `build_deliverables.py` – builds execution screenshots, PPT and PDF report from the real outputs
- `outputs/` – training curves, confusion matrix, predictions, classification report, metrics, saved model
- `outputs/screenshots/` – execution screenshots (dataset, model, training, evaluation, prediction)
- `Image_Classification_Presentation.pptx` – presentation (20 slides)
- `Live_Project_Report.pdf` – final report

## Run
```bash
pip install torch torchvision scikit-learn matplotlib seaborn python-pptx pymupdf pillow
python fashion_mnist_classifier.py
```
The dataset is downloaded automatically by torchvision.
