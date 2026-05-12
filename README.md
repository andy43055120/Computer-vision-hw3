# NYCU Computer Vision 2026 HW3
- Student ID: 111550148
- Name: 陳冠達

## Introduction
This task focuses on instance segmentation, where the model predicts the class label, bounding box, confidence score, and mask for each object.
My core idea is to use Mask R-CNN with a ResNet-FPN backbone as the base model.

## Environment Setup
Required libraries can be installed using:
```base
pip install -r requirements.txt
```

## Usage
### Training
How to train your model.
```bash
python hw3.py
```

### Inference
Run inference using a trained model checkpoint:
```bash
python hw3.py --predict_only path/to/model.pt
```

## Performance Snapshot
<img width="1445" height="60" alt="image" src="https://github.com/user-attachments/assets/a83aca0b-76ce-46a3-945a-8b990d6f6b04" />
