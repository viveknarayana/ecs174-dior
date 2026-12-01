# DIOR Dataset Preparation

ECS 174 Final Project: Satellite Object Detection with Faster R-CNN

## Files
- `dataset.py`: PyTorch dataset loader for DIOR images and XML annotations.
- `classes.py`: the single canonical, ordered class-name list and XML normalization.
- `../scripts/check_boxes.py`: standalone ground-truth box preview script.
- `../scripts/count_classes.py`: standalone per-class object-count and chart script.
- `DIOR_Data_Prep.ipynb`: Dataset verification, loader testing, and visualizations.
- `Main/`: Official train (5,862), validation (5,863), and test (11,738) splits.
- `../previews/class_distribution.png`: Distribution of 192,518 annotated objects across 20 classes.
- `../previews/ground_truth/`: 20 images with bounding boxes drawn from XML annotations.

## Setup
1. Download and extract the DIOR dataset.
2. Keep the repository files in place and pass the extracted DIOR folder as the dataset root.
3. Install PyTorch, torchvision, and Pillow. See the root README for complete setup.

## Usage

```python
import sys
sys.path.insert(0, "DIOR_Data")  # Run from the repository root.
from dataset import DIORDataset, collate_fn
from torch.utils.data import DataLoader

dataset = DIORDataset("/content/DIOR", split="train")
loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
```

Run the checks from the repository root (install matplotlib for the plots):

```bash
python scripts/check_boxes.py --root /path/to/DIOR --count 20
python scripts/count_classes.py --root /path/to/DIOR --split train
```

The notebook's recount reports **192,518 objects across all XML annotations**; use this local data count in the report, and describe it as the count from this dataset copy.
## Important Reminder
`dataset.py` expects the below structure when running:

DIOR/
├── ImageSets/Main/
├── JPEGImages-trainval/
├── JPEGImages-test/
└── Annotations/
    └── Horizontal Bounding Boxes/

**Note:** The full DIOR dataset is not included in this ZIP. 

