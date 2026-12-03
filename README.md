# DIOR object detection

This project fine-tunes torchvision Faster R-CNN on DIOR using a ResNet-50 or MobileNetV3 backbone. A separate MobileNet notebook adds dropout to the box head.

If you have a local GPU, run `train.py` from a terminal. Otherwise, use the Google Colab notebooks with a GPU runtime. Local CPU training is possible but substantially slower. The notebooks use Colab-specific paths and Google Drive mounting, so they require changes to run in local Jupyter.

## Data

Download and extract DIOR separately. The images, annotations, and checkpoints are not included in the repository. The dataset root should contain:

```text
DIOR/
├── Annotations/Horizontal Bounding Boxes/  # XML annotations
├── ImageSets/Main/                       # train.txt, val.txt, test.txt
├── JPEGImages-trainval/
└── JPEGImages-test/
```

The notebooks include a Google Drive dataset download cell. If that link is unavailable or rate-limited, obtain DIOR separately, put your copy in Google Drive or Colab storage, and extract it into `/content/DIOR`, or change the dataset path to your copy. The notebooks use your mounted Google Drive to save training checkpoints and logs.

## Option 1: Run in Google Colab

Open one of these notebooks in Google Colab and save your own copy:

- [ResNet-50 training and evaluation](notebooks/ResNet50_Colab_Training.ipynb)
- [MobileNetV3 baseline](notebooks/MobileNet_Baselines.ipynb)
- [MobileNetV3 with dropout](notebooks/MobileNet_Dropout.ipynb)

1. In Colab, select a GPU runtime and mount your own Google Drive when prompted.
2. Run the notebook's repository setup and dataset preparation cells. The notebook clones the GitHub repository; its Python scripts must be present there. Put the extracted DIOR data in `/content/DIOR` or update the paths.
3. For a fresh run, choose an output folder without existing checkpoints. Run the training cells in order. The ResNet and dropout notebooks train one epoch at a time and save checkpoints to Drive. The MobileNet baseline notebook can run all 10 epochs continuously.
4. To resume, keep the matching checkpoint and cumulative training log in the output folder and use the notebook's resume instructions. Run evaluation only after the checkpoint is available.

The ResNet notebook's smoke test uses a separate temporary output folder. Its ten training cells are followed by the evaluation cells. Downloads requested by the helper depend on the browser, while its checkpoints and logs are also saved to the mounted Drive.

## Option 2: Run scripts locally

Use a terminal on your own computer with Python 3.10 or later. From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv ../dior-venv
source ../dior-venv/bin/activate
python3 -m pip install torch torchvision pillow matplotlib torchmetrics pycocotools
```

For a GPU, install the appropriate PyTorch build for your platform. From the repository root, run a small smoke test:

```bash
python3 train.py --data-root /path/to/DIOR --backbone resnet50 --train-split train --tiny-test --tiny-train-images 2 --tiny-validation-images 1 --epochs 1 --workers 0 --output-root /tmp/dior-smoke
```

Run a full baseline experiment with `--backbone resnet50` or `--backbone mobilenet`:

```bash
python3 train.py --data-root /path/to/DIOR --backbone resnet50 --output-root outputs
```

The defaults train on `trainval` for 10 epochs, with batch size 2. Use a fresh output directory for a new run. Checkpoints, a cumulative CSV log, and a loss plot are saved in `outputs/resnet50/` or `outputs/mobilenet/`. The MobileNet dropout experiment is implemented in its notebook.

To continue a run, use the most recent numbered checkpoint, its matching `training_log.csv` in the same output directory, and the same backbone and split:

```bash
python3 train.py --data-root /path/to/DIOR --backbone resnet50 --output-root outputs --resume outputs/resnet50/checkpoint_epoch_03.pth --epochs 10
```

Evaluate a checkpoint on the test set with:

```bash
python3 evaluate.py --data-root /path/to/DIOR --checkpoint outputs/resnet50/checkpoint_epoch_10.pth --output evaluation/resnet50
```

Add `--limit 2` and use a fresh output folder for a quick evaluation smoke test. The full evaluation saves metrics, per-class AP, predictions, and example images. Use a different output folder for each checkpoint or evaluation configuration.

See [TRAINING.md](TRAINING.md) for more about the training defaults and [DIOR_Data/README.md](DIOR_Data/README.md) for the data loader and checks.
