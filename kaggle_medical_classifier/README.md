# Kaggle medical image classifier

This folder contains a self-contained PyTorch training script for the two image datasets in the repository:

- **Chest Cancer:** Adenocarcinoma, Large cell carcinoma, Normal, Squamous Cell Carcinoma
- **Kidney Cancer:** Normal, Tumor

It trains one model per selected dataset. The chest and kidney tasks have different organs and class labels, so the script does not mix them into one classifier. This is an educational baseline and is not a clinical diagnostic tool.

## Run on Kaggle

1. Upload/attach the dataset as a Kaggle input. Keep each dataset in class folders, for example `Chest Cancer/Chest Cancer/Normal/image.png` and `Kidney Cancer/Kidney Cancer/Tumor/image.jpg`.
2. Add `train.py` to a Kaggle notebook (or upload the folder as a notebook utility dataset).
3. Run:

```bash
python train.py --dataset both --epochs 12
```

Run only one task with `--dataset chest` or `--dataset kidney`. Defaults use `/kaggle/input` and save to `/kaggle/working/medical_models`. Kaggle notebooks can also run the file from a cell with `%run /kaggle/input/<your-code-dataset>/train.py --dataset both`.

The classifier uses ResNet18 initialized from scratch by default, so it works with Kaggle Internet disabled. To request ImageNet initialization, add `--pretrained`; if weights cannot be loaded, training falls back to scratch initialization. Settings such as `--batch-size`, `--image-size`, `--learning-rate`, `--workers`, and `--val-fraction` can be changed from the command line.

For each dataset, the script makes a reproducible, class-stratified train/validation split and writes `best_model.pth` plus `metrics.json` under its output subfolder. It saves full training checkpoints at an epoch gap instead of after every validation pass. The defaults save at epochs 5 and 10 and always save the final epoch. Only the three newest epoch checkpoints are retained. Use `--checkpoint-every 2 --keep-checkpoints 5` for a shorter gap and larger history, or `--checkpoint-every 1 --keep-checkpoints 3` to preserve the former behavior with bounded disk use. The JSON includes class counts, epoch history, validation accuracy/loss, and a confusion matrix. Enable a Kaggle GPU accelerator for practical training speed.

## Expected layout

```text
input/
+-- chest-cancer/
|   `-- Chest Cancer/Chest Cancer/<class name>/<images>
`-- kidney-cancer/
    `-- Kidney Cancer/Kidney Cancer/<class name>/<images>
```

