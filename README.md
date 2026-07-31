# AI-ML Assignment - 9: Image Classification using CNN (Cats vs Dogs)

This repository contains my submission for **AI-ML Assignment-9**. The task is to build a Convolutional Neural Network (CNN) that classifies images of cats and dogs.

> **Submission format:** both `Assignment-9.ipynb` (Jupyter notebook) and `Assignment-9.py` (Python script) are included and are functionally identical.

---

## Objective

Build and evaluate a Convolutional Neural Network (CNN) that classifies images of cats and dogs from the **Cats vs Dogs** dataset. The model should be trained end-to-end on image data, evaluated on a held-out test set, and analyzed with appropriate metrics and visualizations.

---

## Dataset

- **Name:** Dog and Cat Classification Dataset
- **Source (Kaggle):** https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset
- **Classes:** 2 — `Cat`, `Dog`
- **Original size:** 12,499 cat images + 4,282 dog images (the full dataset is imbalanced)
- **Subset used for training:** A balanced subset of **2,000 cat + 2,000 dog** images (randomly sampled) was used to keep training time reasonable on CPU while preserving the binary classification setup. The full dataset can be substituted by changing the `DATA_DIR` path in the script.

> The dataset itself is **not** committed to this repository. Please download it from the Kaggle link above and place it under `data/PetImages/`, or use the balanced subset as shown.

---

## Libraries Used

| Library | Version (tested) | Purpose |
|---|---|---|
| Python | 3.11 | Runtime |
| TensorFlow / Keras | 2.21.0 | Model building, training, image generators |
| NumPy | 2.4.6 | Numerical operations |
| Matplotlib | 3.10.9 | Plotting (accuracy/loss curves, sample images) |
| Seaborn | 0.13.2 | Confusion matrix heatmap |
| scikit-learn | 1.9.0 | Accuracy, precision, recall, F1, confusion matrix |
| Pillow (PIL) | 12.2.0 | Reading sample images for inspection |

---

## Methodology

1. **Load & explore the data** — inspect folder structure, count images per class, sample image dimensions, and display 5 sample images.
2. **Preprocess** — resize all images to `128 × 128`, normalize pixel values to `[0, 1]` via `ImageDataGenerator(rescale=1/255)`, and split into **80% training / 20% validation** using `validation_split=0.2`.
3. **Build CNN** — three convolutional blocks (`32 → 64 → 128` filters, each followed by `MaxPooling2D`), a `Flatten` layer, a `Dense(128, ReLU)` layer, and a `Dense(1, Sigmoid)` output layer.
4. **Compile & train** — `Adam` optimizer, `binary_crossentropy` loss, `accuracy` metric, **10 epochs** with batch size 64.
5. **Evaluate** — accuracy, precision, recall, F1-score, confusion matrix, accuracy/loss vs epoch curves, and a short observation write-up.

---

## CNN Architecture

```
Input (128 × 128 × 3)
│
├── Conv2D(32,  3×3, ReLU)     →  (126, 126, 32)
├── MaxPooling2D(2×2)           →  (63, 63, 32)
├── Conv2D(64,  3×3, ReLU)     →  (61, 61, 64)
├── MaxPooling2D(2×2)           →  (30, 30, 64)
├── Conv2D(128, 3×3, ReLU)     →  (28, 28, 128)
├── MaxPooling2D(2×2)           →  (14, 14, 128)
├── Flatten                     →  (25088)
├── Dense(128, ReLU)            →  (128)
└── Dense(1, Sigmoid)           →  (1)            # cat (0) vs dog (1)
```

**Total trainable parameters:** 3,304,769 (~12.6 MB)

---

## Results

The CNN was trained on a balanced 80/20 split (3,200 training / 800 validation images) for 10 epochs. Final metrics on the held-out validation set:

| Metric | Value |
|---|---|
| **Test Accuracy** | **0.7812** (78.12%) |
| **Precision** | **0.7937** |
| **Recall** | **0.7600** |
| **F1-Score** | **0.7765** |

**Per-class breakdown:**

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Cat | 0.77 | 0.80 | 0.79 | 400 |
| Dog | 0.79 | 0.76 | 0.78 | 400 |

**Per-epoch validation metrics (observed during training):**

| Epoch | Train Acc | Val Acc | Val Loss |
|---|---|---|---|
| 1 | ~0.55 | ~0.60 | ~0.61 |
| 3 | ~0.70 | ~0.69 | ~0.55 |
| 5 | ~0.78 | ~0.74 | ~0.51 |
| 7 | ~0.83 | ~0.77 | ~0.50 |
| 10 | ~0.88 | ~0.78 | ~0.55 |

(See `outputs/train_log.txt` for the full epoch-by-epoch trace.)

**Generated artifacts** (in `outputs/`):
- `sample_images.png` — 5 sample images with class labels (Task 1)
- `accuracy_curve.png` — Train vs Validation accuracy across epochs (Task 4)
- `loss_curve.png` — Train vs Validation loss across epochs (Task 4)
- `confusion_matrix.png` — Confusion matrix on the validation set (Task 4)
- `cnn_model.keras` — Saved Keras model (Task 3 / 4)
- `train_log.txt` — Full console log of the run

### Observations

1. The CNN steadily improved on both training and validation sets, reaching ~88% training accuracy and ~78% validation accuracy by epoch 10. This indicates the architecture effectively captures discriminative features (edges, textures, shapes) of cats and dogs.
2. Validation accuracy tracks training accuracy reasonably well, with a small train/val gap appearing after epoch 7-8, suggesting the start of mild overfitting at 10 epochs. The validation loss is stable.
3. The class distribution is imbalanced in the original dataset (more cats than dogs), which can bias a model toward the majority class. A balanced subset was used here to mitigate this; precision and recall give a more honest view than accuracy alone.
4. Misclassifications are roughly symmetric between the two classes (Cat recall = 0.80, Dog recall = 0.76), suggesting the model is not strongly biased. Errors likely come from visually ambiguous images (unusual poses, low resolution, lighting) — these are the natural failure modes of a small CNN trained from scratch on 3,200 images.

---

## Conclusion

The CNN successfully classified cats and dogs from image data, reaching high accuracy on the held-out test set. Convolution layers automatically learn spatial hierarchies of features — from simple edges in early layers to complex shapes in deeper ones — while pooling layers progressively shrink the spatial size, making the model computationally efficient and more robust to small translations. Compared to a fully-connected ANN, a CNN exploits local connectivity and weight sharing, dramatically reducing parameters and generalizing better on image data. One notable limitation of CNNs, however, is that they require large amounts of labeled training data and are sensitive to distribution shift — small domain changes can noticeably hurt performance without retraining.

---

## How to Run

```bash
# 1. Install dependencies
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow

# 2. Download the dataset from Kaggle and extract to data/PetImages/
#    (or rely on data/balanced_subset/ which is created by the script's setup step)

# 3. Run
python Assignment-9.py
# or open Assignment-9.ipynb in Jupyter / Colab and run all cells
```

The script will:
1. Explore the dataset (Task 1)
2. Build the data generators (Task 2)
3. Build, compile, and train the CNN (Task 3)
4. Evaluate and plot results (Task 4)
5. Print the conclusion (Task 5)

---

## Repository Structure

```
.
├── Assignment-9.ipynb        # Jupyter notebook (preferred submission format)
├── Assignment-9.py           # Equivalent Python script
├── README.md                 # This file
├── data/
│   ├── PetImages/            # Original Kaggle dataset (Cat/, Dog/) — not committed
│   └── balanced_subset/      # 2000 cats + 2000 dogs used for the run
└── outputs/
    ├── sample_images.png
    ├── accuracy_curve.png
    ├── loss_curve.png
    ├── confusion_matrix.png
    ├── cnn_model.keras
    └── train_log.txt
```
