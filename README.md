# Grad-CAM Interpretation of Breast Histopathology Images (BreakHis)

Binary classification (benign vs. malignant) of breast histopathology images with a fine-tuned
ResNet18, followed by Grad-CAM explanations, a case-based analysis of errors, and reliability
experiments. The focus is on leakage-safe evaluation and critical interpretation of visual
explanations rather than on accuracy alone.

## Key results

Selected model: ResNet18, learning rate 3e-5, epoch 4 (lowest validation loss). Evaluated once on the untouched test set.

| Metric | Value |
|---|---|
| Accuracy | 0.864 |
| Balanced accuracy | 0.719 |
| Precision (malignant) | 0.890 |
| Recall (malignant) | 0.949 |
| F1 (malignant) | 0.919 |
| Majority-class baseline | 0.814 |
| False negatives / false positives | 10 / 23 |

Test set: 242 images from 11 patients. The model's errors are concentrated in two patients:
14-29960AB accounts for 18 benign images that were all predicted malignant, and 14-10147 accounts
for 7 of the 10 false negatives.

## Dataset

[BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/)
(Spanhol et al., 2016), 40X magnification only.

- 1,995 images from 81 patients (24 benign, 57 malignant)
- Downloaded from Kaggle: [ambarish/breakhis](https://www.kaggle.com/datasets/ambarish/breakhis)

The dataset is not included in this repository. To reproduce:

```bash
kaggle datasets download -d ambarish/breakhis
unzip breakhis.zip -d BreaKHis_v1
```

Expected layout after extraction:

```
BreaKHis_v1/BreaKHis_v1/BreaKHis_v1/histology_slides/breast/
    benign/SOB/<subtype>/<patient_id>/40X/*.png
    malignant/SOB/<subtype>/<patient_id>/40X/*.png
```

Image filenames follow `SOB_<B|M>_<SUBTYPE>-<patient_id>-<magnification>-<sequence>.png`. The
patient ID is parsed from the filename, not from the folder names, so the patient-level split does
not depend on folder layout. Update `DATA_ROOT` in the notebooks if your path differs.

## Method

**Patient-level split (70/15/15).** Patients, not images, are split. Each patient belongs to exactly
one subset, and a leakage check runs before training.

| Subset | Benign patients | Malignant patients | Images |
|---|---|---|---|
| Train | 17 | 40 | 1,368 |
| Validation | 4 | 9 | 385 |
| Test | 3 | 8 | 242 |

**Preprocessing.** Images are resized to 224×224 and normalised with ImageNet statistics.

**Augmentation (training set only).** Horizontal and vertical flips, rotations up to 20°, and mild
colour jitter. Strong augmentations (elastic warps, heavy stain shifts, large crops, CutMix) are
avoided because they can distort the tissue structure the model needs.

**Model.** ResNet18 pretrained on ImageNet, with the final layer replaced for two classes and the
whole network fine-tuned.

**Training.** Adam optimiser, batch size 32, weight decay 1e-4, weighted cross-entropy (inverse
class frequency from the training set), up to 30 epochs, early stopping with patience 5 on
validation loss.

**Model selection.** Two learning rates were compared, selecting by validation loss only:

| Run | Learning rate | Stopped at | Selected epoch | Best validation loss |
|---|---|---|---|---|
| 1 | 1e-4 | 6 | 1 | 0.4396 |
| 2 (selected) | 3e-5 | 9 | 4 | 0.3941 |

Run 1's checkpoint was overwritten by Run 2 because both used the same filename. Its results are
recorded above.

**Grad-CAM.** Computed on `layer4`, the final convolutional block (7×7 feature maps upsampled to
224×224), for the predicted class. Implemented from scratch with PyTorch hooks.

**Reliability experiments.**
- *Flip consistency:* predictions and heatmaps compared before and after a horizontal flip.
- *Occlusion vs. random control:* the top 20% Grad-CAM region is masked and the probability drop
  compared with 30 random regions of the same size.

## Main findings

- **Predictions were stable under flipping** for all six cases. Heatmap similarity varied (Pearson
  correlation from −0.37 to 0.94), so the highlighted regions are not consistently stable.
- **Occlusion supported the heatmap in some cases only.** Masking the Grad-CAM region ranked above
  30 random regions for cases 3 and 6, and had a negligible effect for case 5 (a confident false
  positive whose heatmap looked plausible).
- **Possible shortcut.** For the false negative (case 6), the heatmap focused on pale, sparse
  stroma rather than dense nuclear clusters, and masking that region strongly reduced the benign
  confidence. A brightness or staining shortcut is plausible but has not been tested directly.

These results describe six selected cases and one model. They do not establish that the model
reasons like a pathologist. Grad-CAM shows where the network's activations were strongest, not what
caused the prediction.

## Repository structure

```
01_dataset_preparation.ipynb   Task 1: parsing, patient-level split, augmentation
02_model_development.ipynb     Task 2: training, early stopping, learning curves
03_test_evaluation.ipynb       Task 3: one-time test evaluation, error analysis
04_gradcam.ipynb               Task 4: Grad-CAM, six-case selection
05_reliability.ipynb           Task 6: flip and occlusion experiments
best_resnet18_lr3e-5.pt       Selected model weights
test_results.json              Saved test-set predictions (written by notebook 03)
reliability_results.json       Reliability experiment outputs
learning_curves.png            Training and validation curves
test_confusion_matrix.png      Test-set confusion matrix
explanations/                  Six Grad-CAM figures and case_summary.json
requirements.txt               Python dependencies
```

## Reproducing the results

1. Download and extract BreakHis as described above.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebooks in order: 01, 02, 03, 04, 05.

Notebook 02 trains from scratch on the training set and writes `best_resnet18_lr3e-5.pt` only if you
rename the checkpoint path. Notebook 03 must be run once; it writes `test_results.json`, and later
runs load it rather than re-evaluating. Notebooks 04 and 05 depend on `test_results.json` and
`explanations/case_summary.json`, so run them from the project root.

To reproduce the pretrained model exactly, use the saved weights rather than retraining. Retraining
on CPU or GPU can produce slightly different numbers.

## Reproducibility

- Random seed: **42** for Python, NumPy, and PyTorch.
- Split: patient-level, seeded, verified by an assertion in every notebook.
- Hardware: CPU (training time depends on the machine; use `num_workers=0` on some systems).

## Limitations

- Only one magnification (40X) was used, and the test set contains 11 patients. Patient-level
  variation dominates the results.
- Two patients account for most errors, so the metrics are sensitive to these cases.
- Grad-CAM at 7×7 resolution describes regions, not individual cells or structures.
- The reliability experiments use six cases and a single occlusion setting (20% area, mean-colour
  fill), so the conclusions are limited to these choices.
- The model is for coursework only and is not a diagnostic tool. Images are interpreted as visual
  observations, not medical findings.

## Dependencies

Python 3.10+, PyTorch, torchvision, NumPy, Pillow, Matplotlib, scikit-learn, nbformat.

## Citation

Spanhol, F. A., Oliveira, L. S., Petitjean, C., & Heutte, L. (2016). A dataset for breast cancer
histopathological image classification. *IEEE Transactions on Biomedical Engineering*, 63(7),
1455–1462.
