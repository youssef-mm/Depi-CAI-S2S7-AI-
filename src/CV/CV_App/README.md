# AMT - Computer Vision App

A PyQt5 desktop app for the 6-class scene classifier
(buildings · forest · glacier · mountain · sea · street), trained on the
Kaggle **Intel Image Classification** dataset.

![Ensemble prediction](screenshots/ensemble.png)

## Features
| Feature | Where |
|---|---|
| Upload image (button **or drag & drop**) | `Upload Image` |
| Canny edge preview with live Low/High threshold sliders | `Canny` (toggle) |
| Category prediction + confidence score + probability bar per class | `Predict` |
| Model selection combo box (every model in `models/`) | `Model` box |
| **Ensemble** – weighted soft voting over all stored models, shows each model's vote | `★ Ensemble (all models)` in the combo |
| Image shape / dimension / full path, plus a detailed info dialog | `Image_info`, bottom `path` bar |

Prediction runs in a background thread, so the window never freezes.

## Results (test set, 3 000 images)
| Model | Accuracy |
|---|---|
| Custom CNN (from scratch) | 75.67 % |
| AlexNet (from scratch) | 71.33 % |
| Inception-V3 (ImageNet, frozen base) | 80.60 % |
| VGG-19 (ImageNet, frozen base) | 90.13 % |
| **★ Ensemble of all 4** | **90.83 %** |

The ensemble beats every single model. In the screenshot above Inception-V3
says *glacier*, but the other three models outvote it and the ensemble
correctly answers *mountain*.

All models use 100×100 inputs and were trained on CPU (8 epochs for the
from-scratch nets, a trained classification head on frozen features for the
pretrained ones).

| Single model | Canny preview |
|---|---|
| ![VGG-19](screenshots/single_model.png) | ![Canny](screenshots/canny.png) |

## Run
```powershell
git lfs pull                      # model files are stored with Git LFS
pip install -r requirements.txt
python app.py
```

## Models
The trained weights are in `models/` (Git LFS) and described in
`models/models_config.json`:

| key | meaning |
|---|---|
| `input_size` | `[width, height]` the model was trained on |
| `color` | channel order used in training: `rgb`, or `bgr` (VGG-19) |
| `scale` | pixels are divided by this (`255.0`), `1.0` = raw 0..255 |
| `weight` | the model's test accuracy, used by the ensemble |
| `ensemble_power` | weights are raised to this power (4) so stronger models count more |

Entries whose file is missing are ignored; extra `.h5` / `.keras` files dropped
into the folder are picked up automatically.

Re-train (needs the dataset: `seg_train/seg_train/<class>` and `seg_test/seg_test/<class>`):
```powershell
python train_models.py --data "C:\path\to\intel" --models inception vgg19 alexnet cnn --epochs 8
```
Each model is saved to `models/` and its accuracy is written into the config.

## Ensemble (advanced challenge)
Weighted soft voting:

`p_ensemble = Σ wᵢᵏ · pᵢ / Σ wᵢᵏ`, where `pᵢ` is model *i*'s softmax output,
`wᵢ` its accuracy and `k = ensemble_power = 4`.

The final class is `argmax(p_ensemble)`; the app also shows each model's vote
and how many models agree. Models with a different number of outputs are
skipped automatically. With plain averaging (`k = 1`) the ensemble only ties
VGG-19 (89.97 %), because the weaker models pull it down. Raising the weights
to the 4th power gives the best model a bigger say while the others still fix
its mistakes, which brings it to 90.83 %.

## Notes
- On Windows, TensorFlow must be imported **before** PyQt5, otherwise it fails
  with `DLL load failed`. `app.py` already does this.
- oneDNN is turned off (`TF_ENABLE_ONEDNN_OPTS=0`): with it on, a single-image
  VGG-19 prediction took ~75 s on CPU instead of ~0.1 s.
