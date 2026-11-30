# AMT - Computer Vision App

A PyQt5 desktop app for the 6-class scene classifier
(buildings · forest · glacier · mountain · sea · street).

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

## Run
```powershell
pip install -r requirements.txt
python app.py
```

## Models
Put your saved weights (`.h5` / `.keras`) in `models/` and describe them in
`models/models_config.json`:

| key | meaning |
|---|---|
| `input_size` | `[width, height]` the model was trained on (notebook used 100×100) |
| `color` | `rgb` if trained with `plt.imread` / RGB, `bgr` if with `cv2.imread` |
| `scale` | `255.0` if pixels were divided by 255, `1.0` if raw 0..255 (notebook's custom CNN) |
| `weight` | ensemble weight – use the model's validation accuracy |

Entries whose file is missing are ignored; extra model files in the folder are
picked up automatically with defaults (RGB, /255, input size read from the model).

Don't have weights yet? Train them (Kaggle "Intel Image Classification" layout):
```powershell
python train_models.py --data "C:\path\to\intel" --models cnn alexnet vgg19 inception --epochs 10
```
This saves each model to `models/` and writes its validation accuracy into the config
so the ensemble trusts better models more.

## Ensemble (advanced challenge)
`p_ensemble = Σ wᵢ · pᵢ / Σ wᵢ` (weighted average of softmax outputs).
The final class is `argmax(p_ensemble)`; the app also shows how many models agree.
Models with a different number of outputs are skipped automatically.
