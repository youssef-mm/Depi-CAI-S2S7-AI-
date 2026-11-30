"""
Train & save the models used by app.py  (Intel Image Classification dataset)
===========================================================================
Run this once if you don't already have saved weights. Every trained model is
saved in ./models and registered in models/models_config.json together with
its validation accuracy (used as its weight in the ensemble).

Example
-------
    python train_models.py --data "C:/data/intel" --models cnn vgg19 inception alexnet --epochs 10

`--data` must contain  seg_train/seg_train/<class>/*.jpg  and
                       seg_test/seg_test/<class>/*.jpg
(the folder layout of the Kaggle "Intel Image Classification" dataset).
"""

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMG_SIZE = 100
MODELS_DIR = Path(__file__).resolve().parent / "models"
CONFIG_FILE = MODELS_DIR / "models_config.json"


def find_split(root, name):
    for cand in (Path(root) / name / name, Path(root) / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find '{name}' inside {root}")


def load_split(folder, limit=None):
    x, y = [], []
    for label, cls in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(folder, cls, "*.jpg")))
        if limit:
            files = files[:limit]
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            img = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            x.append(img)
            y.append(label)
    x = np.asarray(x, dtype="float32") / 255.0      # app.py uses scale = 255
    return x, np.asarray(y)


# --------------------------------------------------------------------------- #
def build(name):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    shape = (IMG_SIZE, IMG_SIZE, 3)
    augment = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
    ], name="augment")

    def transfer(base_cls, prep):
        # Preprocessing is built from standard layers (no Lambda) so the saved
        # .keras file reloads anywhere.  Input is 0..1.
        base = base_cls(include_top=False, weights="imagenet", input_shape=shape)
        base.trainable = False
        inp = layers.Input(shape)
        x = augment(inp)
        if prep == "caffe":   # VGG: BGR input (fed by the app), mean-subtracted 0..255
            x = layers.Rescaling(255.0)(x)
            x = layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1, 1, 1])(x)
        else:                 # "tf" mode: scale to -1..1
            x = layers.Rescaling(2.0, offset=-1.0)(x)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D(name="gap")(x)
        x = layers.BatchNormalization(name="head_bn")(x)
        x = layers.Dropout(0.4, name="head_drop")(x)
        out = layers.Dense(len(CLASSES), activation="softmax", name="head_out")(x)
        return models.Model(inp, out)

    app = tf.keras.applications
    if name == "cnn":
        model = models.Sequential([
            layers.Input(shape), augment,
            layers.Conv2D(32, 3, padding="same", activation="relu"), layers.BatchNormalization(),
            layers.MaxPool2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"), layers.BatchNormalization(),
            layers.MaxPool2D(),
            layers.Conv2D(128, 3, padding="same", activation="relu"), layers.BatchNormalization(),
            layers.MaxPool2D(),
            layers.Conv2D(256, 3, padding="same", activation="relu"), layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dense(len(CLASSES), activation="softmax"),
        ])
    elif name == "alexnet":
        model = models.Sequential([
            layers.Input(shape), augment,
            layers.Conv2D(96, 11, strides=4, padding="same", activation="relu"),
            layers.BatchNormalization(), layers.MaxPool2D(3, strides=2),
            layers.Conv2D(256, 5, padding="same", activation="relu"),
            layers.BatchNormalization(), layers.MaxPool2D(3, strides=2),
            layers.Conv2D(384, 3, padding="same", activation="relu"),
            layers.Conv2D(384, 3, padding="same", activation="relu"),
            layers.Conv2D(256, 3, padding="same", activation="relu"),
            layers.MaxPool2D(3, strides=2),
            layers.Flatten(),
            layers.Dense(1024, activation="relu"), layers.Dropout(0.5),
            layers.Dense(1024, activation="relu"), layers.Dropout(0.5),
            layers.Dense(len(CLASSES), activation="softmax"),
        ])
    elif name == "vgg19":
        model = transfer(app.VGG19, "caffe")
    elif name == "inception":
        model = transfer(app.InceptionV3, "tf")
    elif name == "resnet":
        model = transfer(app.ResNet152V2, "tf")
    else:
        raise ValueError(name)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


TRANSFER = {"vgg19", "inception", "resnet"}


def train_head_fast(model, xtr, ytr, xte, yte, batch, epochs):
    """Frozen-base transfer learning, CPU friendly: run the pretrained base once
    to get features, train only the small head on them, then copy the head
    weights back into the full model (so the saved file is a normal model)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    feat = tf.keras.Model(model.input, model.get_layer("gap").output)
    print("extracting features ...")
    ftr = feat.predict(xtr, batch_size=batch, verbose=2)
    fte = feat.predict(xte, batch_size=batch, verbose=2)
    head = models.Sequential([
        layers.Input((ftr.shape[1],)),
        layers.BatchNormalization(), layers.Dropout(0.4),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(ftr, ytr, validation_data=(fte, yte), epochs=epochs, batch_size=128,
             verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(
                 monitor="val_accuracy", patience=6, restore_best_weights=True)])
    for name, layer in zip(["head_bn", "head_drop", "head_out"], head.layers):
        model.get_layer(name).set_weights(layer.get_weights())
    return float(head.evaluate(fte, yte, verbose=0)[1]), np.argmax(head.predict(fte, verbose=0), 1)


META = {  # key -> (display name, file name)
    "cnn": ("Custom CNN", "custom_cnn.keras"),
    "alexnet": ("AlexNet", "alexnet.keras"),
    "vgg19": ("VGG-19", "vgg19.keras"),
    "inception": ("Inception-V3", "inception_v3.keras"),
    "resnet": ("ResNet152V2", "resnet152v2.keras"),
}


def update_config(name, file, acc, color="rgb"):
    cfg = {"classes": CLASSES, "models": []}
    if CONFIG_FILE.exists():
        cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    cfg["models"] = [m for m in cfg.get("models", []) if m["file"] != file]
    cfg["models"].append({"name": name, "file": file, "input_size": [IMG_SIZE, IMG_SIZE],
                          "color": color, "scale": 255.0, "weight": round(acc, 4)})
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset root folder")
    ap.add_argument("--models", nargs="+", default=["cnn", "vgg19", "inception"],
                    choices=list(META))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--head-epochs", type=int, default=40,
                    help="epochs for the head of pretrained models (fast mode)")
    ap.add_argument("--finetune", action="store_true",
                    help="train pretrained models end-to-end with augmentation (slow on CPU)")
    ap.add_argument("--limit", type=int, default=None,
                    help="max images per class (quick experiments)")
    args = ap.parse_args()

    import tensorflow as tf
    MODELS_DIR.mkdir(exist_ok=True)
    print("Loading data ...")
    x_train, y_train = load_split(find_split(args.data, "seg_train"), args.limit)
    x_test, y_test = load_split(find_split(args.data, "seg_test"), args.limit)
    print(f"train {x_train.shape}  test {x_test.shape}")

    for key in args.models:
        display, file = META[key]
        print(f"\n===== Training {display} =====")
        model = build(key)
        path = MODELS_DIR / file
        color = "bgr" if key == "vgg19" else "rgb"     # VGG weights expect BGR
        xtr, xte = (x_train[..., ::-1], x_test[..., ::-1]) if color == "bgr" else (x_train, x_test)
        if key in TRANSFER and not args.finetune:
            acc, head_pred = train_head_fast(model, xtr, y_train, xte, y_test,
                                             args.batch, args.head_epochs)
            model.save(path)
            # sanity check: the full saved model must agree with the head
            chk = tf.keras.models.load_model(str(path), compile=False)
            idx = np.random.default_rng(0).choice(len(xte), min(300, len(xte)), replace=False)
            full_pred = np.argmax(chk.predict(xte[idx], verbose=0), 1)
            print(f"saved model agrees with trained head on "
                  f"{np.mean(full_pred == head_pred[idx]) * 100:.1f}% of {len(idx)} test images")
        else:
            model.fit(xtr, y_train, validation_data=(xte, y_test),
                      epochs=args.epochs, batch_size=args.batch, verbose=2,
                      callbacks=[tf.keras.callbacks.ModelCheckpoint(
                          str(path), monitor="val_accuracy", save_best_only=True, verbose=1),
                          tf.keras.callbacks.EarlyStopping(
                          monitor="val_accuracy", patience=4, restore_best_weights=True)])
            _, acc = model.evaluate(xte, y_test, verbose=0)
        update_config(display, file, float(acc), color)
        print(f"{display}: val accuracy = {acc:.4f}  -> saved {path.name}")


if __name__ == "__main__":
    main()
