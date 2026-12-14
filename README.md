# Right-Ripe: predict banana/orange ripeness from one photo

CS 441 final project. Everything below runs on a normal laptop CPU (Windows, macOS or Linux).

## Setup (once)

```
conda create -n rightripe python=3.11 -y
conda activate rightripe
pip install -r requirements.txt
```

Pretrained ImageNet weights download automatically from GitHub the first time (`weights/`).

## Reproduce every result

```
python src/prepare_data.py <folder with photos>      # e.g. ..\sortedPhotos
python src/baseline_knn.py --protocol random
python src/baseline_knn.py --protocol session
python src/train_cnn.py --protocol random  --seeds 0 1 2
python src/train_cnn.py --protocol session --seeds 0
python src/analyze.py                                # tables -> results/summary.md, figures -> figures/
python src/gradcam.py                                # figures/fig_gradcam.png
python src/train_cnn.py --final ft_mnv3_aug          # app model -> models/rightripe.pt
```

Photos must be named `<label><Fruit><number>.<ext>`, e.g. `underripeBanana12.jpg`,
`spoiledOrange3.heic`. Labels: underripe, ripe, overripe, spoiled. Fruits: Banana, Orange.
Add new photos to the folder and rerun the commands; nothing else changes.

## Run the app

```
python app/app.py                 # web page: upload or take a photo
python app/app.py my_banana.heic  # command line
```

## Layout

| Path | What |
|---|---|
| `src/prepare_data.py` | label parsing, EXIF rotation, resizing, session + fold assignment -> `data/manifest.csv` |
| `src/baseline_knn.py` | k-NN on colour histograms, nested CV grid search |
| `src/train_cnn.py` | linear probes and fine-tuned MobileNetV3 / EfficientNet-B0, with/without augmentation |
| `src/analyze.py` | metrics, bootstrap CIs, McNemar tests, figures |
| `src/gradcam.py` | Grad-CAM heat maps on held-out photos |
| `app/app.py` | Gradio demo + CLI |
| `results/` | per-image predictions, per-run JSON, `summary.md` |
| `figures/` | report figures |
