# Drone Video Segmentation

[한국어 README](README.ko.md)

Pixel-level segmentation of small UAVs in sky footage with a U-Net, trained on cropped
aerial frames and applied to full drone videos.

![input frame, zoomed input, mask and overlay for three test frames](docs/example.png)

*Left to right: the input frame (yellow box marks the drone), and a zoom on the drone showing the
frame, its mask, and the mask overlaid in red. The drone covers only a few hundred pixels out of
512 × 512.*

### Video results

The model was run over three clips; the rendered masks are in the repo and can be played on
GitHub by opening the file:

- [`segmentation_drone_video1.mp4`](segmentation_drone_video1.mp4)
- [`segmentation_drone_video2.mp4`](segmentation_drone_video2.mp4)
- [`segmentation_drone_video3.mp4`](segmentation_drone_video3.mp4)

(The source clips in `drone_video/` are licensed stock footage, so they carry a watermark.)

## What's in this repo

| Path | Description |
| --- | --- |
| `21013343_이상기.ipynb` | Main notebook: dataset, U-Net model, training loop, evaluation, and video inference |
| `크롭.ipynb` | Preprocessing: center-crops raw frames and saves them with a `c_` prefix |
| `image/`, `mask/` | Training set — 600 cropped frames and their binary drone masks |
| `test_image/`, `test_mask/` | Held-out samples for a quick visual check |
| `drone_video/` | Three raw input videos |
| `segmentation_drone_video*.mp4` | Model output rendered back onto those videos |
| `drone_segmentation_model.pth` | Trained U-Net weights (best Dice score checkpoint) |

## Method

- **Model** — U-Net built from `Conv → BatchNorm → ReLU` blocks with dropout in the deeper
  encoder/decoder stages; 3-channel input, 1-channel mask output.
- **Input** — frames resized to 512 × 512 and normalised to mean/std 0.5.
- **Loss / optimiser** — `BCELoss` with Adam (`lr = 1e-3`), batch size 6, 40 epochs.
- **Model selection** — the checkpoint with the best validation **Dice coefficient** is saved.
- **Video inference** — frames are read with OpenCV, segmented one by one, and written back
  out at 512 × 512 with `cv2.VideoWriter`.

## Design notes — why it is built this way

- **U-Net, not a detector.** The goal is a pixel-level mask, and a drone is a thin, hollow
  shape (rotor arms, gaps between props). The encoder–decoder with skip connections keeps the
  high-resolution detail that repeated pooling would otherwise destroy.
- **Crop first, resize second.** A raw 1920 × 1080 frame resized straight to 512 × 512 shrinks
  the drone to a couple of pixels. `크롭.ipynb` center-crops the region the drone flies through
  first, so the object keeps a usable size in the network input.
- **Dice coefficient for model selection.** With ~0.1 % of pixels positive, BCE loss alone is
  happy to predict "background everywhere". Checkpointing on validation Dice means the saved
  model is the one that actually overlaps the drone.
- **BatchNorm + dropout in the deeper blocks.** The training set is 600 frames from a handful of
  clips, so the network overfits easily; regularising the wide layers was the cheapest fix.
- **512 × 512, batch size 6.** Chosen to fit in Colab GPU memory while keeping the input large
  enough for a small target.

### Known limitations

- The model runs **frame by frame** with no temporal term, so predictions flicker between frames.
  Tracking or temporal smoothing would be the natural next step.
- Textured backgrounds (breaking waves, rocks, cloud edges) produce false positives — visible in
  the third result video. More negative samples from those scenes would help.

## Why it is not trivial

A drone occupies only a handful of pixels against a bright, low-texture sky, so the mask is
extremely sparse. Center-cropping keeps the object at a usable scale, and the Dice-based
checkpointing avoids picking a model that simply predicts "background everywhere".

## Running it

The notebooks were written for Google Colab (they mount Google Drive at the top). To run
locally, replace the Drive paths with local folders and install:

```bash
pip install torch torchvision opencv-python pillow numpy tqdm scikit-learn
```

Then run `크롭.ipynb` to build the cropped dataset, and `21013343_이상기.ipynb` to train or to
load `drone_segmentation_model.pth` and run inference.

---

Part of my portfolio: [lsk1233.github.io](https://lsk1233.github.io)
