# Fine-tuning docTR word detection and recognition on newsprint

The training side of the word-detection project, whose plan is `gated/WORDDET_plan.md` in as-reocr. The training
data comes from as-reocr's `gated/worddet_labels.py`. The models these scripts write load straight into word
geometry:

```python
DoctrWords(det_arch="runs/det1/best", reco_arch="runs/reco1/best")   # or hf:user/repo after upload
```

or `--word-geometry doctr --word-det-model runs/det1/best --word-reco-model runs/reco1/best` on the CLI.

## Environment

The scripts are pinned to **python-doctr 1.2.0**, the version in the Longleaf env (torch 2.16, cu132), and refuse
to run on any other version. They use only the pip package: docTR's model zoo, DBNet's own loss, and CTC from the
models. They don't use `references/`, so no git checkout of docTR is needed.

```bash
pip install "python-doctr==1.2.0" torch torchvision pillow numpy
```

## Data

`python worddet_labels.py --materialize OUT --to LOCAL --split train` (and again for `val`) writes:

```
LOCAL/det/images/*.jpg   LOCAL/det/labels.json   {"x.jpg": {"img_dimensions": [w, h],
                                                             "polygons": {"words": [[[x,y] x4], ...],
                                                                          "ignore": [[[x,y] x4], ...]}}}
LOCAL/rec/images/*.jpg   LOCAL/rec/labels.json   {"y.jpg": "word"}   or   {"y.jpg": {"text": "word", "src": ...,
                                                                            "box": [x0,y0,x1,y1]}}
```

- **Detection `ignore`:** ink that is text but has no trusted label. It is taken out of the loss (segmentation and
  threshold maps), except inside a word label, so it is taught as neither background nor text.
- **Recognition `box`:** when present, the image is a context crop and the box is the word. Training pads it by
  0 to `--pad-jitter` px on each side, and validation by `--pad` px. This matches the looser crops docTR's detector
  produces at inference.

## Order: recognition first

About 40–50% of our words are gap-placed. A recognizer that reads newsprint better turns those into anchors
directly, and its labels (GLM's text) don't depend on docTR at all.

```bash
python train_reco.py --train $DATA/train/rec --val $DATA/val/rec --out runs/reco1 --amp
python train_det.py  --train $DATA/train/det --val $DATA/val/det --out runs/det1  --amp
```

- **`train_reco.py`:**
  - Starts from pretrained `crnn_vgg16_bn`.
  - Extends the vocab with the newsprint characters GLM writes and docTR lacks (`½ ¼ ¾ ⅓ ⅔ ⅛ § ¶ — – ſ æ œ Æ Œ`, plus `† ‡`, `ä ö Ä Ö ß` for the German papers, the curly quotes `“ ” „ ‘ ’`, and `á í ó ú ñ Á Í Ó Ú Ñ ¿ ¡` for the Spanish ones;
    `--extra-chars`). The output rows of characters already in the vocab keep their pretrained weights, including
    the CTC blank.
  - Drops a word with a character outside the vocab and reports the most common such characters.
  - Picks the best epoch by validation CER (against GLM's text, which has about 1% word error, so this is a
    bound, not truth).
- **`train_det.py`** (`--arch db_resnet50`, `fast_base` or `linknet_resnet34`):
  - Starts from pretrained `db_resnet50`.
  - Uses tiles at their own scale, padded white to 1024 as `DoctrWords` does at inference. Scale jitter is ±15%,
    and a word cut below 60% by the crop window becomes ignore.
  - Freezes the backbone for the first epoch, then trains everything with one-cycle AdamW at a peak LR of 1e-4.
  - Picks the best epoch by F1 at IoU 0.5 against the labels. Predictions centred in an ignore region aren't
    scored.

For a baseline on the same validation tiles, score the starting weights without training:
`python train_det.py --eval-only --arch fast_base --val $DATA/val/det`. Use `--init runs/x/best` to score or
continue from an earlier run. `--bin-thresh`, `--box-thresh` and `--unclip-ratio` set the validation
post-processing, so it can match the E15 arm. Evaluation also reports the box convention: `left_px`,
`top_px`, `right_px` and `bottom_px` give the median distance, in tile pixels, of each predicted edge outside its
matched label's (negative means inside). These settings are recorded in `training.json`, not in the saved
model: pass them to `DoctrWords(det_params=...)`.

To score a recognizer, use `python train_reco.py --eval-only --val $DATA/test/rec`, adding
`--init hf:NealCaren/doctr-crnn-chronam-1865-1870` or a run's `best/` to score that model instead of pretrained
docTR. Every labelled crop is scored, whatever the model's vocab or the word's length, so any two models are compared
on the same set. Training's validation, by contrast, skips the words a model can't learn. The output gives the
character error rate and exact-word share overall and by the crop's `src` (anchor, misread, short).

Both scripts use newsprint augmentation (`common.newsprint`): contrast and gamma (faded or heavy inking),
bleed-through, paper cast, grain, blur and JPEG artefacts. There is no geometric augmentation beyond the scale
jitter: pages are deskewed and boxes are axis-aligned.

Each run writes `best/` and `last/` in docTR's Hub format (`config.json` + `pytorch_model.bin`, vocab included),
with `training.json` holding the arguments and the per-epoch log.

## Longleaf

Use one GPU on `l40-gpu`. Don't take the production OCR workers' GPUs. Copy the materialized data to node-local
disk first, so the data loader isn't reading many small JPEGs over the network.

```bash
#!/bin/bash
#SBATCH --partition=l40-gpu --qos=gpu_access --gres=gpu:1
#SBATCH --cpus-per-task=12 --mem=48G --time=12:00:00
#SBATCH --output=%x-%j.log
source /usr/share/lmod/lmod/init/bash; module load anaconda/2024.02
conda activate $ENV; export PYTHONNOUSERSITE=1 DOCTR_CACHE_DIR=/work/users/n/c/ncaren/nocr-test/doctr-cache
cp -r $DATA $TMPDIR/data
cd $REPO/training/doctr_words
python train_reco.py --train $TMPDIR/data/train/rec --val $TMPDIR/data/val/rec \
    --out $RUNS/reco-$SLURM_JOB_ID --amp --workers 10
```

Compute nodes are offline, so fetch the pretrained weights once on the login node, into `/work` rather than
the home directory (its quota is nearly full):

```bash
export DOCTR_CACHE_DIR=/work/users/n/c/ncaren/nocr-test/doctr-cache     # set in the job too
python -c "from doctr import models; models.detection.db_resnet50(pretrained=True); \
           models.recognition.crnn_vgg16_bn(pretrained=True)"
```

## Smoke test

`selftest.py` checks the ignore-region loss:
- Ignore-only pixels are out of the loss, and a word inside an ignore region stays a positive.
- Changing the logits inside ignored pixels leaves the loss unchanged.
- An all-ignore tile gives a finite loss.

```bash
python selftest.py
python smoke_data.py synth
python train_det.py  --train synth/train/det --val synth/val/det --out runs/det --size 512 --epochs 2 --batch 2 --workers 0
python train_reco.py --train synth/train/rec --val synth/val/rec --out runs/reco --epochs 2 --batch 8 --workers 0
```

This takes a few seconds on a laptop CPU. It writes `runs/*/best`, which `DoctrWords` loads.
