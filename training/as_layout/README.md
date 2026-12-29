# Fine-tuning the American Stories layout model

Step 1 is here: `onnx_to_pt.py` turns the published ONNX file back into a YOLOv8m checkpoint that Ultralytics can
train. The rest is a plan.

```bash
pip install ultralytics onnx
python onnx_to_pt.py layout_model_new.onnx as_layout.pt --calibrate pages/*.jpg     # 30+ varied pages
python selftest.py                                                                  # no data needed, CPU
```

Checked on the published `layout_model_new.onnx`, calibrated on this repository's three sample pages: boxes within
0.002 px and scores within 0.00001 of the ONNX file. In training mode, on a page left out of calibration, its loss
against its own boxes is 2.2 (1.1 in eval mode). Without calibration it is 8.0: training would start from a damaged
model. No fine-tuning has been run yet.

The ONNX file's own metadata says Ultralytics, AGPL-3.0. Settle the licence of any fine-tuned weights before
publishing them.

## Plan

**Don't train on the harness's boxes as they are.** The `newsprint-2026` scheme keeps American Stories' boxes as
detected, so they would mostly teach the model to repeat itself. Labels help where they come from something better
than the model being trained.

**Labels: correct the boxes with evidence the model never saw.** For Chronicling America pages that is LoC's word
positions, GLM-OCR's text, and a second detector:

- a box edge that cuts words moves out to hold them
- a block of words in no box becomes a box when a second detector also finds one there
- a heading partway down an article box splits it
- a box whose read was empty, implausible or in a foreign script is dropped if no words lie in it
- where the evidence disagrees, leave the page out: YOLO has no ignore regions, so an unlabelled block is taught as
  background

Take pages where corrections were made, plus clean pages so the model keeps what it knows. Split by newspaper title,
and leave out the titles of every evaluation page.

**Test set first.** About 100 pages with hand-corrected boxes, from titles never trained on. Without it there is no way
to tell a better model from one that agrees with our rules.

**Adopt it only if** it beats the current model on the hand-corrected pages, and on the 38 coverage pages lowers
uncovered and clipped words without more words read twice, and doesn't lower type F1 on the 47 Dangerous Press pages.
