"""Checks of the ignore-region loss (python selftest.py; needs python-doctr 1.2.0, no data, CPU)."""
import numpy as np
import torch
from doctr import models

from train_det import with_ignore


def main():
    torch.manual_seed(0)
    m = with_ignore(models.detection.db_resnet50(pretrained=False, pretrained_backbone=False))
    tgt = [{"words": np.array([[0.1, 0.1, 0.3, 0.2]], np.float32),
            "ignore": np.array([[0.05, 0.05, 0.6, 0.5], [0.7, 0.7, 0.9, 0.9]], np.float32)}]
    st, sm, tt, tm = m.build_target(tgt, (1, 100, 100))
    assert not sm[0, 0, 40, 50] and not tm[0, 0, 80, 80], "ignore-only pixels are out of the loss"
    assert sm[0, 0, 15, 20] and st[0, 0, 15, 20] == 1, "a word inside an ignore region stays a positive"
    assert sm[0, 0, 95, 5], "pixels outside every box are background"

    # the loss doesn't move when the logits change only inside ignored pixels
    logits, thresh = torch.randn(1, 1, 100, 100), torch.randn(1, 1, 100, 100)
    base = m.compute_loss(logits, thresh, tgt).item()
    ign = torch.from_numpy(~sm & ~st.astype(bool))
    l2, t2 = logits.clone(), thresh.clone()
    l2[ign] += 5 * torch.randn(int(ign.sum()))
    t2[ign & ~torch.from_numpy(tm)] += 5 * torch.randn(int((ign & ~torch.from_numpy(tm)).sum()))
    assert abs(m.compute_loss(l2, t2, tgt).item() - base) < 1e-5, "ignored pixels change the loss"

    # a tile that is all ignore gives a finite loss
    allign = [{"words": np.zeros((0, 4), np.float32), "ignore": np.array([[0, 0, 1, 1]], np.float32)}]
    assert torch.isfinite(m.compute_loss(logits, thresh, allign))
    print("ok")


if __name__ == "__main__":
    main()
