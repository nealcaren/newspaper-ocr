"""Checks of the ignore-region loss (python selftest.py; needs python-doctr 1.2.0, no data, CPU)."""
import numpy as np
import torch
from doctr import models

from train_det import with_ignore


def check(arch):
    torch.manual_seed(0)
    m = with_ignore(models.detection.__dict__[arch](pretrained=False, pretrained_backbone=False))
    tgt = [{"words": np.array([[0.1, 0.1, 0.3, 0.2]], np.float32),
            "ignore": np.array([[0.05, 0.05, 0.6, 0.5], [0.7, 0.7, 0.9, 0.9]], np.float32)}]
    out = m.build_target(tgt, (1, 100, 100))
    st, sm = out[0], out[1]
    assert not sm[0, 0, 40, 50] and not sm[0, 0, 80, 80], "ignore-only pixels are out of the loss"
    assert sm[0, 0, 15, 20] and st[0, 0, 15, 20] == 1, "a word inside an ignore region stays a positive"
    assert sm[0, 0, 95, 5], "pixels outside every box are background"
    if len(out) == 4:
        assert not out[3][0, 0, 80, 80], "DBNet's threshold map is masked too"

    # the loss doesn't move when the logits change only inside ignored pixels (away from any word: FAST max-pools
    # its map, so pixels next to a supervised one are left alone).  For FAST this is also the check that ignored
    # text doesn't take OHEM's hard-negative budget: it failed before ignored pixels became masked positives.
    logits = torch.randn(1, 1, 100, 100)
    extra = (torch.randn(1, 1, 100, 100),) if len(out) == 4 else ()
    base = m.compute_loss(logits, *extra, tgt).item()
    ign = torch.zeros(1, 1, 100, 100, dtype=torch.bool)
    ign[..., 75:88, 75:88] = True                             # inside the second ignore box, far from the word
    l2 = logits.clone()
    l2[ign] += 5 * torch.randn(int(ign.sum()))
    extra2 = extra
    if extra:
        t2 = extra[0].clone()
        t2[ign] += 5 * torch.randn(int(ign.sum()))
        extra2 = (t2,)
    assert abs(m.compute_loss(l2, *extra2, tgt).item() - base) < 1e-5, f"{arch}: ignored pixels change the loss"

    # a tile that is all ignore gives a finite loss
    allign = [{"words": np.zeros((0, 4), np.float32), "ignore": np.array([[0, 0, 1, 1]], np.float32)}]
    assert torch.isfinite(m.compute_loss(logits, *extra, allign)), arch


def main():
    for arch in ("db_resnet50", "fast_base", "linknet_resnet34"):
        check(arch)
        print(arch, "ok")


if __name__ == "__main__":
    main()
