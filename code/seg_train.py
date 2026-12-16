"""
S-verification of Fast-SCNN and STDC1-Seg on FL36_SemSeg (37 classes = background + FL36 36, 608 px, seed 777).

Train: 30 epochs, batch 8, Adam 1e-3 constant, horizontal flip, CE (+0.4 x auxiliary heads; STDC + detail loss
BCE + Dice on the 1/8 Laplacian boundary of the label). Test: mIoU over 37 classes and over the 36 object classes.
Random level: predicting background everywhere gives mIoU37 = IoU_bg / 37 (about 0.025); pass needs >= 0.10.
"""

import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import p2common as P
from seg_models import build

NC = 37


class SemSeg(Dataset):
    def __init__(self, root, split, train, max_n=None, img=608):
        self.root, self.train, self.img = root, train, img
        self.ids = [x for x in (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if x][:max_n]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = cv2.cvtColor(cv2.imread(str(self.root / "JPEGImages" / f"{self.ids[i]}.jpg")), cv2.COLOR_BGR2RGB)
        y = cv2.imread(str(self.root / "SegmentationClass" / f"{self.ids[i]}.png"), cv2.IMREAD_GRAYSCALE)
        if x.shape[0] != self.img:
            x = cv2.resize(x, (self.img, self.img), interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y, (self.img, self.img), interpolation=cv2.INTER_NEAREST)
        if self.train and np.random.rand() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(np.ascontiguousarray(y)).long()


def detail_gt(y, size):
    lap = torch.tensor([[-1., -1., -1.], [-1., 8., -1.], [-1., -1., -1.]], device=y.device).view(1, 1, 3, 3)
    b = (F.conv2d(y.unsqueeze(1).float(), lap, padding=1).abs() > 0.1).float()
    return F.adaptive_max_pool2d(b, size)


def dice(logit, t):
    p = logit.sigmoid()
    return 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    cm = torch.zeros(NC, NC, dtype=torch.long, device=dev)
    for x, y in loader:
        p = model(x.to(dev)).argmax(1)
        y = y.to(dev)
        k = (y >= 0) & (y < NC)
        cm += torch.bincount(y[k] * NC + p[k], minlength=NC * NC).view(NC, NC)
    iou = cm.diag().float() / (cm.sum(0) + cm.sum(1) - cm.diag()).float().clamp(min=1)
    present = cm.sum(1) > 0
    model.train()
    return float(iou[present].mean()), float(iou[1:][present[1:]].mean()), float(iou[0]), \
        float(cm.diag().sum() / cm.sum().clamp(min=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["fastscnn", "stdc1"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img", type=int, default=608)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(P.SEED)
    np.random.seed(P.SEED)

    def body(job):
        root = P.FL36_SEMSEG
        if not (root / "SegmentationClass").is_dir():
            raise FileNotFoundError(str(root / "SegmentationClass"))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build(a.model, NC).to(dev)
        tr = SemSeg(root, "trainval", True, a.max_train, a.img)
        te = SemSeg(root, "test", False, a.max_test, a.img)
        g = torch.Generator()
        g.manual_seed(P.SEED)
        dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, generator=g,
                        worker_init_fn=lambda w: np.random.seed(P.SEED + w), persistent_workers=a.workers > 0)
        dt = DataLoader(te, a.bs, shuffle=False, num_workers=a.workers)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        job.extra(params=sum(p.numel() for p in model.parameters()), train_images=len(tr), test_images=len(te),
                  note="STDC detail GT single-scale (simplified)" if a.model == "stdc1" else "")
        step, t0 = 0, time.time()
        for ep in range(1, a.epochs + 1):
            tot, n = 0.0, 0
            for x, y in dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                out, aux = model(x)
                ce = F.cross_entropy(out, y, ignore_index=255)
                loss = ce + sum(0.4 * F.cross_entropy(v, y, ignore_index=255) for k, v in aux.items() if k != "detail")
                parts = {"ce": float(ce)}
                if "detail" in aux:
                    t = detail_gt(y, aux["detail"].shape[-2:])
                    dl_ = F.binary_cross_entropy_with_logits(aux["detail"], t) + dice(aux["detail"], t)
                    loss = loss + dl_
                    parts["detail"] = float(dl_)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                job.log_step(step, ep, float(loss), **parts)
                tot, n, step = tot + float(loss), n + 1, step + 1
            print(f"epoch {ep:02d}/{a.epochs} loss {tot / max(n, 1):.4f}  "
                  f"ETA {(time.time() - t0) / ep * (a.epochs - ep) / 60:.0f} min", flush=True)
        miou, miou_fg, iou_bg, acc = evaluate(model, dt, dev)
        torch.save(model.state_dict(), job.dir / "model.pth")
        job.extra(miou36_objects=miou_fg, iou_background=iou_bg, pixel_acc=acc,
                  train_min=round((time.time() - t0) / 60, 1))
        job.finish(miou)

    P.run_guarded(lambda: P.Job(a.name, "SEG", "S-train", "mIoU37_FL36Seg", baseline=0.025,
                                criteria={"loss_drop": 0.8, "metric_min": 0.10}), body)


if __name__ == "__main__":
    main()
