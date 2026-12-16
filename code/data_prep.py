"""
Derived data for Phase 2 (from the existing FashionLetters36 only - no new source data).

  python data_prep.py check      counts, image size, background level of FL36
  python data_prep.py fl36c      FL36-C: every image with one fixed corruption (Gaussian blur 5x5 s1.2, contrast x0.55
                                 + 64 offset, Gaussian noise s=15/255, JPEG q60), per-image seed 777 + index.
                                 Annotations / ImageSets are symlinks to FL36 (same boxes).
  python data_prep.py semseg     FL36_SemSeg: SegmentationClass/<id>.png (0 = background, class + 1 inside each GT
                                 box where |gray - background| > 40). JPEGImages / ImageSets are symlinks.
  python data_prep.py toy <dir>  tiny synthetic VOC-layout set with the FL36 class names (smoke tests only)
"""

import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import p2common as P

FL36_CLASSES = ("tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle_boot",
                *[chr(ord("A") + i) for i in range(26)])


def ids(root, split):
    return [x for x in (Path(root) / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if x]


def link(src, dst):
    dst = Path(dst)
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(Path(src).resolve())


def check():
    r = P.FL36
    tv, te = ids(r, "trainval"), ids(r, "test")
    img = cv2.imread(str(r / "JPEGImages" / f"{tv[0]}.jpg"))
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    print(f"FL36 {r.resolve()}  trainval {len(tv)}  test {len(te)}  image {img.shape}  "
          f"border median {np.median(border):.0f}")
    ok = len(tv) == 4096 and len(te) == 1024
    print("CHECK", "OK" if ok else "UNEXPECTED COUNTS")


def _corrupt(args):
    i, src, dst = args
    if Path(dst).exists():
        return 0
    rng = np.random.RandomState(777 + i)
    x = cv2.imread(src).astype(np.float32)
    x = cv2.GaussianBlur(x, (5, 5), 1.2)
    x = x * 0.55 + 64.0
    x = x + rng.normal(0, 15.0, x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    cv2.imwrite(dst, x, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return 1


def fl36c():
    src, dst = P.FL36, P.FL36C
    (dst / "JPEGImages").mkdir(parents=True, exist_ok=True)
    link(src / "Annotations", dst / "Annotations")
    link(src / "ImageSets", dst / "ImageSets")
    all_ids = ids(src, "trainval") + ids(src, "test")
    jobs = [(k, str(src / "JPEGImages" / f"{i}.jpg"), str(dst / "JPEGImages" / f"{i}.jpg")) for k, i in enumerate(all_ids)]
    with Pool(4) as pool:
        made = sum(pool.imap_unordered(_corrupt, jobs, chunksize=32))
    n = len(list((dst / "JPEGImages").glob("*.jpg")))
    print(f"FL36C {dst}  new {made}  total {n}/{len(all_ids)}")
    print("FL36C", "OK" if n == len(all_ids) else "INCOMPLETE")


def _mask(args):
    i, img_p, xml_p, out_p = args
    if Path(out_p).exists():
        return None
    g = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE).astype(np.int16)
    bg = int(np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])))
    m = np.zeros(g.shape, np.uint8)
    cls = {n.lower(): k for k, n in enumerate(FL36_CLASSES)}
    for obj in ET.parse(xml_p).getroot().iter("object"):
        c = cls.get(obj.find("name").text.strip().lower())
        if c is None:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = [int(float(bb.find(k).text)) - 1 for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, y1 = max(x1, 0), max(y1, 0)
        roi = np.abs(g[y1:y2 + 1, x1:x2 + 1] - bg) > 40
        sub = m[y1:y2 + 1, x1:x2 + 1]
        sub[roi] = c + 1
    cv2.imwrite(out_p, m)
    return float((m > 0).mean())


def semseg():
    src, dst = P.FL36, P.FL36_SEMSEG
    (dst / "SegmentationClass").mkdir(parents=True, exist_ok=True)
    link(src / "JPEGImages", dst / "JPEGImages")
    link(src / "ImageSets", dst / "ImageSets")
    all_ids = ids(src, "trainval") + ids(src, "test")
    jobs = [(k, str(src / "JPEGImages" / f"{i}.jpg"), str(src / "Annotations" / f"{i}.xml"),
             str(dst / "SegmentationClass" / f"{i}.png")) for k, i in enumerate(all_ids)]
    with Pool(4) as pool:
        fg = [f for f in pool.imap_unordered(_mask, jobs, chunksize=32) if f is not None]
    n = len(list((dst / "SegmentationClass").glob("*.png")))
    if fg:
        print(f"foreground pixel fraction mean {np.mean(fg):.3f}")
    print(f"FL36_SemSeg {dst}  masks {n}/{len(all_ids)}")
    print("SEMSEG", "OK" if n == len(all_ids) else "INCOMPLETE")


def toy(out, n_train=24, n_test=8, size=160):
    out = Path(out)
    for d in ("JPEGImages", "Annotations", "ImageSets/Main"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    names = []
    for k in range(n_train + n_test):
        img = np.zeros((size, size, 3), np.uint8)
        objs = []
        for _ in range(rng.randint(2, 5)):
            c = rng.randint(0, 36)
            w = h = rng.randint(20, 40)
            x, y = rng.randint(0, size - w), rng.randint(0, size - h)
            val = 60 + int(c * 5)
            cv2.rectangle(img, (x, y), (x + w, y + h), (val, 255 - val, 128), -1)
            cv2.putText(img, str(c % 10), (x + 4, y + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            objs.append((FL36_CLASSES[c], x + 1, y + 1, x + w + 1, y + h + 1))
        name = f"{k:06d}"
        names.append(name)
        cv2.imwrite(str(out / "JPEGImages" / f"{name}.jpg"), img)
        xml = "<annotation><size><width>%d</width><height>%d</height><depth>3</depth></size>" % (size, size)
        for o in objs:
            xml += ("<object><name>%s</name><difficult>0</difficult><bndbox><xmin>%d</xmin><ymin>%d</ymin>"
                    "<xmax>%d</xmax><ymax>%d</ymax></bndbox></object>" % o)
        (out / "Annotations" / f"{name}.xml").write_text(xml + "</annotation>")
    (out / "ImageSets/Main/trainval.txt").write_text("\n".join(names[:n_train]) + "\n")
    (out / "ImageSets/Main/test.txt").write_text("\n".join(names[n_train:]) + "\n")
    print("toy", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "fl36c": fl36c, "semseg": semseg}.get(cmd, lambda: toy(sys.argv[2]))()
