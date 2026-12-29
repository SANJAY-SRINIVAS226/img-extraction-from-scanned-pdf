"""Faster figure extraction: CPU workers render, the GPU detects in batches.

Run: python fast_extract.py input_pdfs output --workers 8 --batch 16
Several machines: add --shard 0 --of 3 (1 and 2 on the others).
Finished PDFs are skipped on rerun.
"""
import argparse
import csv
from pathlib import Path

import pymupdf
import torch
from PIL import Image
from doclayout_yolo import YOLOv10
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

WANTED = {"figure"}  # add "table" if needed
LOW, HIGH = 100, 200  # dpi for detection, dpi for saved crops


def render(page, dpi):
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


class Pages(IterableDataset):
    def __init__(self, jobs):
        self.jobs = jobs  # list of (pdf, out_dir)

    def __iter__(self):
        info = get_worker_info()
        start, step = (info.id, info.num_workers) if info else (0, 1)
        for pdf, out_dir in self.jobs[start::step]:
            if (out_dir / "done").exists():
                continue
            try:
                with pymupdf.open(pdf) as doc:
                    for i in range(len(doc)):
                        yield str(pdf), str(out_dir), i, len(doc), render(doc[i], LOW)
            except Exception as e:
                print("FAILED", pdf, e, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    args = ap.parse_args()

    gpu = torch.cuda.is_available()
    model = YOLOv10(hf_hub_download(
        "juliozhao/DocLayout-YOLO-DocStructBench",
        "doclayout_yolo_docstructbench_imgsz1024.pt"))

    pdfs = sorted(p for p in args.input.rglob("*") if p.suffix.lower() == ".pdf")
    jobs = [(p, args.output / p.relative_to(args.input).with_suffix(""))
            for p in pdfs[args.shard::args.of]]
    loader = DataLoader(Pages(jobs), batch_size=args.batch,
                        num_workers=args.workers, collate_fn=list)

    seen, rows = {}, {}
    for batch in loader:
        results = model.predict([b[4] for b in batch], imgsz=1024, conf=args.conf,
                                device=0 if gpu else "cpu", half=gpu, verbose=False)
        for (pdf, out, i, total, _), res in zip(batch, results):
            out_dir = Path(out)
            out_dir.mkdir(parents=True, exist_ok=True)
            hits = [(box, conf) for box, cls, conf in zip(
                        res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                        res.boxes.conf.tolist())
                    if model.names[int(cls)] in WANTED]
            if hits:  # re-render sharply only when something was found
                with pymupdf.open(pdf) as doc:
                    img = render(doc[i], HIGH)
                for n, (box, conf) in enumerate(hits, 1):
                    x1, y1, x2, y2 = (v * HIGH / LOW for v in box)
                    name = f"page{i + 1:04d}_fig{n}.png"
                    img.crop((max(0, int(x1) - 10), max(0, int(y1) - 10),
                              min(img.width, int(x2) + 10),
                              min(img.height, int(y2) + 10))).save(out_dir / name)
                    rows.setdefault(pdf, []).append([i + 1, name, round(conf, 3)])

            seen[pdf] = seen.get(pdf, 0) + 1
            if seen[pdf] == total:  # whole PDF finished
                with open(out_dir / "index.csv", "w", newline="") as f:
                    csv.writer(f).writerows(sorted(rows.pop(pdf, [])))
                (out_dir / "done").touch()
                del seen[pdf]
                print("Done", pdf, flush=True)


if __name__ == "__main__":
    main()
