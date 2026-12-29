"""Crop figures/charts/diagrams out of scanned PDFs.

Setup:  pip install doclayout-yolo pymupdf pillow huggingface_hub
Run:    python extract_figures.py input_pdfs output
4 parallel workers: add --shard 0 --of 4 (then 1, 2, 3 in other terminals)
"""
import argparse
import csv
from pathlib import Path

import fitz  # PyMuPDF
import torch
from PIL import Image
from doclayout_yolo import YOLOv10
from huggingface_hub import hf_hub_download

WANTED = {"figure"}  # add "table" if tables are needed too


def process(pdf_path, out_dir, model, args, device):
    done_file = out_dir / "progress.txt"
    start = int(done_file.read_text()) if done_file.exists() else 0
    doc = fitz.open(pdf_path)

    for first in range(start, len(doc), args.batch):
        last = min(first + args.batch, len(doc))
        pages = []
        for i in range(first, last):
            pix = doc[i].get_pixmap(dpi=args.dpi, alpha=False)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))

        results = model.predict(pages, imgsz=1024, conf=args.conf,
                                device=device, verbose=False)
        rows = []
        for page_no, img, res in zip(range(first + 1, last + 1), pages, results):
            count = 0
            for box, cls, conf in zip(res.boxes.xyxy.tolist(),
                                      res.boxes.cls.tolist(),
                                      res.boxes.conf.tolist()):
                if model.names[int(cls)] not in WANTED:
                    continue
                pad = 10
                x1, y1, x2, y2 = box
                crop = img.crop((max(0, int(x1) - pad), max(0, int(y1) - pad),
                                 min(img.width, int(x2) + pad),
                                 min(img.height, int(y2) + pad)))
                count += 1
                name = f"page{page_no:04d}_fig{count}.png"
                crop.save(out_dir / name)
                rows.append([page_no, name, round(conf, 3)])

        with open(out_dir / "index.csv", "a", newline="") as f:
            csv.writer(f).writerows(rows)
        done_file.write_text(str(last))  # resume point
    doc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    weights = hf_hub_download(
        "juliozhao/DocLayout-YOLO-DocStructBench",
        "doclayout_yolo_docstructbench_imgsz1024.pt")
    model = YOLOv10(weights)

    pdfs = sorted(p for p in args.input.rglob("*") if p.suffix.lower() == ".pdf")
    for pdf in pdfs[args.shard::args.of]:
        out_dir = args.output / pdf.relative_to(args.input).with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)
        print("Processing", pdf, flush=True)
        try:
            process(pdf, out_dir, model, args, device)
        except Exception as e:
            print("FAILED", pdf, e, flush=True)
            with open(args.output / "failed.txt", "a") as f:
                f.write(f"{pdf}\t{e}\n")


if __name__ == "__main__":
    main()
