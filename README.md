# PDF Figure Extractor

Detects figures, charts and diagrams in scanned PDFs and saves each one as a cropped PNG, with an `index.csv` per PDF.

## Setup
    pip install -r requirements.txt       
     #  for gpu acceleration : requirements-gpu.txt

## Usage
    python extract_figures.py input_pdfs output
    python fast_extract.py input_pdfs output --workers 6 --batch 16

`fast_extract.py` renders pages in parallel and runs detection in batches.
Both scripts can resume after stopping and split work with `--shard` and `--of`.

## Model
DocLayout-YOLO (DocStructBench), downloaded from Hugging Face on first run.
Check its license terms before commercial use.

## Example 
<img src="output/PublicWaterMassmailing/page0006_fig5.png." alt="Sample extracted figure" width="500"/>
<img src="output/PublicWaterMassmailing/page0006_fig7.png." alt="Sample extracted figure" width="500"/>
