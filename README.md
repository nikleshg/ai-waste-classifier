# Sortline: waste classifier

A ResNet50 fine-tuned to sort a photo of waste into cardboard, glass, metal, paper, plastic or trash, with a heatmap showing where it looked. The demo runs entirely in the browser.

![Classifying held-out landfill and TrashNet photos, with heatmaps](docs/demo.gif)

**Live demo:** https://nikleshg.github.io/ai-waste-classifier/

## Results

The model was first trained on TrashNet only and failed on real landfill photos. It now also trains on part of [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste). Both rows below use the same architecture, settings, seed and test photos; only the training data changed. Every number is written by `scripts/make_report.py` to [`reports/metrics.json`](reports/metrics.json).

| Test set | Before: TrashNet only | After: TrashNet + RealWaste |
|---|---|---|
| RealWaste held-out test, 1,240 landfill photos | 45.5% (mean of 3 seeds 50.1%) | **86.2%** (95% CI 84.2 to 88.0; mean of 3 seeds 86.6%) |
| TrashNet held-out test, 379 clean photos | **95.5%** (mean of 3 seeds 94.8%) | 93.4% (mean of 3 seeds 94.1%) |
| Browser model (23.8 MB), RealWaste test | 46.5% | 86.1% |
| Browser model, TrashNet test | 94.7% | 93.1% |

**The gain on landfill photos cost a little on clean ones.** TrashNet accuracy is 2 points lower for the shipped seed and 0.7 points lower on average. The test is small enough that this is within noise (the confidence intervals overlap widely), but it is not an improvement.

**What 86% does and doesn't mean.** The model has now seen photos from the same landfill, camera and sorting surface as the RealWaste test. It says nothing about kitchens, streets or other sites. An earlier version of this page reported 40.3% on all 3,587 RealWaste photos; that model had never seen RealWaste, and those figures use a different photo set from the table above.

![Confusion matrix on the RealWaste held-out test, after](reports/confusion-realwaste.png)

The same test [before the change](reports/confusion-realwaste-before.png), and [TrashNet after it](reports/confusion-trashnet.png).

### How the tests were kept honest

- **TrashNet:** 70 / 15 / 15 train, validation and test, stratified by class, unchanged from the first version. Near-duplicates (ImageNet-feature cosine similarity of at least 0.93) never span two splits.
- **RealWaste:** one fixed 60 / 10 / 30 split (1,987 / 360 / 1,240), saved in [`splits/realwaste.json`](splits/realwaste.json) before any mixed training. It often photographs one object several times in a row, turned between shots, which similarity alone misses. So runs of 20 consecutively numbered photos, plus anything above 0.92 similarity, are kept in one split. On the 1,047 test photos with no training photo above 0.85 similarity, accuracy is 84.7%, so repeat shots are not what produces the result.
- The checkpoint is chosen on validation accuracy (both validation sets together) and each test set is read once per run.
- The shipped model is seed 0, fixed before training, not the best of the runs.
- "Trash" has only 20 TrashNet test photos.

Earlier experiments, all TrashNet only: plain random splits scored 92.9% (no sign that repeat shots inflate the grouped result), and training only the new final layer reached 90.8%.

## Grad-CAM

![Grad-CAM for correct predictions and mistakes](reports/gradcam.png)

The heatmaps are not always reassuring: several correct answers lean on a shadow, an edge or the background next to the object. The bottom rows are mistakes, mostly glass read as plastic and printed cardboard read as paper.

The browser can't run a backward pass, so the exported model uses an identity: with global average pooling and one linear layer, Grad-CAM's channel weights for a class are that class's linear weights. A test checks the two give the same map.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,export]"

python -m http.server -d web                 # the demo, at http://localhost:8000
sh scripts/download_data.sh                  # TrashNet and RealWaste, about 730 MB
python -m wastenet.train --split grouped --seed 0 --realwaste
python -m wastenet.predict photo.jpg --heatmap heatmap.png
pytest
```

To reproduce the whole table: `sh scripts/train_all.sh && python scripts/make_report.py`. The ten runs take about 90 minutes on an Apple M3 Pro. The exact files in each split are in [`splits/`](splits/). Results on other hardware will differ slightly.

## Model and training

- ImageNet-pretrained ResNet50 (torchvision `IMAGENET1K_V2`) with a new six-way layer.
- 3 epochs training that layer alone, then 15 fine-tuning everything with AdamW, cosine decay, label smoothing, and crop, flip, rotation and color augmentation.
- For the browser, weights are stored as per-channel int8 while arithmetic stays in float. Full int8 quantization was tried first and fell to about 72% accuracy, so it was dropped.
- Inference uses ONNX Runtime Web. A test checks the JavaScript preprocessing against torchvision's.

## Limitations

- Six materials only. It will confidently label things that are none of them; below 70% confidence the demo says "probably".
- Not suitable for real sorting decisions, and no substitute for local recycling rules.

## Data

[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT); the demo's example photos come from it. [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) by Single et al. (CC BY 4.0), used for training and testing; the demo's six landfill examples come from its test split. Its food, textile and vegetation classes are skipped.
