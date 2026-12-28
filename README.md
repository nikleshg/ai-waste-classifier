# Sortline: waste classifier

A ResNet50 fine-tuned to sort a photo of waste into cardboard, glass, metal, paper, plastic or trash, with a heatmap showing where it looked. The demo runs entirely in the browser.

![Classifying test photos and viewing the heatmaps](docs/demo.gif)

**Live demo:** https://nikleshg.github.io/ai-waste-classifier/

## Results

Every number here is written by `scripts/make_report.py` to [`reports/metrics.json`](reports/metrics.json).

| Evaluation | Accuracy | Macro F1 |
|---|---|---|
| TrashNet held-out test, 379 photos | **95.5%** (95% CI 92.9 to 97.2) | 0.948 |
| Same test, the 23.8 MB model the browser downloads | 94.7% | 0.938 |
| Mean of 3 splits, near-duplicates kept together | 94.8% ± 1.0 (range 93.7 to 95.5) | 0.942 |
| Mean of 3 plain random splits | 92.9% | 0.909 |
| Baseline: only the new final layer trained | 90.8% | |
| **RealWaste**, 3,587 landfill photos never trained on | **40.3%** | 0.391 |

**The last row matters most for real use.** TrashNet shows one object on a clean, light background. On dirty, crushed items photographed at a landfill, the same model is right less than half the time. 95% describes photos like TrashNet's, not waste in general.

![Confusion matrix on the TrashNet test split](reports/confusion-trashnet.png)

### How the test was kept honest

- 70 / 15 / 15 train, validation and test split, stratified by class. The checkpoint is chosen on validation accuracy and the test split is read once.
- TrashNet has repeat shots of some objects. Images whose ImageNet features have cosine similarity of at least 0.93 are grouped (70 images fall in shared groups), and a group never spans two splits. Plain random splits did not score higher, so there is no sign these repeats inflate the result.
- The shipped model is seed 0, fixed before training, not the best of the runs.
- The test set is small. A difference of one or two points between runs is noise. "Trash" has only 20 test photos.

## Grad-CAM

![Grad-CAM for correct predictions and mistakes](reports/gradcam.png)

The heatmaps are not always reassuring: some correct answers lean on a shadow, an edge or the background next to the object. The bottom rows are mistakes, mostly glass read as plastic and printed cardboard read as paper.

The browser can't run a backward pass, so the exported model uses an identity: with global average pooling and one linear layer, Grad-CAM's channel weights for a class are that class's linear weights. A test checks the two give the same map.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,export]"

python -m http.server -d web                 # the demo, at http://localhost:8000
sh scripts/download_data.sh                  # TrashNet and RealWaste, about 730 MB
python -m wastenet.train --split grouped --seed 0
python -m wastenet.predict photo.jpg --heatmap heatmap.png
pytest
```

To reproduce the whole table: `sh scripts/train_all.sh && python scripts/make_report.py`. The seven runs took about 40 minutes on an Apple M3 Pro. The exact files in each split are in [`splits/`](splits/). Results on other hardware will differ slightly.

## Model and training

- ImageNet-pretrained ResNet50 (torchvision `IMAGENET1K_V2`) with a new six-way layer.
- 3 epochs training that layer alone, then 15 fine-tuning everything with AdamW, cosine decay, label smoothing, and crop, flip, rotation and color augmentation.
- For the browser, weights are stored as per-channel int8 while arithmetic stays in float. Full int8 quantization was tried first and fell to about 72% accuracy, so it was dropped.
- Inference uses ONNX Runtime Web. A test checks the JavaScript preprocessing against torchvision's.

## Limitations

- Six materials only. It will confidently label things that are none of them; below 70% confidence the demo says "probably".
- Not suitable for real sorting decisions, and no substitute for local recycling rules.

## Data

[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT); the demo's example photos come from it. [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) by Single et al. (CC BY 4.0), used only for evaluation. Its food, textile and vegetation classes are skipped.
