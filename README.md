# Specialty Cut

Names the shape of specialty-cut diamonds from their catalogue photo.

Diamond feeds file every unusual cut under one shape, "other". That bucket holds
step-cut ovals, cadillacs and shields next to letters, ghosts, butterflies,
horse heads, dollar signs and the occasional anatomical novelty. This project
turns "other" into a category and a label, locally, with one small model and no
per-stone API cost. The same photo always gets the same answer.

```json
{"category": "character", "label": "ghost", "confidence": 0.98, "status": "ok", ...}
```

## What it returns

| field | meaning |
|---|---|
| `category` | one of `letter`, `number`, `symbol`, `animal`, `character`, `plant`, `object`, `anatomy`, `geometric`, `standard`, `unclear` |
| `label` | the specific shape: `h`, `dollar`, `butterfly`, `ghost`, `quatrefoil`, `cadillac`, `oval`, … (165 labels in the training set; `other` when the shape has no name yet) |
| `confidence`, `category_confidence` | calibrated probability of the label and of the category |
| `status` | `ok`, or `review` with `reasons` (`low_confidence`, `unnamed_shape`, `unclear_photo`, `unlike_known_shapes`) |
| `label_source` | `classifier`, or `neighbour` when a rare label was taken from the closest labelled photo |
| `sensitive` | true for shapes a storefront may want to gate (e.g. `anatomy/penis`) |
| `alternatives`, `nearest` | runner-up labels; the closest training photo's label and similarity |

`standard` means the outline is an ordinary catalogue shape (oval, marquise,
round, cushion, pear, …) with unusual faceting: 58% of "other" stones.
`geometric` is a plain non-figurative outline that is not a standard shape
(cadillac, shield, kite, scalloped oval, …): 15%. The remaining 27% are
figurative. `data/RUBRIC.md` defines every category and
`data/anchors/anchors.jpg` shows the recurring families.

## How it works

1. **Whole photo in.** The photo is letterboxed to 224x224 on white. Nothing is
   cropped, because the outline is the signal.
2. **One small vision transformer** (ViT-S/14, 22M weights, pretrained
   self-supervised and fine-tuned here) produces class scores and an embedding.
   It ships as a single ONNX file and runs on CPU.
3. **Category by vote.** Class probabilities are summed per category, so a split
   between `oval` and `marquise` still gives a confident `standard`.
4. **Rare shapes by nearest neighbour.** Shapes with fewer than eight training
   photos are known to the classifier only as "`<category>/other`". Their name
   comes from the closest labelled photo in `gallery.npz`, when that photo is
   close enough and agrees on the category. Adding a new shape is therefore a
   matter of adding labelled photos to the gallery, not of retraining.
5. **Review, not guess.** Below a calibrated confidence the result is marked
   `review`. That threshold is set on held-out stones.

## Accuracy

Measured on 2,042 stones the model never saw (one fifth of the labelled set,
stratified), against the three-pass consensus label:

| | all stones | stones marked `ok` (85%) |
|---|---|---|
| category | 96.3% | 99.3% |
| label | 92.5% | 98.9% |

Half of the label mistakes are between neighbouring shapes on which the
labellers themselves split (oval / marquise / long hexagon; kite / shield /
bullet). By category, recall is 98% for standard, 97% for symbols and letters,
95% for animals and characters, 94% for geometric, 93% for plants and 80% for
objects, the most varied and least populated category.

The numbers above come from a model trained for six epochs on four fifths of
the data. The shipped model is the same recipe trained on all of it for longer;
its own held-out figures cannot be measured, so read the table as a floor.

`python train/evaluate.py` reproduces the table from a cross-validation dump.

## Cost and speed

About 22 ms of CPU per stone on a laptop core (ONNX Runtime, no GPU). A run is
limited by photo downloads: the full catalogue of 11,413 "other" stones was
exported, downloaded and classified in a little over four minutes on one
machine. Ten thousand stones a month is under four CPU-minutes, so the marginal
cost is effectively zero, and the model is an 87 MB file with no server.

The alternative, sending each photo to a hosted vision LLM, costs on the order
of one to two thousand input tokens per stone plus the answer. At small-model
prices that is a modest bill; at frontier-model prices (which is what labelling
the long tail reliably took) it is two orders of magnitude more. The larger
gains are elsewhere: the answer is deterministic, there is no rate limit or
outage to plan around, results do not drift when a provider updates a model,
and a confidence that was calibrated on held-out stones decides what a person
needs to look at.

## Use

```sh
pip install .                      # numpy, pillow, onnxruntime

specialty-cut classify photo.jpg https://example.com/stone.jpg

# a whole catalogue export: one JSON object per line with "id" and "imageUrl"
specialty-cut run --stones stones.jsonl --out results.jsonl
```

`run` is incremental. A stone is skipped when `results.jsonl` already holds a
result for the same id, the same photo URL and the same model version, so it
can follow every catalogue sync and only looks at new or changed stones.

```python
from specialty_cut.classifier import Classifier

clf = Classifier()
clf.classify("photo.jpg")                 # path, URL, bytes or PIL image
clf.classify_many([a, b, c])              # one result each
clf.classify_views([frame0, frame5])      # several photos of ONE stone, averaged (untested for accuracy)
```

## The training data

10,209 photographed stones, every "other"-shaped diamond with a photo in a
live catalogue (lab-grown and natural). Each was labelled from numbered contact
sheets by independent passes of a frontier vision LLM:

- **Pass A**: every stone, first rubric.
- **Pass B**: every stone again, in a different order, with the final rubric
  and an anchor sheet that fixes the name of each recurring cut family.
- **Pass C**: the 971 stones on which A and B disagreed, viewed at full size.

21,389 grades in all (`data/labels.json`; raw sheets' answers in
`data/grades/`). A stone's label is the weighted majority, with the final-rubric
passes counting for more (`train/consensus.py`). `data/aliases.json` folds
synonyms into one name.

The catalogue is long-tailed: 91 labels have eight or more stones, 74 have
fewer (182 stones). The photos themselves are not in the repository.

## Retraining

```sh
pip install ".[train]"
export CATALOG_API_URL=... CATALOG_API_KEY=...

python tools/export_catalog.py --feeds <feed,feed> --shapes OTHER      # data/stones.jsonl
python tools/download_images.py                                        # data/img/
python tools/make_sheets.py --dir data/sheets/d --seed 4               # labelling sheets
#   grade each sheet against data/RUBRIC.md and data/anchors/anchors.jpg into
#   data/grades/d/*.json:  {"sheet_0001": ["category/label", ... 16], ...}
python tools/merge_labels.py data/sheets/d:data/grades/d:d             # into data/labels.json

python train/train.py --folds 5 --dump cv.npz                          # held-out predictions
python train/train.py --out specialty_cut/model                        # the model to ship
python train/evaluate.py cv.npz --write-meta specialty_cut/model/meta.json
python -m pytest tests
```

To teach it one new shape without retraining, label a few photos and append
their embeddings to `gallery.npz` (`python tools/add_to_gallery.py`).

## Limits

- **The 360 video is not used.** Every catalogued stone that has a video also
  has a still, so the video adds no coverage, and a spin turns the stone away
  from the face-up view that shows the outline. `classify_views` will average
  several frames, but whether that helps has not been measured.
- **It reads one photo.** A stone photographed edge-on, in a box, or as a pair
  is `unclear` or `review`. Stones with no photo cannot be classified.
- **Rare shapes are data-limited.** A shape seen fewer than eight times is
  named only when it closely matches a labelled photo; otherwise it comes back
  as `<category>/other` for review. On held-out rare stones the category was
  right 61% of the time and the exact name 42%.
- **Neighbouring shapes blur.** A step-cut stone between an oval and a
  marquise will be called one or the other; `category` stays right.
- **Who a character is** depends on the labeller having recognised it. Faces
  and figures it could not place are `character/person`.
- **Digits are almost absent** from the catalogue (ten stones), so `number`
  is effectively untrained.
- The labels are a vision LLM's reading of the rubric. Where your merchandisers
  would name a family differently, change `data/aliases.json` and retrain.

## Layout

- `specialty_cut/` — the classifier, CLI and the shipped model
- `train/` — training, consensus, evaluation, backbone comparison
- `tools/` — catalogue export, photo download, labelling sheets, label merge
- `data/` — rubric, anchors, grades, labels, aliases
- `tests/`

## Licence

MIT, see `LICENSE`.
