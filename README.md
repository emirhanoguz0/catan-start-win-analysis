# catan-start-win-analysis

**Can you tell who will win a game of Catan from the starting settlements alone?**
An end-to-end machine learning project: data collection by simulation, cleaning and exploratory
analysis, six models with grouped cross-validation, a hypothesis test with board-context features,
and a small model exported to a mobile app.

Final project for BİL4011 Machine Learning. Reports are in Turkish (`reports/`); code comments are Turkish.

## Data

| Source | Rows | Role |
|---|---|---|
| Simulation — 20,000 four-player games with [Catanatron](https://github.com/bcollazo/catanatron) bots | 80,000 | Main data |
| [My Settlers of Catan Games](https://www.kaggle.com/datasets/lumins/settlers-of-catan-games) (Kaggle, Lumin, CC BY-NC-SA 4.0) | 200 (50 games) | Human games |
| [The Settlers of Catan](https://www.kaggle.com/datasets/koftezz/thesettlersofcatan) (Kaggle, koftezz, CC0) | 365 | Missing-value example only |
| [Game Records and Statistics](https://www.kaggle.com/datasets/thedevastator/settlers-of-catan-game-records-and-statistics) (Kaggle) | 200 | Duplicate of Lumin — detected and excluded |

One row is one player: the (number, resource) pairs of both starting settlements, seat order, and
whether they won. The simulation also records the full board, three map-generation rules (fully
random 20% / official spiral 40% / random with "no adjacent 6 and 8" 40%), dice counts and end-of-game
state. Starting spots are chosen by the bot itself (2/3) or by a "most pips" policy (1/3); everything
after the draft is played by the same bot. End-of-game columns and dice are kept for analysis only and
never used as model inputs (leakage).

## Pipeline

| Step | Script | Output |
|---|---|---|
| Simulate games (resumable, Ctrl+C safe) | `simule-baslat.bat` → `src/simulate.py` | `data/sim/games.csv` |
| Clean, explore, 13 figures | `src/eda.py` | `reports/01_veri_analizi.md`, `figures/01–12` |
| Board-context features (replays only the draft, verified against the CSV) | `src/board_context.py` | `data/processed/context.csv` |
| Train and evaluate 6 models + 3 rule baselines | `egitim-baslat.bat` (`--baglam` adds board context) | `reports/02_model_sonuclari*.md`, `figures/20–24` |
| App model: bots + humans as one dataset, export to JSON | `src/export_app_model.py` | `reports/03_uygulama_modeli.md`, `models/app_model.json` |
| Web app: enter a board, mark the starting settlements, get win probabilities | `web-baslat.bat` → `web/app.py` | http://127.0.0.1:8000 |

Validation is grouped by game everywhere (the four players of a game never end up in different
folds): 70/15/15 train/validation/test, `GroupKFold(5)` with `RandomizedSearchCV` for
hyperparameters, decision threshold chosen on validation F1.

## Results

| Model (validation ROC-AUC) | Without board context | With board context |
|---|---|---|
| Logistic regression | 0.683 | 0.689 |
| k-nearest neighbours | 0.680 | 0.674 |
| Decision tree | 0.683 | 0.683 |
| Random forest | 0.693 | 0.697 |
| Gradient boosting | 0.693 | 0.697 |
| MLP | 0.691 | 0.690 |

Best model on the held-out test games (random forest): **ROC-AUC 0.706**, and the player it ranks
highest is the actual winner in **46%** of games (random guess 25%; "most pips" rule 25%;
"most diverse start" rule 41%).

Findings:

- **Resource diversity wins, total pips do not.** The number of distinct resources is by far the most
  important feature; total pips add almost nothing once diversity and ore are known.
- **Board context barely helps.** Eleven features about room to expand, ports, nearby rivals and
  robber exposure raised test ROC-AUC from 0.703 to 0.706 — within noise. Bots already pick spots
  with the whole board in view, and most of the outcome is decided after the draft.
- **Seat matters a little.** First seat wins 27.4% vs ~24% for the others, more on fully random maps.
- **Bots ≠ humans.** A model trained on bots reaches only 0.54 ROC-AUC on the 50 human games; mixing
  them into one dataset gives 0.60 on 8 held-out human games (wide interval, direction only).
- Dice follow the expected 2d6 distribution (chi-square test passes).

The exported model powers the win-probability card in the [Hexpert](https://github.com/emirhanoguz0/Hexpert)
Android app, where its Dart re-implementation is tested against this pipeline.

## Web app

`web-baslat.bat` starts a local FastAPI server and opens the page. Build the map by hand (terrain,
number and port brushes) or load a random map from the held-out test games, click the eight starting settlements in seat
order, and the four win probabilities appear. The same model is exposed as an API:

```
POST /api/tahmin   {"tiles": [{q, r, terrain, number}], "ports": [{q, r, side, kind}],
                    "placed": [{"node": [[q,r],[q,r],[q,r]], "player": 1-4}]}
GET  /api/ornek    a random held-out test game in the same format
```

`web/hexboard.py` computes the 31 inputs straight from the board (no Catanatron, no scikit-learn) and
walks the exported trees; `tests/test_web.py` checks it against the pipeline on 200 test games
(identical features and probabilities).

**Map from a photo.** "Görsel yükle" opens the image with a hex grid on top; drag the four orange
points onto the centres of the four corner tiles (both ends of the top and bottom rows) until the
grid sits on the board, then "Tanı". `web/recognize.py` is a Python port of the
[Hexpert](https://github.com/emirhanoguz0/Hexpert) recognition pipeline: perspective transform from
the four points, a flat crop per tile, Hexpert's TFLite tile and number-token classifiers, the token
read in four rotations and averaged, and the 18 numbers assigned to tiles with the Hungarian method.
Tiles the model is unsure of come back outlined in orange for a manual check. Ports are added by hand.
TensorFlow is not a dependency of this repo: the server runs the classifiers in a worker process
using Hexpert's training environment, looked up next to this folder (`../Hexpert`, override with
`HEXPERT_DIR`). Without it the rest of the app works and photo recognition reports it is unavailable.

```
POST /api/tani     {"image": base64, "anchors": [[x, y] x4]} -> {"tiles": [...], "flagged": [[q, r]]}
```

## Running

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt       # plus Catanatron, see the file
cd src
python eda.py
python board_context.py
python train_models.py --baglam
python export_app_model.py
cd ..
python -m uvicorn web.app:app       # web app on port 8000
```

Tests: `set PYTHONHASHSEED=0` then `python -m unittest discover tests` (bot decisions depend on hash
order; the simulation scripts set this themselves).

## License

Code, reports and figures: [MIT](LICENSE) — use it for anything, just keep the copyright notice
(a reference back to this repository).

Not covered by MIT:

- `data/raw/` keeps each dataset's own license (Lumin: CC BY-NC-SA 4.0 — noncommercial, share-alike;
  koftezz: CC0).
- Catanatron is GPL-3.0. It is not included here; `simulate.py` and `board_context.py` import it, so
  anyone redistributing those scripts together with Catanatron must follow the GPL for the combined work.
