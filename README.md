# catan-start-win-analysis

**Who will win a game of Catan, judging only by the starting settlements?**

**Try it:** https://emirhanoguz0.github.io/catan-start-win-analysis/

Everything runs in the browser; the site opens in English and has an **EN | TR** switch at the top right.

1. **Map:** build the base-game board with the Terrain, Number and Port brushes, press **Random map**
   (official counts, 6 and 8 never adjacent), or **Upload photo** of a real board: drag the four orange
   points onto the corner tiles until the grid fits, then **Recognize**. Tiles the model is unsure of
   are outlined in orange; check and fix them.
2. **Settlements:** click the eight starting settlements in seat order (player 1, 1, 2, 2, …).
   **Undo** removes the last one.
3. **Win probability:** each player's chance of winning appears as soon as the eighth settlement is
   placed, scaled so the four add up to 100%.

## How it works

- **Model:** gradient boosting (100 trees, 31 inputs) trained on 20,000 simulated four-player games
  ([Catanatron](https://github.com/bcollazo/catanatron) bots) plus 50 human games
  ([Kaggle, Lumin](https://www.kaggle.com/datasets/lumins/settlers-of-catan-games)). Inputs describe
  each player's two starting spots (pips per resource, resource diversity, 6/8, ports, desert, sea),
  their rank against the other players, and the board around them (room to expand, nearby ports and
  rivals, robber exposure). Validation is grouped by game.
- **Accuracy (held-out test games):** ROC-AUC 0.71; the player given the highest probability actually
  wins 45% of games (random guess 25%).
- **Findings:** resource diversity matters far more than total pips; board context adds little; the
  first seat wins slightly more often (27% vs ~24%).
- **Photo:** the four points define a perspective transform; each tile is cropped flat and read by the
  tile and number-token classifiers of [Hexpert](https://github.com/emirhanoguz0/Hexpert) (TFLite in the
  browser, loaded only when a photo is opened), each token is read in four rotations, and the 18 numbers
  are assigned with the Hungarian method. The photo never leaves the browser. Ports are added by hand.

## Repository

| Path | Contents |
|---|---|
| `docs/` | The website (GitHub Pages): `index.html`, `hexboard.js` (inputs + tree walker), `recognize.js` (photo), `app_model.json`, `models/` |
| `src/` | Data pipeline and training: simulation, cleaning, features, model comparison, export of `docs/app_model.json` |
| `web/` | The same prediction in Python (`hexboard.py`) and an optional API (`POST /api/tahmin`) |
| `tests/` | Unit tests; JavaScript and Python predictions are checked against the training pipeline on 200 test games (identical inputs and probabilities) |

## Running

Website locally: `python -m http.server 8000 -d docs`, then open http://127.0.0.1:8000.

Training (data is not in the repository; download the Kaggle sets into `data/raw/`):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r src/requirements.txt    # plus Catanatron, see the file
cd src
python simulate.py
python eda.py
python board_context.py
python train_models.py --baglam
python export_app_model.py
```

Tests: `set PYTHONHASHSEED=0` then `python -m unittest discover tests`.

## License

MIT License — Copyright (c) 2026 Emirhan Oğuz

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Not covered by MIT: `docs/models/*.tflite` are Hexpert's recognition models (PolyForm Noncommercial
1.0.0). Catanatron (GPL-3.0) is not included; `src/simulate.py` and `src/board_context.py` import it.
