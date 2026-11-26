"""Fotoğraftan temel oyun haritası: Hexpert'in tanıma hattının Python karşılığı.

Hexpert/app/lib/recognition (homography.dart, crops.dart, recognizer.dart, assignment.dart) ile aynı adımlar:
4 köşe karonun merkezi işaretlenir -> perspektif dönüşümü -> her karodan düz kesim -> TFLite karo ve pul
modelleri -> pul 4 yönde okunup olasılıklar ortalanır -> 18 sayı Macar yöntemiyle karolara dağıtılır ->
emin olunmayan karolar işaretlenir. Liman modeli yok: limanlar elle eklenir.

TensorFlow bu projenin ortamında yok (indirme gerekmesin diye); model Hexpert'in eğitim ortamında çalışır:
    <Hexpert>/training/.venv/Scripts/python web/recognize.py --worker <Hexpert>/app/assets/models
Satır başına bir JSON istek okur ({"image": base64, "anchors": [[x,y]x4]}), satır başına bir JSON yanıt yazar.
Saf fonksiyonlar (homography, sample, hungarian, assign_numbers, recognize) yalnız numpy + Pillow ister.
"""

import base64
import io
import json
import math
import os
import sys

import numpy as np

SQ3 = math.sqrt(3)
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
LAND = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if abs(q + r) <= 2]
NUMBERS = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
TERRAIN_LIMITS = {"forest": 4, "hills": 3, "pasture": 4, "fields": 4, "mountains": 3, "desert": 1}
TILE_CROP, MAX_SIDE = 128, 2048
TILE_SPAN, TOKEN_SPAN, MAX_OUTSIDE = 2.0, 0.9, 0.2  # hex kenarı = 1 (crops.dart)
TOKEN_MARGIN, TOKEN_FLOOR = 6.0, 0.3  # recognizer.dart; Hexpert/training/eval_tokens.py ile seçildi


def center(h):
    """Sivri uçlu yerleşim, kenar 1 (web arayüzü ve Hexpert HexLayout ile aynı)."""
    return SQ3 * (h[0] + h[1] / 2), 1.5 * h[1]


def anchors():
    """Dört köşegen yönünde en uçtaki kara karoları: sol üst, sağ üst, sağ alt, sol alt (template.dart)."""
    def extreme(sx, sy):
        return max(LAND, key=lambda h: sx * center(h)[0] + sy * center(h)[1])
    return [extreme(-1, -1), extreme(1, -1), extreme(1, 1), extreme(-1, 1)]


def _orientation(q):
    q = np.asarray(q, float)
    size = ((q[2] - q[0]) ** 2).sum() + ((q[3] - q[1]) ** 2).sum()
    if size == 0:
        return 0
    sign = 0
    for i in range(4):
        e, f = q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]
        cross = e[0] * f[1] - e[1] * f[0]
        if abs(cross) < 1e-9 * size:
            return 0
        s = 1 if cross > 0 else -1
        if sign and s != sign:
            return 0
        sign = s
    return sign


def homography(src, dst):
    """Şablon -> fotoğraf 3x3 matris; dörtgenlerden biri dışbükey değilse ya da aynalıysa None."""
    a, b = _orientation(src), _orientation(dst)
    if a == 0 or a != b:
        return None
    m, v = [], []
    for (x, y), (u, w) in zip(src, dst):
        m += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -w * x, -w * y]]
        v += [u, w]
    try:
        h = np.linalg.solve(np.array(m, float), np.array(v, float))
    except np.linalg.LinAlgError:
        return None
    return np.append(h, 1).reshape(3, 3)


def sample(img, h, c, span, n):
    """`c` çevresinde `span` genişliğinde kareyi n x n çift doğrusal örnekler; %20'den fazlası dışarıdaysa None."""
    t = ((np.arange(n) + 0.5) / n - 0.5) * span
    gx, gy = np.meshgrid(c[0] + t, c[1] + t)
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(n * n)])
    q = h @ pts
    fx, fy = q[0] / q[2] - 0.5, q[1] / q[2] - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    H, W = img.shape[:2]
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
    if (~ok).sum() > n * n * MAX_OUTSIDE:
        return None
    x0, y0 = np.clip(x0, 0, W - 2), np.clip(y0, 0, H - 2)
    ax, ay = (fx - x0)[:, None], (fy - y0)[:, None]
    f = img.astype(np.float32)
    top = f[y0, x0] * (1 - ax) + f[y0, x0 + 1] * ax
    bottom = f[y0 + 1, x0] * (1 - ax) + f[y0 + 1, x0 + 1] * ax
    out = np.round(top * (1 - ay) + bottom * ay)
    out[~ok] = 0
    return out.reshape(n, n, 3).astype(np.uint8)


def hungarian(cost):
    """Kare maliyet matrisinde en ucuz atama: satır i -> sütun out[i] (assignment.dart ile aynı)."""
    n = len(cost)
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = [0] * n
    for j in range(1, n + 1):
        out[p[j] - 1] = j - 1
    return out


def assign_numbers(probs, pool=NUMBERS):
    """probs: her sayılı karo için {etiket: olasılık}. Sayılar adetlerine uyarak en olası biçimde dağıtılır.
    Pay = karo başka sayıya zorlanınca toplam log-olasılığın düşüşü (küçükse başka dağılım neredeyse aynı olası)."""
    rows, n = len(probs), max(len(probs), len(pool))
    label = lambda j: str(pool[j]) if j < len(pool) else "none"
    cost = [[0.0 if i >= rows else -math.log(max(probs[i].get(label(j), 0.0), 1e-9)) for j in range(n)] for i in range(n)]
    total = lambda c, a: sum(c[i][a[i]] for i in range(n))
    best = hungarian(cost)
    base = total(cost, best)
    numbers = [pool[best[i]] if best[i] < len(pool) else None for i in range(rows)]
    margin = []
    for i in range(rows):
        forced = [row[:] for row in cost]
        for j in range(n):
            if (pool[j] if j < len(pool) else None) == numbers[i]:
                forced[i][j] = 1e6
        margin.append(total(forced, hungarian(forced)) - base)
    prob = [probs[i].get(str(numbers[i]) if numbers[i] else "none", 0.0) for i in range(rows)]
    return numbers, margin, prob


def recognize(img, points, tile_model, token_model, tile_labels, token_labels, tile_threshold, token_size):
    """img: HxWx3 uint8; points: 4 köşe karonun fotoğraftaki merkezi (anchors() sırasıyla).
    *_model(batch NxSxSx3 float32) -> NxK olasılık. Döner: {"tiles": [{q,r,terrain,number}], "flagged": [[q,r]]}."""
    h = homography([center(a) for a in anchors()], points)
    if h is None:
        raise ValueError("İşaretler geçersiz: dört nokta çapraz ya da üst üste.")
    hexes, tiles, tokens, flagged = [], [], [], set()
    for hx in LAND:
        c = center(hx)
        t = sample(img, h, c, TILE_SPAN, TILE_CROP)
        if t is None:
            flagged.add(hx)
            continue
        hexes.append(hx)
        tiles.append(t)
        tokens.append(sample(img, h, c, TOKEN_SPAN, token_size))
    out = {hx: {"terrain": None, "number": None} for hx in LAND}
    if not hexes:
        return _result(out, flagged)
    tp = tile_model(np.stack(tiles).astype(np.float32))
    turned = np.concatenate([np.stack([np.rot90(t, -k) for t in tokens]) for k in range(4)]).astype(np.float32)
    kp = token_model(turned).reshape(4, len(hexes), -1).mean(0)

    terrains = [tile_labels[i] for i in tp.argmax(1)]
    conf = tp.max(1)
    by_terrain = {}
    for i, hx in enumerate(hexes):
        known = terrains[i] in TERRAIN_LIMITS
        out[hx]["terrain"] = terrains[i] if known else None
        if not known or conf[i] < tile_threshold:
            flagged.add(hx)
        if known:
            by_terrain.setdefault(terrains[i], []).append((conf[i], hx))
    for t, items in by_terrain.items():  # havuzu aşanların en az emin olunanları sorulur
        flagged.update(hx for _, hx in sorted(items)[:max(0, len(items) - TERRAIN_LIMITS[t])])

    numbered = [i for i, t in enumerate(terrains) if t in TERRAIN_LIMITS and t != "desert"]
    probs = [dict(zip(token_labels, map(float, kp[i]))) for i in numbered]
    numbers, margin, prob = assign_numbers(probs)
    reds = []
    for k, i in enumerate(numbered):
        hx = hexes[i]
        out[hx]["number"] = numbers[k]
        if numbers[k] is None or margin[k] < TOKEN_MARGIN or prob[k] < TOKEN_FLOOR:
            flagged.add(hx)
        if numbers[k] in (6, 8):
            reds.append((margin[k], hx))
    for a in range(len(reds)):  # 6 ve 8 yan yana gelmez: gelmişse az emin olunan sorulur
        for b in range(a + 1, len(reds)):
            (ma, ha), (mb, hb) = reds[a], reds[b]
            if (hb[0] - ha[0], hb[1] - ha[1]) in DIRS:
                flagged.add(ha if ma <= mb else hb)
    return _result(out, flagged)


def _result(out, flagged):
    return {"tiles": [{"q": q, "r": r, **v} for (q, r), v in out.items()],
            "flagged": sorted([list(h) for h in flagged])}


def decode(data):
    """Bayt -> RGB uint8, EXIF yönü uygulanmış, uzun kenar en çok 2048 (crops.dart decodePhoto).
    Döner: (dizi, ölçek) — işaretler aynı ölçekle çarpılmalı."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    s = min(1.0, MAX_SIDE / max(im.size))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    return np.asarray(im), s


def tflite(path):
    import tensorflow as tf
    with open(path, "rb") as fh:  # model_path emojili yolu açamıyor
        it = tf.lite.Interpreter(model_content=fh.read())
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    def run(batch):
        res = []
        for x in batch:
            it.set_tensor(inp["index"], x[None])
            it.invoke()
            res.append(it.get_tensor(out["index"])[0])
        return np.array(res)
    return run


def worker(models):
    with open(os.path.join(models, "labels.json"), encoding="utf-8") as fh:
        labels = json.load(fh)
    tile, token = tflite(os.path.join(models, "tile.tflite")), tflite(os.path.join(models, "token.tflite"))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            img, s = decode(base64.b64decode(req["image"]))
            pts = [(x * s, y * s) for x, y in req["anchors"]]
            res = recognize(img, pts, tile, token, labels["tile"]["labels"], labels["token"]["labels"],
                            labels["tile"]["threshold"], labels["token"].get("size", 64))
        except Exception as e:  # tek bozuk istek işçiyi düşürmesin
            res = {"error": str(e) or type(e).__name__}
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        worker(sys.argv[2])
    else:
        sys.exit(__doc__)
