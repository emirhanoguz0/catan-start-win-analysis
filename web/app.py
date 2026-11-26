"""Kim kazanır? — web uygulaması (FastAPI + tek sayfa).

Çalıştırma (proje kökünden): web-baslat.bat  ya da
    .venv\\Scripts\\python -m uvicorn web.app:app --port 8000
Uç noktalar:
    GET  /            arayüz
    POST /api/tahmin  {"tiles","ports","placed"} -> 4 oyuncunun kazanma olasılığı
    GET  /api/ornek   test oyunlarından rastgele bir harita + başlangıç köyleri
    GET  /api/tani    {"anchors"} -> fotoğrafta işaretlenecek 4 köşe karo; tanıyıcı hazır mı
    POST /api/tani    {"image": base64, "anchors": [[x,y]x4]} -> 19 karo + kontrol edilecekler
Fotoğraf tanıma Hexpert'in modellerini ve eğitim ortamını kullanır (web/recognize.py); yol HEXPERT_DIR ile
değiştirilebilir, varsayılan bu klasörün yanındaki Hexpert.
"""

import json
import os
import random
import subprocess
import threading

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from web import hexboard as hb
from web import recognize as rec

HERE = os.path.dirname(os.path.abspath(__file__))
PARITY = os.path.join(os.path.dirname(HERE), "models", "parity_games.json")

app = FastAPI(title="Kim kazanır?", description="Başlangıç köylerinden kazanma tahmini (BİL4011)")
MODEL = hb.load_model()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.post("/api/tahmin")
def tahmin(req: dict = Body(...)):
    try:
        return {"players": hb.predict(MODEL, req)}
    except hb.BoardError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/api/ornek")
def ornek():
    with open(PARITY, encoding="utf-8") as fh:
        g = random.choice(json.load(fh))
    return {"tiles": g["tiles"], "ports": g["ports"],
            "placed": [{"node": p["node"], "player": p["player"]} for p in g["placed"]]}


HEXPERT = os.environ.get("HEXPERT_DIR", os.path.join(os.path.dirname(os.path.dirname(HERE)), "Hexpert"))
HEXPERT_PY = os.path.join(HEXPERT, "training", ".venv", "Scripts", "python.exe")
MODELS = os.path.join(HEXPERT, "app", "assets", "models")


class Recognizer:
    """Hexpert eğitim ortamında kalıcı tanıma süreci (TensorFlow ~20 sn'de yüklenir, istek ~1 sn)."""

    def __init__(self):
        self.lock, self.proc, self.error = threading.Lock(), None, None
        self.ready = threading.Event()

    def start(self):
        if not os.path.exists(HEXPERT_PY) or not os.path.exists(os.path.join(MODELS, "token.tflite")):
            self.error = f"Tanıma için Hexpert bulunamadı: {HEXPERT}"
            self.ready.set()
            return
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TF_CPP_MIN_LOG_LEVEL": "3"}
        self.proc = subprocess.Popen([HEXPERT_PY, "-X", "utf8", os.path.join(HERE, "recognize.py"), "--worker", MODELS],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", env=env)
        if not self.proc.stdout.readline():
            self.error = "Tanıma süreci başlamadı."
        self.ready.set()

    def run(self, req):
        if not self.ready.wait(120) or self.error:
            raise RuntimeError(self.error or "Tanıma hâlâ yükleniyor.")
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError("Tanıma süreci kapandı; sunucuyu yeniden başlatın.")
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            return json.loads(self.proc.stdout.readline())


RECOGNIZER = Recognizer()


@app.on_event("startup")
def _start_recognizer():
    threading.Thread(target=RECOGNIZER.start, daemon=True).start()


@app.get("/api/tani")
def tani_bilgi():
    return {"anchors": [list(a) for a in rec.anchors()], "ready": RECOGNIZER.ready.is_set() and not RECOGNIZER.error,
            "error": RECOGNIZER.error}


@app.post("/api/tani")
def tani(req: dict = Body(...)):
    pts = req.get("anchors")
    if not isinstance(req.get("image"), str) or not (isinstance(pts, list) and len(pts) == 4
                                                     and all(isinstance(p, list) and len(p) == 2 for p in pts)):
        raise HTTPException(status_code=422, detail="Görsel ve 4 işaret noktası gerekli.")
    try:
        res = RECOGNIZER.run({"image": req["image"], "anchors": pts})
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if "error" in res:
        raise HTTPException(status_code=422, detail=res["error"])
    return res
