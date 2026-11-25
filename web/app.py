"""Kim kazanır? — web uygulaması (FastAPI + tek sayfa).

Çalıştırma (proje kökünden): web-baslat.bat  ya da
    .venv\\Scripts\\python -m uvicorn web.app:app --port 8000
Uç noktalar:
    GET  /            arayüz
    POST /api/tahmin  {"tiles","ports","placed"} -> 4 oyuncunun kazanma olasılığı
    GET  /api/ornek   test oyunlarından rastgele bir harita + başlangıç köyleri
"""

import json
import os
import random

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

from web import hexboard as hb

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
