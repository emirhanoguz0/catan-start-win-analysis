"""Kim kazanır? — isteğe bağlı API (FastAPI). Arayüzün kendisi sunucu gerektirmez: docs/ (GitHub Pages).

Çalıştırma (proje kökünden):
    .venv\\Scripts\\python -m uvicorn web.app:app --port 8000
Uç noktalar:
    GET  /            docs/ arayüzü (tahmin ve görsel tanıma tarayıcıda çalışır)
    POST /api/tahmin  {"tiles","ports","placed"} -> 4 oyuncunun kazanma olasılığı
"""

import os

from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from web import hexboard as hb

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")

app = FastAPI(title="Kim kazanır?", description="Başlangıç köylerinden kazanma tahmini (BİL4011)")
MODEL = hb.load_model()


@app.post("/api/tahmin")
def tahmin(req: dict = Body(...)):
    try:
        return {"players": hb.predict(MODEL, req)}
    except hb.BoardError as e:
        raise HTTPException(status_code=422, detail=str(e))


app.mount("/", StaticFiles(directory=DOCS, html=True), name="docs")
