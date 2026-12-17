"""数字识别 API。训练在本地离线进行，线上只加载已导出的参数。"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import time
from pathlib import Path
from typing import Annotated
from threading import Lock

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from net import forward, load_weights

BASE = Path(__file__).resolve().parent
FILE = BASE / 'model.npz'
WEIGHTS = load_weights(FILE)
MODEL_ID = hashlib.sha256(FILE.read_bytes()).hexdigest()[:12]
RELEASE = os.environ.get('APP_VERSION', 'v1')
SAMPLES = json.loads((BASE / 'samples.json').read_text())
TEST = forward(np.asarray(SAMPLES, dtype='float32'), WEIGHTS)
if TEST.shape != (10, 10) or not np.isfinite(TEST).all():
    raise RuntimeError('Model startup check failed')
print(f'Ready: {RELEASE} model={MODEL_ID}', flush=True)
app = FastAPI(title='Digit Cloud · 手写数字识别', version=RELEASE, redoc_url=None)
start = time.monotonic()
lock = Lock()
count, total = 0, 0.0


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', json_schema_extra={'examples': [{'pixels': SAMPLES[3]}]})
    pixels: list[Annotated[float, Field(ge=0, le=1, strict=True, allow_inf_nan=False)]] = Field(
        min_length=64, max_length=64, description='按行展开的 8×8 像素，背景 0、笔画 1')


@app.get('/', include_in_schema=False)
def home():
    return FileResponse(BASE / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'version': RELEASE, 'model_id': MODEL_ID}


@app.get('/api/samples')
def samples():
    return SAMPLES


@app.get('/api/stats')
def stats():
    with lock:
        return {**health(), 'requests_ok': count, 'mean_inference_ms': round(total/count, 4) if count else None,
                'uptime_s': int(time.monotonic() - start)}


@app.post('/api/predict')
def predict(body: Input):
    global count, total
    if not any(body.pixels):
        raise HTTPException(422, detail='Blank image')
    x = np.asarray(body.pixels, dtype='float32').reshape(1, 64)
    t0 = time.perf_counter()
    prob = forward(x, WEIGHTS)[0]
    elapsed = (time.perf_counter() - t0)*1000
    order = np.argsort(-prob)[:3]
    with lock:
        count += 1
        total += elapsed
    return {'digit': int(order[0]), 'top3': [{'digit': int(k), 'score': float(prob[k])} for k in order],
            'inference_ms': round(elapsed, 4), 'version': RELEASE, 'model_id': MODEL_ID}


if __name__ == '__main__':
    uvicorn.run(app, host=os.getenv('HOST', '127.0.0.1'), port=int(os.getenv('PORT', '8000')))
