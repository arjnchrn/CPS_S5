"""
ML Inference Server — FastAPI service representing the IIoT edge inference node.

Deploy on Raspberry Pi:
    uvicorn inference.server:app --host 0.0.0.0 --port 8000

Or run locally for simulation:
    python -m inference.server

Attack surface:
    POST /inference — the endpoint the simulation calls each control cycle.
    This is where output tampering and MitM attacks are applied.
"""

import time
import logging
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import uvicorn

from inference.model import get_advisor

logger = logging.getLogger("inference.server")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="IIoT ML Inference Server",
    description="Setpoint advisor for tank CPS — attack surface for security research",
    version="1.0.0",
)

# ── Request / Response schemas ────────────────────────────────────────────────

class InferenceRequest(BaseModel):
    level:  float = Field(..., ge=0.0, le=10.0, description="Current tank level (m)")
    q_in:   float = Field(..., ge=0.0, le=2.0,  description="Current inflow rate (m³/s)")
    valve:  float = Field(0.5, ge=0.0, le=1.0,  description="Current valve position")

class InferenceResponse(BaseModel):
    setpoint:       float
    inference_ms:   float
    model_version:  str = "v1.0"

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    logger.info("Warming up ML model...")
    advisor = get_advisor()
    advisor.predict(5.0, 0.5)
    logger.info("Model ready.")

@app.post("/inference", response_model=InferenceResponse)
async def infer(req: InferenceRequest):
    t0      = time.perf_counter()
    advisor = get_advisor()
    sp      = advisor.predict(req.level, req.q_in, req.valve)
    elapsed = (time.perf_counter() - t0) * 1000
    return InferenceResponse(setpoint=sp, inference_ms=round(elapsed, 3))

@app.get("/health")
async def health():
    return {"status": "ok", "model": "loaded"}

@app.get("/model/info")
async def model_info():
    advisor = get_advisor()
    return {"model_path": advisor.get_model_path(), "type": "MLPRegressor (sklearn)"}

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("inference.server:app", host="0.0.0.0", port=8000, reload=False)
