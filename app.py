"""Solar forecast tester: FastAPI backend."""
import io, os, re, json, zipfile, traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
MODEL_ZIP = Path(os.getenv("MODEL_ZIP", BASE_DIR / "model_solar.zip"))
CHRONOS_ID = os.getenv("CHRONOS_MODEL", "amazon/chronos-bolt-small")

WINDOW = 24
BASE_COLS = ["SolarGeneration", "ApparentTemperature", "AirTemperature",
             "DewPointTemperature", "RelativeHumidity"]
FEATURES = BASE_COLS + ["hour_sin", "hour_cos", "month_sin", "month_cos"]
NIGHT_HOURS = {18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6}


# ---------------------------------------------------------------- Arsitektur
class LSTMBase(nn.Module):
    def __init__(self, in_dim=9, hid=128, layers=2, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, num_layers=layers, batch_first=True,
                            dropout=drop if layers > 1 else 0.0)
        self.head = nn.Linear(hid, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNNBiLSTMAttn(nn.Module):
    def __init__(self, in_dim=9, cnn_ch=64, lstm_hid=96, drop=0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, cnn_ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(cnn_ch, cnn_ch, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(cnn_ch, lstm_hid, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(lstm_hid * 2, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(lstm_hid * 2, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        return self.head((w * out).sum(dim=1)).squeeze(-1)


class TransformerReg(nn.Module):
    def __init__(self, in_dim=9, d_model=96, nhead=4, layers=2, ff=256, drop=0.1, max_len=512):
        super().__init__()
        import math
        self.inp = nn.Linear(in_dim, d_model)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff,
                                         dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = self.encoder(self.inp(x) + self.pe[:, :x.size(1)])
        return self.head(x[:, -1]).squeeze(-1)


CLASSES = {"lstm": LSTMBase, "cnn": CNNBiLSTMAttn, "tf": TransformerReg}
DEFAULTS = {
    "lstm": dict(in_dim=9, hid=128, layers=2, drop=0.2),
    "cnn": dict(in_dim=9, cnn_ch=64, lstm_hid=96, drop=0.2),
    "tf": dict(in_dim=9, d_model=96, nhead=4, layers=2, ff=256, drop=0.1),
}
OUT_NAME = {"lstm": "lstm", "cnn": "cnn_bilstm_attn", "tf": "transformer"}

STATE = {"scaler": None, "models": {}, "cfgs": {}, "errors": {}, "metrics": [], "fatal": None,
         "chronos": None}


# ------------------------------------------------------------ Load artefak
def classify(filename: str) -> Optional[str]:
    n = filename.lower()
    if "cnn" in n:
        return "cnn"
    if "tf" in n or "trans" in n:
        return "tf"
    if "lstm" in n:
        return "lstm"
    return None


def infer_cfg(kind: str, sd: dict) -> dict:
    """Baca hyperparameter langsung dari bentuk bobot, supaya tidak salah config."""
    try:
        if kind == "lstm":
            return dict(in_dim=sd["lstm.weight_ih_l0"].shape[1],
                        hid=sd["lstm.weight_hh_l0"].shape[1],
                        layers=sum(bool(re.fullmatch(r"lstm\.weight_ih_l\d+", k)) for k in sd))
        if kind == "cnn":
            return dict(in_dim=sd["cnn.0.weight"].shape[1],
                        cnn_ch=sd["cnn.0.weight"].shape[0],
                        lstm_hid=sd["lstm.weight_hh_l0"].shape[1])
        cfg = dict(in_dim=sd["inp.weight"].shape[1], d_model=sd["inp.weight"].shape[0],
                   ff=sd["encoder.layers.0.linear1.weight"].shape[0],
                   layers=sum(bool(re.fullmatch(r"encoder\.layers\.\d+\.linear1\.weight", k)) for k in sd))
        if "pe" in sd:
            cfg["max_len"] = sd["pe"].shape[1]
        return cfg
    except KeyError:
        return {}


def load_artifacts():
    if not MODEL_ZIP.exists():
        raise RuntimeError(f"File {MODEL_ZIP} tidak ditemukan. Taruh model_solar.zip di folder app.py.")
    with zipfile.ZipFile(MODEL_ZIP) as z:
        names = z.namelist()

        scaler_name = next((n for n in names if n.lower().endswith("scaler.pkl")), None)
        if scaler_name is None:
            raise RuntimeError("scaler.pkl tidak ada di dalam zip.")
        scaler = joblib.load(io.BytesIO(z.read(scaler_name)))
        if len(scaler.mean_) != len(FEATURES):
            raise RuntimeError(f"Scaler punya {len(scaler.mean_)} fitur, seharusnya {len(FEATURES)}.")
        STATE["scaler"] = scaler

        for n in names:
            if not n.lower().endswith((".pt", ".pth")):
                continue
            kind = classify(Path(n).name)
            if kind is None or kind in STATE["models"]:
                continue
            try:
                ckpt = torch.load(io.BytesIO(z.read(n)), map_location="cpu")
                sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
                cfg = {**DEFAULTS[kind], **infer_cfg(kind, sd)}
                model = CLASSES[kind](**cfg)
                model.load_state_dict(sd)
                model.eval()
                STATE["models"][kind] = model
                STATE["cfgs"][OUT_NAME[kind]] = cfg
            except Exception as e:
                STATE["errors"][OUT_NAME[kind]] = f"{Path(n).name}: {str(e)[:600]}"

        metrics_name = next((n for n in names if n.lower().endswith("hasil_akhir.csv")), None)
        if metrics_name:
            m = pd.read_csv(io.BytesIO(z.read(metrics_name)))
            m.columns = ["Model"] + list(m.columns[1:])
            STATE["metrics"] = json.loads(m.round(3).to_json(orient="records"))


def load_chronos():
    """Chronos-Bolt pretrained (zero-shot), diunduh dari HuggingFace saat pertama kali dijalankan."""
    try:
        from chronos import BaseChronosPipeline
        STATE["chronos"] = BaseChronosPipeline.from_pretrained(CHRONOS_ID, device_map="cpu")
        STATE["cfgs"]["chronos"] = {"pretrained": CHRONOS_ID, "input": "SolarGeneration 24 jam (univariat)"}
    except Exception as e:
        STATE["errors"]["chronos"] = f"{CHRONOS_ID}: {str(e)[:600]}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_artifacts()
    except Exception as e:
        STATE["fatal"] = str(e)
    load_chronos()
    yield


app = FastAPI(title="Solar Forecast Tester", lifespan=lifespan)


@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    """Kirim error asli ke halaman web (dan cetak traceback di terminal)."""
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


def ensure_ready():
    if STATE["fatal"]:
        raise HTTPException(503, STATE["fatal"])
    if not STATE["models"]:
        raise HTTPException(503, "Tidak ada model yang berhasil dimuat: " + json.dumps(STATE["errors"]))


# ------------------------------------------------------------ Preprocessing
def prepare_window(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    need = ["timestamp"] + BASE_COLS
    missing = [c for c in need if c.lower() not in lower]
    if missing:
        raise HTTPException(422, f"Kolom tidak ditemukan: {', '.join(missing)}")
    df = df.rename(columns={lower[c.lower()]: c for c in need})

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise HTTPException(422, "Ada nilai timestamp yang tidak bisa dibaca.")
    for c in BASE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    hourly = df.set_index("timestamp")[BASE_COLS].sort_index().resample("1h").mean()

    # Sama seperti saat training: malam kosong = 0, celah kecil diinterpolasi
    night = hourly.index.hour.isin(NIGHT_HOURS)
    hourly.loc[night, "SolarGeneration"] = hourly.loc[night, "SolarGeneration"].fillna(0)
    hourly = hourly.interpolate(limit=3)

    win = hourly.tail(WINDOW)
    if len(win) < WINDOW:
        raise HTTPException(422, f"Minimal {WINDOW} jam data, yang terbaca hanya {len(win)}.")
    bad = [c for c in BASE_COLS if win[c].isna().any()]
    if bad:
        raise HTTPException(422, f"Masih ada data kosong di 24 jam terakhir (kolom: {', '.join(bad)}). "
                                 "Celah lebih dari 3 jam tidak bisa diisi otomatis.")
    return win


def to_features(win: pd.DataFrame) -> pd.DataFrame:
    h = np.asarray(win.index.hour)
    m = np.asarray(win.index.month)
    f = win.copy()
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    return f[FEATURES]


@torch.no_grad()
def run_prediction(df: pd.DataFrame) -> dict:
    ensure_ready()
    win = prepare_window(df)
    scaler = STATE["scaler"]
    arr = scaler.transform(to_features(win)).astype(np.float32)
    x = torch.tensor(arr.tolist(), dtype=torch.float32).unsqueeze(0)   # (1, 24, 9), aman untuk NumPy 2

    mu, sd = float(scaler.mean_[0]), float(scaler.scale_[0])
    raw = {OUT_NAME[k]: float(m(x).item()) * sd + mu for k, m in STATE["models"].items()}
    ens = float(np.mean(list(raw.values())))

    preds = {name: None for name in OUT_NAME.values()}
    preds["chronos"] = None
    preds.update({k: max(v, 0.0) for k, v in raw.items()})
    preds["ensemble"] = max(ens, 0.0)   # ensemble tetap 3 model custom (sama seperti notebook)

    # Chronos-Bolt zero-shot: hanya melihat SolarGeneration (nilai asli, tanpa scaler), median (q=0.5), di-clip >= 0
    if STATE["chronos"] is not None:
        ctx = torch.tensor(win["SolarGeneration"].astype(float).tolist(), dtype=torch.float32).unsqueeze(0)
        q, _ = STATE["chronos"].predict_quantiles(ctx, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
        preds["chronos"] = max(float(q[0, 0, 1]), 0.0)

    history = [{"timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                **{c: round(float(win.loc[ts, c]), 4) for c in BASE_COLS}} for ts in win.index]
    return {"next_timestamp": (win.index[-1] + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S"),
            "predictions": preds, "history": history}


# ----------------------------------------------------------------- Endpoint
class Row(BaseModel):
    timestamp: str
    SolarGeneration: Optional[float] = None
    ApparentTemperature: Optional[float] = None
    AirTemperature: Optional[float] = None
    DewPointTemperature: Optional[float] = None
    RelativeHumidity: Optional[float] = None


class PredictRequest(BaseModel):
    rows: List[Row]


@app.post("/api/predict")
def predict(req: PredictRequest):
    if len(req.rows) < WINDOW:
        raise HTTPException(422, f"Minimal {WINDOW} baris data per jam.")
    return run_prediction(pd.DataFrame([r.model_dump() for r in req.rows]))


@app.post("/api/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"CSV tidak bisa dibaca: {e}")
    if len(df) < WINDOW:
        raise HTTPException(422, f"CSV minimal {WINDOW} baris, yang terbaca {len(df)}.")
    return run_prediction(df)


@app.get("/api/sample-csv")
def sample_csv():
    ensure_ready()
    mean, sd = STATE["scaler"].mean_, STATE["scaler"].scale_
    idx = pd.date_range(end="2024-06-15 12:00", periods=WINDOW, freq="h")
    h = np.asarray(idx.hour)
    day = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)
    di = np.cos(2 * np.pi * (h - 15) / 24)
    df = pd.DataFrame({
        "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "SolarGeneration": (mean[0] + 2.2 * sd[0]) * day,
        "ApparentTemperature": mean[1] + sd[1] * (0.9 + 0.8 * di),
        "AirTemperature": mean[2] + sd[2] * (0.8 + 0.8 * di),
        "DewPointTemperature": mean[3] + sd[3] * 0.2 * di,
        "RelativeHumidity": np.clip(mean[4] + sd[4] * (-0.8 - 0.8 * di), 5, 100),
    }).round(3)
    return Response(df.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="contoh_24jam.csv"'})


@app.get("/api/meta")
def meta():
    if STATE["fatal"]:
        return {"fatal": STATE["fatal"]}
    s = STATE["scaler"]
    return {"window": WINDOW, "features": FEATURES,
            "mean": s.mean_.tolist(), "scale": s.scale_.tolist(),
            "models": [OUT_NAME[k] for k in STATE["models"]] + (["chronos"] if STATE["chronos"] is not None else []),
            "configs": STATE["cfgs"], "errors": STATE["errors"]}


@app.get("/api/metrics")
def metrics():
    return STATE["metrics"]


# ------------------------------------------------------------------ Frontend
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")