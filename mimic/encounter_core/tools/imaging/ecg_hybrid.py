"""Hybrid ECG readout: NeuroKit2 intervals + frozen ECGFounder top-k conditions.

Does not return the MIMIC machine-cart report (eval GT stays hidden).
"""

from __future__ import annotations

import os
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from encounter_core.paths import AGENTS_ROOT
from encounter_core.tools.imaging.ecg_founder.labels import (
    ECGFOUNDER_LABELS,
    FOUNDER_TO_EVAL_TAXONOMY,
)

STANDARD_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
TARGET_FS = 500
TARGET_SAMPLES = 5000  # 10 s @ 500 Hz (ECGFounder config.json)
_MODEL_LOCK = threading.Lock()
_MODEL: Any = None
_MODEL_DEVICE: str | None = None
_MODEL_ERROR: str | None = None


def _checkpoint_path() -> Path:
    env = (os.environ.get("ECGFOUNDER_CHECKPOINT") or "").strip()
    if env:
        return Path(env).expanduser()
    # Default: <repo>/models/ECGFounder/12_lead_ECGFounder.pth (download from the
    # ECGFounder release; set ECGFOUNDER_CHECKPOINT to use another location).
    return AGENTS_ROOT / "models" / "ECGFounder" / "12_lead_ECGFounder.pth"


def _norm_lead(name: str) -> str:
    n = (name or "").strip().upper().replace(" ", "")
    n = n.replace("AUGMENTE", "").replace("AUGMENTED", "")
    aliases = {
        "AVR": "AVR",
        "AVL": "AVL",
        "AVF": "AVF",
        "AI": "I",
        "AII": "II",
        "AIII": "III",
    }
    return aliases.get(n, n)


def _lead_index_map(sig_names: list[str]) -> dict[str, int]:
    return {_norm_lead(n): i for i, n in enumerate(sig_names)}


def _stack_12_leads(sig: np.ndarray, sig_names: list[str]) -> np.ndarray:
    """Return array (12, T) in STANDARD_LEADS order; missing leads are zeros."""
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D WFDB signal, got {sig.shape}")
    # wfdb p_signal is (n_samples, n_leads)
    if sig.shape[0] < sig.shape[1]:
        sig = sig.T
    idx = _lead_index_map(list(sig_names))
    t = sig.shape[0]
    out = np.zeros((12, t), dtype=np.float64)
    for i, lead in enumerate(STANDARD_LEADS):
        j = idx.get(lead)
        if j is None:
            continue
        out[i] = np.asarray(sig[:, j], dtype=np.float64)
    return out


def _resample_to_founder(leads: np.ndarray, fs: float) -> np.ndarray:
    """(12, T_in) @ fs → (12, 5000) spanning 10 s at 500 Hz."""
    fs = float(fs or TARGET_FS)
    n_in = leads.shape[1]
    duration = n_in / fs
    target_dur = TARGET_SAMPLES / TARGET_FS
    n_keep = int(round(min(duration, target_dur) * fs))
    n_keep = max(n_keep, 2)
    clipped = leads[:, :n_keep]
    t_old = np.linspace(0.0, n_keep / fs, num=n_keep, endpoint=True)
    t_new = np.linspace(0.0, min(n_keep / fs, target_dur), num=TARGET_SAMPLES, endpoint=True)
    resampled = np.zeros((12, TARGET_SAMPLES), dtype=np.float64)
    for i in range(12):
        resampled[i] = np.interp(t_new, t_old, clipped[i])
    return resampled


def _zscore(leads: np.ndarray) -> np.ndarray:
    mu = float(np.mean(leads))
    sd = float(np.std(leads)) + 1e-8
    return (leads - mu) / sd


def _interval_around_r(
    rpeaks: np.ndarray,
    start_pts: np.ndarray,
    end_pts: np.ndarray,
    fs: float,
    *,
    lo_ms: float,
    hi_ms: float,
) -> float | None:
    """For each R peak, latest start ≤ R and earliest end ≥ R, median duration."""
    if rpeaks.size == 0:
        return None
    vals = []
    for r in rpeaks:
        before = start_pts[start_pts <= r] if start_pts.size else np.array([], dtype=int)
        after = end_pts[end_pts >= r] if end_pts.size else np.array([], dtype=int)
        if before.size == 0 or after.size == 0:
            continue
        dur = (int(after[0]) - int(before[-1])) / fs * 1000.0
        if lo_ms <= dur <= hi_ms:
            vals.append(dur)
    if not vals:
        return None
    return float(np.median(vals))


def _clean_peak_list(raw: Any, n: int) -> np.ndarray:
    if raw is None:
        return np.array([], dtype=int)
    arr = np.asarray(raw)
    out = []
    for v in arr.ravel():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= i < n:
            out.append(i)
    return np.array(out, dtype=int)


@contextmanager
def _silence_neurokit_pandas():
    """NeuroKit2 0.2.x uses inplace chained assignment, which pandas CoW rejects."""
    import pandas as pd

    old_cow = getattr(pd.options.mode, "copy_on_write", None)
    old_chained = pd.options.mode.chained_assignment
    cats: list[type] = [FutureWarning]
    chained_err = getattr(pd.errors, "ChainedAssignmentError", None)
    if isinstance(chained_err, type) and issubclass(chained_err, Warning):
        cats.append(chained_err)
    try:
        if old_cow is not None:
            pd.options.mode.copy_on_write = False
        pd.options.mode.chained_assignment = None
        with warnings.catch_warnings():
            for cat in cats:
                warnings.filterwarnings("ignore", category=cat)
            warnings.filterwarnings("ignore", message=r".*chained assignment.*")
            warnings.filterwarnings("ignore", module=r"neurokit2(\.|$)")
            yield
    finally:
        if old_cow is not None:
            pd.options.mode.copy_on_write = old_cow
        pd.options.mode.chained_assignment = old_chained


def compute_neurokit_metrics(leads: np.ndarray, fs: float) -> dict[str, Any]:
    """Deterministic intervals from lead II (fallback: first non-zero lead)."""
    import neurokit2 as nk

    fs = float(fs)
    lead_ii = leads[1]
    if not np.any(np.abs(lead_ii) > 1e-12):
        for row in leads:
            if np.any(np.abs(row) > 1e-12):
                lead_ii = row
                break

    with _silence_neurokit_pandas():
        signals, info = nk.ecg_process(lead_ii, sampling_rate=fs)
    rpeaks = _clean_peak_list(info.get("ECG_R_Peaks"), len(lead_ii))
    hr = None
    rr_s = None
    if len(rpeaks) >= 2:
        rr = np.diff(rpeaks) / fs
        rr = rr[(rr > 0.25) & (rr < 3.0)]
        if len(rr):
            rr_s = float(np.median(rr))
            hr = 60.0 / rr_s
    rate_col = signals.get("ECG_Rate") if hasattr(signals, "get") else None
    if hr is None and rate_col is not None:
        rates = np.asarray(rate_col, dtype=float)
        rates = rates[np.isfinite(rates) & (rates > 20) & (rates < 250)]
        if len(rates):
            hr = float(np.median(rates))

    waves = {}
    try:
        with _silence_neurokit_pandas():
            _, waves = nk.ecg_delineate(
                lead_ii, rpeaks, sampling_rate=fs, method="dwt", show=False
            )
    except Exception as exc:  # noqa: BLE001
        waves = {"_error": str(exc)}

    def col(key: str) -> np.ndarray:
        return _clean_peak_list(waves.get(key) if isinstance(waves, dict) else None, len(lead_ii))

    p_on = col("ECG_P_Onsets")
    r_on = col("ECG_R_Onsets")
    r_off = col("ECG_R_Offsets")
    t_off = col("ECG_T_Offsets")
    q_pk = col("ECG_Q_Peaks")
    s_pk = col("ECG_S_Peaks")

    qrs_start = r_on if r_on.size else q_pk
    qrs_end = r_off if r_off.size else s_pk
    pr = _interval_around_r(rpeaks, p_on, rpeaks, fs, lo_ms=80, hi_ms=400)
    qrs = _interval_around_r(rpeaks, qrs_start, qrs_end, fs, lo_ms=60, hi_ms=220)
    if qrs is None:
        qrs = _interval_around_r(rpeaks, q_pk, s_pk, fs, lo_ms=60, hi_ms=220)
    qt = _interval_around_r(
        rpeaks, qrs_start if qrs_start.size else q_pk, t_off, fs, lo_ms=250, hi_ms=600
    )
    qtc = None
    if qt is not None and rr_s and rr_s > 0:
        qtc = float((qt / 1000.0) / np.sqrt(rr_s) * 1000.0)  # Bazett, ms
        if not (300.0 <= qtc <= 600.0):
            qtc = None

    axis = _qrs_axis_degrees(leads, rpeaks, fs)
    return {
        "heart_rate_bpm": hr,
        "pr_interval_ms": pr,
        "qrs_duration_ms": qrs,
        "qt_interval_ms": qt,
        "qtc_bazett_ms": qtc,
        "qrs_axis_deg": axis,
        "n_r_peaks": int(len(rpeaks)),
        "sampling_rate_hz": fs,
    }


def _qrs_axis_degrees(leads: np.ndarray, rpeaks: np.ndarray, fs: float) -> float | None:
    """Mean frontal QRS axis from leads I and aVF net amplitude around R peaks."""
    if rpeaks.size == 0:
        return None
    lead_i = leads[0]
    lead_avf = leads[5]
    win = max(int(0.04 * fs), 4)
    nets_i = []
    nets_avf = []
    n = lead_i.shape[0]
    for r in rpeaks:
        a, b = max(0, r - win), min(n, r + win)
        seg_i = lead_i[a:b]
        seg_f = lead_avf[a:b]
        if seg_i.size < 3:
            continue
        nets_i.append(float(np.max(seg_i) + np.min(seg_i)))
        nets_avf.append(float(np.max(seg_f) + np.min(seg_f)))
    if not nets_i:
        return None
    x, y = float(np.median(nets_i)), float(np.median(nets_avf))
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return None
    return float(np.degrees(np.arctan2(y, x)))


def _build_founder_model(device: str):
    from encounter_core.tools.imaging.ecg_founder.net1d import Net1D

    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=len(ECGFOUNDER_LABELS),
        return_features=True,
    )
    ckpt = _checkpoint_path()
    if not ckpt.is_file():
        raise FileNotFoundError(f"ECGFounder weights not found: {ckpt}")
    payload = torch_load(ckpt, device)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(state, strict=False)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.to(device)
    return model


def torch_load(path: Path, device: str):
    import torch

    kwargs: dict[str, Any] = {"map_location": device}
    try:
        return torch.load(path, **kwargs, weights_only=False)
    except TypeError:
        return torch.load(path, **kwargs)


def _resolve_device() -> str:
    env = (os.environ.get("ECGFOUNDER_DEVICE") or "").strip()
    if env:
        return env
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_founder_model():
    global _MODEL, _MODEL_DEVICE, _MODEL_ERROR
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL, _MODEL_DEVICE, None
        if _MODEL_ERROR:
            return None, None, _MODEL_ERROR
        try:
            import torch  # noqa: F401

            device = _resolve_device()
            _MODEL = _build_founder_model(device)
            _MODEL_DEVICE = device
            return _MODEL, device, None
        except Exception as exc:  # noqa: BLE001
            _MODEL_ERROR = str(exc)
            return None, None, _MODEL_ERROR


def run_ecgfounder(leads_12xT: np.ndarray, fs: float, top_k: int = 5) -> dict[str, Any]:
    import torch

    model, device, err = _get_founder_model()
    if model is None:
        return {"error": err or "ECGFounder unavailable", "top": []}

    x = _zscore(_resample_to_founder(leads_12xT, fs))
    tensor = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
    if device and device != "cpu":
        tensor = tensor.to(device)
    with torch.no_grad():
        logits, features = model(tensor)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
        feat = features[0].detach().cpu().numpy()
    k = min(top_k, len(ECGFOUNDER_LABELS))
    order = np.argsort(-probs)[:k]
    top = [
        {
            "label": ECGFOUNDER_LABELS[int(i)],
            "probability": float(probs[int(i)]),
            "logit": float(logits[0, int(i)].detach().cpu()),
        }
        for i in order
    ]
    return {
        "top": top,
        "embedding_dim": int(feat.size),
        "device": device,
        "checkpoint": str(_checkpoint_path()),
        "error": None,
    }


def _fmt_num(value: Any, unit: str, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "unavailable"
    return f"{float(value):.{digits}f} {unit}"


def format_hybrid_markdown(
    metrics: dict[str, Any],
    founder: dict[str, Any],
    *,
    waveform_stem: str,
) -> str:
    lines = [
        "# ECG tracing summary",
        "Derived from the 12-lead waveform only. This is **not** the official machine cart report.",
        "",
        "## Measurements (NeuroKit2)",
        f"- Heart rate: {_fmt_num(metrics.get('heart_rate_bpm'), 'bpm')}",
        f"- PR interval: {_fmt_num(metrics.get('pr_interval_ms'), 'ms')}",
        f"- QRS duration: {_fmt_num(metrics.get('qrs_duration_ms'), 'ms')}",
        f"- QT interval: {_fmt_num(metrics.get('qt_interval_ms'), 'ms')}",
        f"- QTc (Bazett): {_fmt_num(metrics.get('qtc_bazett_ms'), 'ms')}",
        f"- Frontal QRS axis: {_fmt_num(metrics.get('qrs_axis_deg'), 'degrees')}",
        f"- R peaks used: {metrics.get('n_r_peaks', 'unavailable')}",
        f"- Native sampling rate: {_fmt_num(metrics.get('sampling_rate_hz'), 'Hz', 0)}",
        "",
        "## ECGFounder condition scores (pretrained 150-class head, sigmoid)",
    ]
    if founder.get("error") and not founder.get("top"):
        lines.append(f"- Model unavailable: {founder['error']}")
    else:
        lines.append(
            "Likely waveform conditions (frozen 12-lead encoder, sigmoid scores; not a cart report)."
        )
        for i, row in enumerate(founder.get("top") or [], start=1):
            label = row["label"]
            # Labels only: the "(aligned finding: ...)" tag mapped them onto the eval
            # taxonomy, and echo/CXR readouts carry no such hints.
            lines.append(f"{i}. **{label}** — {row['probability']:.3f}")
    # The "How to use this readout ... must state the ECG findings ... do not submit only
    # an admission diagnosis" paragraph was removed: the readout reports what was
    # measured and leaves the physician's write-up alone, like the echo and CXR readers.
    lines.extend(["", f"_source stem:_ `{waveform_stem}`"])
    return "\n".join(lines)


def assert_ecg_hybrid_ready() -> None:
    """Fail before a 30-case run if WFDB / NeuroKit2 / weights are missing."""
    missing: list[str] = []
    try:
        import wfdb  # noqa: F401
    except ImportError:
        missing.append("wfdb (pip install wfdb)")
    try:
        import pywt  # noqa: F401
    except ImportError:
        missing.append("PyWavelets (pip install PyWavelets)  # neurokit2 DWT needs `import pywt`)")
    try:
        import neurokit2  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        missing.append(
            f"neurokit2 ({exc}; pip install 'neurokit2>=0.2.9,<0.2.12' PyWavelets)"
        )
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")
    ckpt = _checkpoint_path()
    if not ckpt.is_file():
        missing.append(f"ECGFounder weights at {ckpt} (or set ECGFOUNDER_CHECKPOINT)")
    if missing:
        raise SystemExit(
            "ECG hybrid readout is not ready:\n  - "
            + "\n  - ".join(missing)
            + "\nInstall deps then re-run; otherwise every read_ecg will fail."
        )


def interpret_wfdb_stem(stem: str, *, top_k: int = 5) -> dict[str, Any]:
    import wfdb

    path = stem
    if path.lower().endswith((".hea", ".dat")):
        path = str(Path(path).with_suffix(""))
    rec = wfdb.rdrecord(path)
    sig = np.asarray(rec.p_signal)
    names = list(rec.sig_name)
    fs = float(rec.fs or TARGET_FS)
    leads = _stack_12_leads(sig, names)

    metrics_error = None
    try:
        metrics = compute_neurokit_metrics(leads, fs)
    except Exception as exc:  # noqa: BLE001
        metrics_error = str(exc)
        metrics = {
            "heart_rate_bpm": None,
            "pr_interval_ms": None,
            "qrs_duration_ms": None,
            "qt_interval_ms": None,
            "qtc_bazett_ms": None,
            "qrs_axis_deg": None,
            "n_r_peaks": 0,
            "sampling_rate_hz": fs,
        }

    try:
        founder = run_ecgfounder(leads, fs, top_k=top_k)
    except Exception as exc:  # noqa: BLE001
        founder = {"error": str(exc), "top": []}

    if metrics_error:
        metrics["error"] = metrics_error

    content = format_hybrid_markdown(metrics, founder, waveform_stem=path)
    if metrics_error:
        content += f"\n\n_NeuroKit2 note:_ {metrics_error}"
    return {
        "content": content,
        "metrics": metrics,
        "founder": founder,
        "mode": "hybrid",
    }
