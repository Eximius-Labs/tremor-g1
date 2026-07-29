"""Runpod Serverless handler: natural-language motion search, Unitree G1-specialized (Tremor-G1).

Tremor-G1 is the G1 head of Tremor: it loads the Unitree G1-specialized projector (subfolder
"g1") from the same Hugging Face repo. It maps a short window of 3-axis accelerometer motion
into the fusion-embedding text
space (the frozen Qwen3-VL-Embedding-2B hidden dim), so a stream of inertial motion becomes
retrievable with plain-language activity queries. A frozen UniMTS ST-GCN encoder produces a
512-d motion feature; a small trained projector maps it to the 2048-d text space. Motion and
text embeddings are L2-normalized and compared by cosine. The model loads lazily on the first
request (warmed in the background at boot); weights download on first load. Response follows
the OpenAI embeddings shape.

Request (motion): {"input": {"motion": [[...], [...], [...]]}}   (a [3, T] accelerometer array)
Request (text):   {"input": {"text": "walking upstairs"}}        (list of strings also works, 'input' too)
Response:         {"object": "list", "model": "EximiusLabs/fusion-embedding-2-tremor",
                   "dim": D, "data": [{"object": "embedding", "index": i, "embedding": [...]}]}
"""
import os
import sys
import threading

sys.path.insert(0, "/")  # so `from inference import TremorEmbedder` resolves to /inference.py

import numpy as np
import runpod

from inference import TremorEmbedder

MODEL_REPO = os.environ.get("MODEL_REPO", "EximiusLabs/fusion-embedding-2-tremor")
MODEL_REVISION = os.environ.get("MODEL_REVISION") or None
SUBFOLDER = os.environ.get("SUBFOLDER", "g1")
UNIMTS_REPO = os.environ.get("UNIMTS_REPO", "/UniMTS")

_model = None
_model_lock = threading.Lock()


def _get_model():
    # Double-checked lock: the background warm thread and the first request can both call this.
    # Loading a transformers model onto CUDA from two threads at once can deadlock, so serialize.
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = TremorEmbedder.from_pretrained(
                    MODEL_REPO, device="cuda", revision=MODEL_REVISION,
                    unimts_repo=UNIMTS_REPO, subfolder=SUBFOLDER,
                )
    return _model


def handler(event):
    job_input = event.get("input") or {}
    # Tolerate a nested {"input": {...}} envelope (some callers / test harnesses double-wrap).
    if (isinstance(job_input.get("input"), dict)
            and not any(k in job_input for k in ("motion", "text"))):
        job_input = job_input["input"]
    motion = job_input.get("motion")
    text = job_input.get("text", job_input.get("input"))   # 'input' kept as a text alias
    try:
        model = _get_model()
    except Exception as e:  # noqa: BLE001
        return {"error": f"model load failed: {e}"}
    try:
        if motion is not None:
            accel = np.asarray(motion, dtype="float32")    # expects shape [3, T]
            vec = model.embed_motion(accel).numpy()
            data = [{"object": "embedding", "index": 0, "embedding": vec.tolist()}]
        elif text is not None:
            texts = text if isinstance(text, list) else [text]
            vecs = np.vstack([model.embed_text(t).numpy() for t in texts])
            data = [{"object": "embedding", "index": i, "embedding": vecs[i].tolist()}
                    for i in range(len(texts))]
        else:
            return {"error": "provide 'motion' (a [3, T] accelerometer array), "
                             "or 'text' (string or list)"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    return {"object": "list", "model": MODEL_REPO, "dim": len(data[0]["embedding"]), "data": data}


def _safe_warm():
    try:
        _get_model()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    # Warm the model in the background so it is ready (or nearly so) by the time the first
    # job arrives, without blocking worker readiness. Weights download on first load, so this
    # hides the download behind boot. _get_model() is lock-guarded, so a request that arrives
    # mid-warm waits for the same load instead of racing a second one.
    threading.Thread(target=_safe_warm, daemon=True).start()
    runpod.serverless.start({"handler": handler})
