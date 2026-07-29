# Runpod Serverless worker for Tremor — natural-language search over body-worn motion.
#
# Keep the IMAGE as small as possible: the Hub validator pod pulls at only ~8 MB/s, and startup
# time scales with image size. So don't bake the weights, download them on the first request
# (hf_transfer for speed), covered by tests.json's timeout. Slim base; torch's cu124 wheels bring
# the CUDA runtime. Tremor is STANDALONE (no fusion_embedding install). The frozen UniMTS encoder
# code (model.py::ST_GCN_18, torch+numpy only) is git-cloned to /UniMTS; its weights and the Qwen
# base download from the hub on first load.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    UNIMTS_REPO=/UniMTS

RUN apt-get update && apt-get install -y --no-install-recommends \
        git && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir \
        runpod numpy "transformers>=4.46" huggingface_hub hf_transfer accelerate \
        safetensors einops

RUN git clone --depth 1 https://github.com/xiyuanzh/UniMTS /UniMTS

COPY inference.py /inference.py
COPY .runpod/handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
