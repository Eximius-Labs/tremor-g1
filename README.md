# Tremor-G1 — Unitree G1 motion embedding

Tremor-G1 is the **Unitree G1-specialized** motion head of
[Tremor](https://www.runpod.io/console/hub/Eximius-Labs/tremor), the inertial (IMU) sense
pack for [fusion-embedding-2](https://huggingface.co/EximiusLabs/fusion-embedding-2-2b-preview).
It loads the G1-tuned projector (the `g1` subfolder of the same Hugging Face repo) for maximum
in-domain accuracy on the Unitree G1 humanoid. A short window of the robot's 3-axis
accelerometer motion is placed at one joint of a frozen [UniMTS](https://github.com/xiyuanzh/UniMTS)
ST-GCN encoder, which outputs a 512-d motion feature; the G1 projector maps that into the
fusion-embedding text space (the frozen Qwen3-VL-Embedding-2B hidden dim). Motion and text land
in the same L2-normalized 2048-d space, so the humanoid's motion becomes searchable in plain
language.

[![Deploy on RunPod](https://api.runpod.io/badge/Eximius-Labs/tremor-g1)](https://www.runpod.io/console/hub/Eximius-Labs/tremor-g1)

## What you get

- G1-specialized motion embeddings from `EximiusLabs/fusion-embedding-2-tremor` (`g1` head).
- Text embeddings in the same space, so language queries retrieve motion windows and back.
- OpenAI-shaped responses.

## Call examples

Embed a motion window (a `[3, T]` accelerometer array, any length or sample rate):

```json
{ "input": { "motion": [[0.1, 0.2, "..."], [0.0, -0.1, "..."], [9.8, 9.7, "..."]] } }
```

Embed a text query (a single string, or a list):

```json
{ "input": { "text": "walking upstairs" } }
```

Response:

```json
{
  "object": "list",
  "model": "EximiusLabs/fusion-embedding-2-tremor",
  "dim": 2048,
  "data": [ { "object": "embedding", "index": 0, "embedding": [ 0.01, -0.02, "..." ] } ]
}
```

Cosine similarity between a motion vector and a text vector scores the match; both are
already L2-normalized, so a dot product is the cosine.

## General base vs. G1 head

This is the per-fleet **G1 head**, tuned for the Unitree G1 and best when you deploy on that
platform. For any sensor or unseen dataset (zero-shot), use the general base,
[tremor](https://www.runpod.io/console/hub/Eximius-Labs/tremor). Specializing a head raises
in-domain accuracy but does not improve cross-dataset transfer; the two do different jobs.
