# ComfyUI-SonicBridge

Replace **`11.1 GB` `UMT5-XXL`** (Wan2.1 / Wan2.2) and **`5.2 GB` `Gemma-2-2B`** (Sana_Sprint_0.6B) inside ComfyUI with compact **bilingual EN+ZH (zero translator)** `SonicBridge` nodes from [`agentex-ai`](https://huggingface.co/agentex-ai).

> **No GPU / Want to try it online?** Generate bilingual images & videos instantly on **[img.8ez.co](https://img.8ez.co/?utm_source=comfyui&utm_medium=readme&utm_campaign=sonicbridge)** (powered by our compressed `SonicBridge` + `SLiM-Q` stack).

## Features
- **Saves `~11.1 GB` VRAM** on Wan2.1 / Wan2.2 workflows (skip `CLIPLoader` + `UMT5-XXL` completely!).
- **Native English & Chinese prompts** with zero external translation step (`EN↔ZH` cosine **`0.9925–0.9943`**).
- **2 nodes only:**
  - `SonicBridge Text Encode (EN/ZH)` → outputs standard ComfyUI `CONDITIONING`
  - `SonicBridge Wan Static Negative (0 ms)` → returns cached static negative embedding in `0 ms`
- **Auto-download** from HuggingFace (`ckpt_path = auto`), or point directly to a local `.pt` file.

## Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/agentex-ai/ComfyUI-SonicBridge.git
pip install -r ComfyUI-SonicBridge/requirements.txt
```
Restart ComfyUI and search for **`SonicBridge`** under `conditioning/SonicBridge`.

## Models (Apache-2.0)
- [`agentex-ai/SonicBridge-Wan`](https://huggingface.co/agentex-ai/SonicBridge-Wan) (`bridge_harrier06b.pt`, `bridge_e5.pt`)
- [`agentex-ai/SonicBridge-Sana`](https://huggingface.co/agentex-ai/SonicBridge-Sana) (`bridge_nano.pt` + `nano_vocab_map.json`, `bridge_e5.pt`)
