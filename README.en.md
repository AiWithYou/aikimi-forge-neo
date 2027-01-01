# Aikimi Forge Neo

English · [日本語](README.md)

**[v7.0.0](https://github.com/AiWithYou/aikimi-forge-neo/tree/v7.0.0)** · [Latest release v7.0.0](https://github.com/AiWithYou/aikimi-forge-neo/releases/tag/v7.0.0) · [Changelog (Japanese)](CHANGELOG.md)

<img src="assets/aikimi/pet.png" alt="Chibi Aikimi" width="112" align="right">

**A Windows-focused Forge Neo fork for image generation and editing, video with audio, music composition, and image or text evaluation in one WebUI.** It also provides model setup, high-resolution workflows, and image finishing tools.

[Setup](#setup) · [Features](#features) · [Local LoRAs](#using-local-loras) · [Updating](#updating) · [Troubleshooting](#troubleshooting)

## Features on the neo branch

- **Find a work and reuse its settings.** Search images, video and audio in [Gallery](docs/image-workspace.md). Use the arrow keys to compare works and their settings. In the prompt library (Alt+P), preview choices such as `{dawn|dusk}` and insert the result without changing the template. Favorites and saved prompts live under `config_states/aikimi_workspace/` in the data directory.
- **Check your setup and GPU.** Choose entries 1–12 in the setup hub and run `aikimi-setup.bat -Status` to check installation status. **Settings → Diagnostics** shows model counts and disk usage. Open Chibi Aikimi’s details to see which Studio owns the GPU and release idle models.
- **Choose a workspace.** Use SDXL, Anima 3.8B or Krea2 in the shared Forge interface. Nine dedicated Studios cover image generation and editing (H3 Image with P-H3 Image or MiniMax-H3-Image, MOSS Image, Ming Image, Qwen Image 2.1 and FLUX 3), video (MiniMax H3), speech (Irodori TTS), music (YuE2 Music) and evaluation (Clef).
- **Control generation and finishing.** Features from Forge Neo (`6d5aa3bc`) include transparent Anima output with a four-channel RGBA VAE, layout transfer from JSON Builder to MOSS Image, and step-wise LoRA strength. SolAttn, DeGrid, Spectrum, model-specific SLG, new X/Y/Z plot axes and the preset options `--disable-preset` and `--sort-preset` are also available. [Controls and supported configurations](docs/upstream-sync.md)
- **Use the lighter MiniMax H3 video stack and REST API.** The default `hybrid_w4` profile totals **33.80 GB** across 7 files (Hybrid W4A8 transformer, Vision-capable Qwen3-VL W4A8 text encoder, Lite INT8 input VAE + Sol INT8 output VAE, and mode-specific 8-step Turbo LoRAs), with conditioning reuse and optional silent MP4 output. An authenticated [video REST API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api) (`/sdapi/v1/h3-video/`) is also available for scripts and AI agents.

## Improvements on the neo branch

- **WebUI and model lists.** The WebUI opens faster and switches tabs more quickly. It also skips redundant work when loading LoRA and Textual Inversion lists.
- **Presets and checkpoints.** Switching presets in quick succession could save settings to the wrong preset. This is now fixed. Refreshing a single checkpoint card keeps the list in its original order.
- **Hires.fix and the API.** When you switch additional modules in Hires.fix, the high-resolution pass uses the newly selected text encoder to compute conditioning. In the txt2img and img2img APIs, setting `"disable_extra_networks": true` prevents LoRAs from the previous generation from carrying over.

## Setup

### Requirements

Prepare the following first. Run the commands below in PowerShell 7 (`pwsh`).

- Windows 11 (primary supported platform)
- An NVIDIA GPU and a driver compatible with CUDA 13.0
- Git, Python 3.13, PowerShell 7, and [uv](https://docs.astral.sh/uv/getting-started/installation/)

GPU memory and disk space for model downloads and conversion depend on the model. **YuE2 Music also requires Python 3.12.**

### 1. Clone the repository

The `neo` source is **about 13 MiB as a ZIP and 27 MiB unpacked**, including bundled files. Allow extra disk space for Git history, the Python environment, and model weights.

The command below fetches only the latest commit on `neo`. You can still update with `git pull`. Updating an existing clone preserves its downloaded Git history.

```powershell
git clone --depth 1 --branch neo https://github.com/AiWithYou/aikimi-forge-neo.git
cd aikimi-forge-neo
```

The guides load example images from GitHub when you view them. Compressed tokenizers for SDXL, Anima and Krea2 ship with the app and work offline.

### 2. Install the models you want

Open the setup hub and choose a number from the table. Model weights are downloaded separately.

```powershell
.\aikimi-setup.bat
```

| Hub no. | Model | Capabilities and interface | Alternative setup |
|---:|---|---|---|
| 1 | Krea2 | Image generation and 4K/8K workflows; open **Krea2** in the top navigation | — |
| 2 | [Anima 3.8B v1.1](extensions-builtin/anima-3-8b/README.md) | Image generation; open **Anima** in the top navigation | — |
| 3 | [MiniMax H3](extensions-builtin/minimax-h3-studio/README.md) | Generate video with optional audio from text, a start image, a pair of keyframes or reference images in **H3 Studio** or via the [video API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api). See also the [Orbit guide](docs/minimax-h3-orbit-lora.md). | Run setup in **H3 Studio → Runtime and models** (Hybrid W4A8, 33.80 GB) |
| 4 | [MiniMax-H3-Image](extensions-builtin/minimax-h3-studio/OFFICIAL_IMAGE_GUIDE.md) | Native generation at about 16 MP and editing with up to 16 input images | **H3 Image → MiniMax-H3-Image → 環境とモデルを準備** |
| 5 | [P-H3 Image](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md) | Image generation and editing with up to eight images in **H3 Image** | After launch, open **P-H3 Image → 準備を開く** |
| 6 | [Qwen Image 2.1](extensions-builtin/qwen-image21-studio/README.md) | Image generation, editing, transparent PNG, and outpainting | [`aikimi-qwen-image21-setup.bat`](aikimi-qwen-image21-setup.bat) |
| 7 | [FLUX 3 Image Klein](docs/flux3-klein.md) | Distilled/Base generation, editing with up to 10 references, bounding boxes, and separately installed optional prompt upsampling in **FLUX 3** | [`aikimi-flux3-klein-setup.bat`](aikimi-flux3-klein-setup.bat) |
| 8 | [MOSS-Image-SFT](docs/moss-image.md) | Natural-language, tag and JSON-layout generation, Hires.fix, image-to-image redraw, and up to 3 references with an edit-trained LoRA in **MOSS Image** | [`aikimi-moss-image-setup.bat`](aikimi-moss-image-setup.bat) |
| 9 | [Irodori TTS](docs/irodori-tts.md) | Japanese speech, caption-based voice design, and reference voice conditioning in **Irodori TTS** | [`aikimi-irodori-setup.bat`](aikimi-irodori-setup.bat) |
| 10 | [YuE2 Music](extensions-builtin/yue2-studio/README.md) | Music composition and ABC score editing in **YuE2 Music** | [`aikimi-yue2-setup.bat`](aikimi-yue2-setup.bat) → **1: Official Python** |
| 11 | [Clef / Clef-Flash](extensions-builtin/clef-studio/README.md) | Image, text, and JSON evaluation; image curation and per-criterion probabilities | [`aikimi-clef-setup.bat`](aikimi-clef-setup.bat) |
| 12 | [Ming Image 0.2 Studio](docs/ming-image.md) | Generate RGBA designs and edit with up to eight reference images. Use `vram24g_hq` for 24 GB GPUs and `vram16g_hq` for 16 GB GPUs | [`aikimi-ming-image-setup.bat --profile vram24g_hq`](aikimi-ming-image-setup.bat) |

To prepare P-H3, open **H3 Image → P-H3 Image → 準備を開く**, then select **環境とモデルを準備** in the WebUI. Its four standard model files total approximately 29.8 GB. The model and its outputs are subject to territorial restrictions; review the terms before publishing on social media. See the [guide and license conditions](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md).

### Using MiniMax H3 video in Aikimi Forge Neo

The **H3 Studio** tab and the [video REST API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api) (`/sdapi/v1/h3-video/`) generate video from text (`t2v`), a start image (`i2v`), start and end keyframes (`flf2v`), or 1–9 reference images (`ref2v`).

1. Install the runtime and weights with option 3 in `.\aikimi-setup.bat`, or in the WebUI under **H3 Studio → 実行環境とモデル → 環境とモデルを準備** (allow at least 15 GiB for the runtime and 33.80 GB for the weights).
2. Open **H3 Studio** and start from the default **864×480, 73 frames (24 fps, ~3.04 s)** with the **auto** preset.
3. Keep conditioning reuse enabled when iterating seeds on the same prompt and images, and turn off **音声を含める** (or set `include_audio: false` in the API) for silent MP4 output.

| Component | Default profile (`hybrid_w4`) | Size |
|---|---|---:|
| Diffusion model (DiT) | Hybrid W4A8 (boundary 25, shared FL2VA / Ref2VA) | 12.54 GB |
| Text encoder | Qwen3-VL 32B W4A8 g16 (Vision layers preserved) | 16.48 GB |
| Video VAE | LightVAE Lite INT8 (encode) + Sol VAE INT8 (decode) | 1.04 GB + 1.99 GB |
| Audio VAE | Audio VAE FP32 | 0.61 GB |
| 8-step Turbo LoRAs | FL Turbo v1.2 (`t2v`/`i2v`/`flf2v`) + Ref Turbo Fusion r32 (`ref2v`) | 0.34 GB + 0.82 GB |
| **Total** | **7 files (ComfyUI `9d14e332`, comfy-kitchen `0.2.45`)** | **33.80 GB** |

- The `auto` preset evaluates all 8 steps (`quality`) for `flf2v` keyframes and uses `fast` (5–6 actual evaluations) for other modes.
- To add the official mode-specific INT8 transformers as an optional profile, run `python tools/setup_minimax_h3.py --model-profile official_int8`. See the [acceleration and model guide (Japanese)](docs/minimax-h3-acceleration.md).
- Model weights and outputs are governed by the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (the EU, UK, US, and South Korea are excluded). [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) uses Apache-2.0 for code and MiniMax H3 terms for weights.

### MiniMax-H3-Image reference editing samples

Three edits of the same reference image change the lighting, composition, or medium. Generated on an RTX 3090 using INT8 weights, Euler / simple, 6 steps, and CFG 1.

| Night lighting | Portrait recomposition | Watercolor |
| --- | --- | --- |
| [![Night lighting](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/night.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/night.webp) | [![Portrait recomposition](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/portrait.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/portrait.webp) | [![Watercolor](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/watercolor.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/watercolor.webp) |

### Using Ming Image 0.2 in Aikimi Forge Neo

The **Ming Image** tab in Aikimi Forge Neo generates images with Ming Image 0.2 Design, edits with up to eight reference images, and saves transparent PNGs.

1. Install the model that fits your VRAM (option 12 in `.\aikimi-setup.bat`, or the setup command in the table below). The **モデルを準備** button in the tab also installs it.
2. Start the WebUI and open the **Ming Image** tab.
3. Under **モデルプロファイル**, choose "24GB 高画質 (Aikimi HQ)" (`vram24g_hq`, default) or "16GB 省メモリ高画質 (Aikimi HQ)" (`vram16g_hq`), enter a prompt, and press **生成**.

The [BF16 original](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) targets 80 GB-class GPUs. Aikimi publishes quantized versions on [Hugging Face](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant). **Pick one according to your GPU's VRAM.**

| GPU VRAM | Model | Diffusion model (DiT) | Text encoder | VAE | Total size | Setup command |
|---|---|---|---|---|---:|---|
| **24 GB or more** | `vram24g_hq` | 8/16-bit, 8.98 GB | MoE 5/6-bit, 17.50 GB | BF16, 0.26 GB | **about 26.7 GB** | `aikimi-ming-image-setup.bat --profile vram24g_hq` |
| **16 GB** | `vram16g_hq` | 8/16-bit, 6.50 GB | MoE 3/4-bit, 11.45 GB | BF16, 0.26 GB | **about 18.2 GB** | `aikimi-ming-image-setup.bat --profile vram16g_hq` |
| Reference: original | BF16 | 16-bit, 12.3 GB | 16-bit, about 40 GB | BF16, 0.25 GB | about 52.9 GB | — |

<details>
<summary>Sample images and metrics compared with the BF16 original</summary>

Bit widths vary per layer. Sensitive layers such as embeddings and the final layer stay in BF16. From left: BF16 original, `vram24g_hq`, `vram16g_hq` (512×512, 12 steps, same seed).

[![Ming Image 0.2 original vs quantized models (cover design)](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant/resolve/main/comparisons/final_vs_original_0.png)](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant)

| Example | `vram24g_hq` PSNR / SSIM | `vram16g_hq` PSNR / SSIM |
|---|---|---|
| Cover design (Japanese headline) | 30.74 dB / 0.984 | 25.06 dB / 0.937 |
| Portrait photo | 21.33 dB / 0.876 | 19.12 dB / 0.783 |
| Transparent sticker | 29.49 dB / 0.963 | 21.10 dB / 0.867 |
| Reference-image edit | 36.61 dB / 0.988 | 29.89 dB / 0.960 |

Higher values are closer to the original. `vram24g_hq` keeps composition, color, and text placement nearly identical in all four examples; `vram16g_hq` shows differences in fine texture. More images and metrics are on the [model card](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant).

</details>

The initial download and runtime setup or conversion can take time. Qwen defaults to the standard Q4_K_M model.

Anima is converted to INT8 on the GPU. After successful validation, the BF16 source is removed. To keep it, run `.\aikimi-setup.bat -Model anima38 -KeepSource`.

To add models or resume an interrupted BAT setup, close the WebUI and rerun the corresponding BAT file. P-H3 can also resume setup from their interfaces. Existing files are validated and reused. For compatible models you already have, see [Local models](docs/local-models.md). Qwen can install only the runtime and shared components without downloading the standard transformer.

<details>
<summary>Individual downloads, command-line setup, and additional options</summary>

To select a model directly:

```powershell
.\aikimi-setup.bat -Model anima38
```

Add `-DryRun -NoPause` to preview the planned actions without making changes.

If the runtime is already installed, these BAT files download model weights separately:

- Krea2: [download_krea2_int8_convrot_models.bat](download_krea2_int8_convrot_models.bat)
- Anima: [download_anima38_v11_int8_convrot_models.bat](download_anima38_v11_int8_convrot_models.bat) (requires a GPU)
- MiniMax H3: [download_minimax_h3_models.bat](download_minimax_h3_models.bat) / [optional mode-specific W4A8 models](download_minimax_h3_w4a8_models.bat)

Anima's individual download and conversion require a prepared Neo runtime and an NVIDIA GPU. The individual H3 BAT files do not install their dedicated runtimes.

Install the official full Qwen models (INT8 / W4A8 / BF16) with `.\aikimi-qwen-image21-setup.bat --official-full`. Install optional prompt rewriting with `.\aikimi-qwen-image21-setup.bat --prompt-rewriter-only`. See the [Qwen guide](extensions-builtin/qwen-image21-studio/README.md), [quantization guide](docs/w4a8.md), and [model installation guide](docs/model-installation.md).

Install [Official Qwen Image 2.1 Turbo](docs/qwen21-official-turbo.md) with `.\aikimi-qwen-image21-setup.bat --official-turbo-only`, then choose **Official Turbo · W4A8 / INT8 / BF16** in Qwen. Official Turbo recommends 8 steps; Viggle Turbo recommends 4. Steps remain editable. ControlNet combinations and strengths outside the recommended range are allowed; recommendations appear as nonblocking notices.

Preconverted Official Turbo [INT8](https://huggingface.co/Aikimi/Forge-Neo-Image-2.1-Turbo-INT8) and [W4A8](https://huggingface.co/Aikimi/Forge-Neo-Image-2.1-Turbo-W4A8) distributions are available on Hugging Face. See the [Official Turbo guide](docs/qwen21-official-turbo.md) for shared components, runtime requirements, and commands.

</details>

### 3. Launch and generate

1. Double-click `aikimi-launch.bat`. Use this file for everyday launches too.
2. When the log displays the URL, open [http://127.0.0.1:7861](http://127.0.0.1:7861) in a browser.
3. Open the desired interface, set generation parameters, and generate. The model links above lead to instructions and examples.

The default `LocalSafe` profile is accessible only from your PC. It does not automatically publish the WebUI to your LAN or the internet. The first launch also prepares the core libraries.

The app checks the GPU in its main process. Libraries for loading models, restoring faces and processing videos load on demand, so the first use of each feature can take some extra time.

<details>
<summary>Low VRAM, API, and LAN launch profiles</summary>

Select a profile from PowerShell:

```powershell
.\aikimi-launch.ps1 -Profile LowVRAM
```

| Profile | Purpose |
|---|---|
| `LocalSafe` | Normal use: WebUI and API on your PC only |
| `LocalAPI` | API only, on your PC |
| `LowVRAM` | Lower GPU memory environments |
| `RTX3090Recommended` | RTX 3090 |
| `Development` | Development and UI checks |
| `LANAuthenticated` | Authenticated access from other devices on your LAN |

For LAN access, create Git-ignored `secrets/gradio-auth.txt` and `secrets/api-auth.txt`, with one `username:password` pair per line. Internet access also requires TLS and firewall configuration. See [Connection and authentication](docs/security-model.md).

For personal settings when using `webui-user.bat`, create and edit this file:

```powershell
Copy-Item .\webui-user.example.bat .\webui-user.local.bat
```

</details>

## Features

### Image editing, expansion, and finishing

| Goal | Feature and guide |
|---|---|
| Expand an image | [Qwen Outpaint](extensions-builtin/qwen-image21-studio/README.md#outpaint補助): drag edges or corners to define the canvas; boundary width 0 preserves every original pixel |
| Edit masks and control images | [Qwen Image 2.1](extensions-builtin/qwen-image21-studio/README.md): boxed annotations, masks, and Fun ControlNet |
| Redraw at 4K / 8K | [HyperWeave](extensions-builtin/hyperweave/README.md); inferred details can change, and some features are experimental |
| Reduce grain | Extras → [Grain Cleaner](docs/grain-cleaner.md): CPU processing without an additional model |
| Make transparent PNGs | Extras → [Background removal](docs/background-removal.md): single images or batches |
| Adjust brightness or color variation | Color Flatten and color variation inspection in Extras, or [CD Tuner](docs/cd-tuner-negpip.md) during generation |

### Everyday controls

- Choose an image model from the top navigation and use the shared `txt2img` / `img2img` layout. Buttons at the top show LoRA, ControlNet, and other model options. Reference-based editors use their own editing controls. See the [shared image workspace guide (Japanese)](docs/image-workspace.md).
- Under **GPU / model retention**, choose the option that prioritizes consecutive generation to keep models loaded between jobs. Manual release is also available. See [Model retention](docs/model-retention.md).
- Click **Chibi Aikimi** to view progress and the queue. Drag it to move it, and use the top menu to toggle its visibility.

### Using local LoRAs

You can select a compatible full fine-tuned model in the shared Forge workspace and the P-H3 Image, MOSS Image, Qwen Image 2.1 and FLUX 3 Studios. H3 video, Clef, Irodori TTS and YuE2 also accept compatible models. A LoRA is separate data applied on top of a base model. Available formats, such as standard weights, INT8 and W4A8, and the required shared components depend on the model family. See [model and LoRA layout and supported formats (Japanese)](docs/local-models.md).

Place compatible LoRAs in the directories below. Some interfaces also accept a full path in the selector.

| Interface | Directory inside the project | How to apply |
|---|---|---|
| Forge `txt2img` / `img2img` | `models/Lora/` | Select in the LoRA combination control, or use `<lora:name:0.8>` |
| P-H3 Image | `models/MiniMax-H3/loras/` | **LoRA → 一覧を更新 → select**. Use `loras/` in the configured shared model directory if changed |
| Qwen Image 2.1 | `models/Qwen-Image-2.1/loras/` | **LoRA → Refresh → select multiple** |

Strength ranges from −2 to 2. A value of 0 disables the LoRA; × removes the selection. Do not specify the same LoRA in both the selector and prompt. Different model generations or formats may be incompatible. See [Supported formats and external paths](docs/local-models.md) and the [Qwen LoRA guide](extensions-builtin/qwen-image21-studio/README.md#追加lora).

For Qwen style, color, or lighting edits that preserve composition, prepare [Consistency LoRA](docs/qwen21-consistency-lora.md) from the LoRA panel. It downloads the standard 1500 variant and preserves existing selections and strengths. It may limit changes to pose.

Select a compatible local Qwen Image 2.1 GGUF or INT8 ConvRot transformer under **Checkpoint**. See [Local models](docs/local-models.md) for model folders, formats, and shared components.

<details>
<summary>Tag completion, acceleration, and advanced settings</summary>

For Danbooru-style tag suggestions, install [Tag Autocomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) and restart Neo. Tab accepts the first suggestion; Enter accepts a suggestion selected with the arrow keys.

```powershell
git clone https://github.com/DominikDoom/a1111-sd-webui-tagcomplete.git extensions/tag-autocomplete
```

- **Qwen extensions**: [Qwen Fun Acc (4-step)](docs/assets/qwen-image21-fun-acc/README.md) and [Fun ControlNet](docs/assets/qwen-image21-fun-controlnet/README.md).
- **MiniMax H3 details**: [Long-form generation](extensions-builtin/minimax-h3-studio/README.md#長尺生成), [acceleration](docs/minimax-h3-acceleration.md), [CLIP cache](docs/minimax-h3-clipcache.md), and [ControlNet](docs/minimax-h3-fun-control.md).
- **Quantization comparisons**: [INT8 / W4A8](docs/w4a8.md).
- **H3 Image (still images)**: See the [MiniMax-H3-Image guide](extensions-builtin/minimax-h3-studio/OFFICIAL_IMAGE_GUIDE.md) for native generation at about 16 MP and editing with up to 16 input images. See the [P-H3 Image guide](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md) for generation and editing with up to eight images.

</details>

## Updating

Close the WebUI, open PowerShell in the project directory, and run:

```powershell
git switch neo
git pull --ff-only origin neo
```

If your checkout uses an older repository URL, first run `git remote set-url origin https://github.com/AiWithYou/aikimi-forge-neo.git` once.

**For Qwen runtimes installed before September 24, 2026**, update the corresponding runtime before launching. Model weights do not need to be downloaded again.

```powershell
# Existing Qwen Image 2.1 installation
.\aikimi-qwen-image21-setup.bat --runtime-only
```

After any required updates, launch `aikimi-launch.bat`. Core dependencies are prepared during startup. Custom `TORCH_COMMAND` or `TORCH_INDEX_URL` settings take priority. See the [changelog](CHANGELOG.md) for version-specific notes.

If you installed Clef in a development build before v3.6.0, close the WebUI and run `.\aikimi-clef-setup.bat --runtime-only` to update its dedicated runtime. Existing quantized weights can be reused.

If you installed MOSS Image in v4.9.0, run setup once with your current precision settings to refresh file verification. For the default INT8 configuration, run `.\aikimi-moss-image-setup.bat`. Matching downloaded weights are verified and reused. See [precision options](docs/moss-image.md#導入) for BF16 or W4A8 installations.

When updating an existing MiniMax H3 installation (including the runtime shared with H3 Image), close the WebUI and run option 3 in `.\aikimi-setup.bat`, or run setup from **H3 Studio → 実行環境とモデル → 環境とモデルを準備**. This installs the updated runtime (`repositories/minimax-h3-9d14e332/ComfyUI`) and the 33.80 GB default model set while verifying and reusing matching files such as the audio VAE.

## Troubleshooting

For startup failures, model-loading errors, or insufficient GPU memory, see [Troubleshooting](docs/troubleshooting.md). **Diagnostics** in Settings reports your environment status.

For standard txt2img / img2img, turn off **Settings → Optimizations → Batch Cond/Uncond** to process positive and negative conditioning separately while preserving the image batch size. The default is ON.

Before sharing logs or generation parameters, check for passwords, personal directory paths, and prompts you do not want to publish.

<details>
<summary>Differences from Forge Neo and development documentation</summary>

This project is based on [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), with additional model Studios, setup tools, finishing features, and UI navigation.

Basic Krea2 and Anima support and quantized model loading are inherited from Forge. The default branch is `neo`. Version 7.0.0 incorporates selected features from upstream commit `6d5aa3bc0c9316a0764a4b61ea76835fb4d82fb1`. [Upstream integration](docs/upstream-sync.md).

- [Development environment and tests](CONTRIBUTING.md)
- [Architecture](docs/architecture.md)
- [API and security model](docs/security-model.md)
- [Reporting security issues](SECURITY.md)
- [Release checklist](docs/release-checklist.md)

Most detailed guides are currently in Japanese.

</details>

## License and usage terms

Code is licensed under [AGPL-3.0](LICENSE). Check each publisher's terms for models, VAEs, text encoders, LoRAs, and assets. Models and ComfyUI are the work of their respective developers. Sources and individual terms are listed in the feature guides and [Third-party notices](THIRD_PARTY_NOTICES.md).
