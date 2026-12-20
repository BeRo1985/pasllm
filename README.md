> [!IMPORTANT]
> The primary repository has moved to [git.rosseaux.net/BeRo1985/pasllm](https://git.rosseaux.net/BeRo1985/pasllm).
> This GitHub repository is kept up-to-date via push mirroring.

# PasLLM

A local inference engine for language models, music and image generation, written in Object Pascal.

## Overview

PasLLM is a native Pascal implementation for running LLMs locally with optimized quantization and inference capabilities. It supports multiple model architectures and features advanced 4-bit quantization formats for efficient model deployment.

Inference runs on the CPU, on a Vulkan compute device, or on an Apple GPU through Metal. The graph planner can place a suffix of the transformer layers on the GPU and run the remaining layers on the CPU.

## Features

- **Pure Object Pascal** - No Python or external dependencies for inference
- **Cross-Platform** - Compatible with Delphi ≥11.2 and FreePascal ≥3.3.1
- **Multiple Architectures** - Support for Llama, Qwen, Phi, Gemma, Mixtral, and more
- **Image generation and editing** - Generate images from text, edit a reference image, repaint a masked region or split an image into transparent layers. [Image CLI and Pascal API](#generate-and-edit-images)
- **Native image codecs** - BMP, PNG (8 and 16 bits per channel), JPEG (baseline and progressive) and QOI decoders and encoders in Pascal, plus PBM/PGM/PPM and PAM, for image input to the language models and for generated images. [Image files](#image-files)
- **Native audio codecs** - WAV, AIFF, FLAC, MP3, Ogg Vorbis and Ogg Opus decoders and encoders in Pascal, with WAV and AIFF metadata and a sinc resampler, for audio input to the language models and for generated music. [Audio files](#audio-files)
- **Advanced Quantization** - Custom Q4*NL formats (Q40NL, Q41NL, Q42NL, Q43NL) with superior tail reconstruction
- **Optimized Performance** - Native Pascal implementation with platform-specific optimizations
- **CLI and GUI** - Both command-line interface and visual applications (FMX, VCL, LCL)

## Quantization Formats

PasLLM implements several custom 4-bit and 8-bit quantization formats designed for optimal quality/size tradeoff:

- **Q40NL** - 4.5 bits/weight with non-linear decode (often better than Q40) 
- **Q41NL** - Alternative non-linearity with increased tail emphasis
- **Q42NL** - Enhanced variant with improved reconstruction
- **Q43NL** - Advanced format with multiple optimization methods (gradient, coarse-fine, grid)
- **Q40** - 4 bits/weight standard quantization (matches llama.cpp Q4_0 quality)
- **Q80** - 8-bit quantization for higher quality (matches llama.cpp Q8_0 quality)
- **Q3F8** - 8x 3 bits weights + 1x 8-bit float FP8 scale per block for 4-bits/weight efficiency
- **FP8** - 8-bit floating point support
- **FP16** - 16-bit floating point support
- **BF16** - Brain Floating Point 16-bit support (basically truncated 32-bit float where the lower 16 bits are cut)
- **FP32** - Standard 32-bit floating point support (for reference and testing)

These formats achieve 99.5-99.97% of full precision quality while maintaining compact model sizes.

## Supported Models

Pre-quantized models are available at [https://mega.nz/folder/krcgHCpZ#0tjLqup_Hc4THWC9itDrTg](https://mega.nz/folder/krcgHCpZ#0tjLqup_Hc4THWC9itDrTg), which must be placed in the `bin/models/` directory. The PasLLM format covers these architectures:

- **Llama** - 3/3.1/3.2 (1B, 3B, 8B variants, including abliterated/uncensored)
- **Qwen 2.5** - 0.5B, 1.5B, 3B, 7B Instruct
- **Qwen 3** - 0.6B, 1.7B, 4B, 8B, 14B, 32B (including thinking/coder/abliterated variants, 30B MoE models)
- **Phi-3** - Mini, Medium (4K context)
- **Gemma** - 1.1 (2B), Gemma 2, Gemma 3
- **SmolLM 2** - 135M, 360M, 1.7B
- **SmolLM 3** - 3B
- **Mixtral** - 8x7B Instruct
- **EuroMoE** - 2.6B (0.6B active)
- **Apertus** - 8B
- **SimpleChat** - 4B, 14B
- **DeepSeek** - R1 distilled variants
- **TinyLlama** - 1.1B Chat

The CLI also opens Hugging Face SafeTensors directories of Llama, Mistral, Mixtral, Qwen 2 and 2.5, Qwen 3, Qwen 3 MoE and SmolLM 3, as well as GGUF files of Llama, Qwen 2 and Qwen 3. It converts them to the PasLLM format and caches the result beside the source.

These models load directly from Hugging Face SafeTensors directories or GGUF files, without conversion:

- **Qwen3.5** - 4B, 9B (text and images) [Inputs and CLI examples](#compact-chat-models)
- **Qwen3.5, Qwen3.6, Qwen3.8** - dense 27B; Qwen3.5 and Qwen3.6 35B-A3B; Qwen3.8-Flash-Next (text and images) [Placement and examples](#qwen-hybrid-and-inkling-text-and-image-models)
- **Qwen4-35B-A3B** supports text, images, reasoning and tool calls. [Checkpoint formats and usage](#qwen-hybrid-and-inkling-text-and-image-models)
- **Inkling** - 2 Mini (text and images)
- **Ministral 3** - 3B Instruct 2512 (text and images)
- **Liquid LFM3** - 1.7B (text)
- **Gemma 4** - E4B-it (text, images and audio)

`pasllmimage` and the Pascal image API render **Z-Image** (regular and Turbo), **Qwen-Image** (including Edit, Layered and 2.1), **FLUX.3** (Klein Base and Klein), **MOSS-Image** (Base and SFT) and **Stable Diffusion** (1.x, 2.x, XL, 3 and 3.5). [Checkpoint formats and inputs for each engine](#generate-and-edit-images)

`pasllmmusic` and the Pascal music API render these models:

- **ACE-Step 1.5** - Turbo, XL-Base, XL-SFT [Setup](#generate-music-with-ace-step)
- **YuE2** - 3B with its stereo decoder [Setup](#generate-music-with-yue2)
- **HeartMuLa** - oss-3B, and **MuLaCover** with MIDI melody, chords and drums [Setup](#generate-vocals-with-heartmula-and-mulacover)
- **MiniMax Music 3** [Setup](#generate-vocals-with-minimax-music-3)
- **Stable Audio 3** - Small Music Base [Setup](#generate-an-instrumental-with-stable-audio-3)

The unit `PasLLM.Arch.HTDemucs` separates music into stems with HTDemucs-ft for Pascal hosts.
[`pasllmseparate` and `PasLLM.Arch.DeFormer`](#separate-music-with-deformer) split a recording into
twelve instrument families with DeFormer.

## Quick Start

### Command Line Interface

```bash
# Run inference with a quantized model
./bin/pasllmcli -model=bin/models/qwen2.5_0.5b_instruct_q40nl.safetensors

# Generate with half of the transformer layers on Vulkan
./bin/pasllmcli generate --model=bin/models/smollm2_135m_instruct_q80.safetensors \
  --backend=vulkan --device-layers=half --prompt="A short story" --steps=32 --quit-after-prompt

# Download a model repository from Hugging Face
./bin/pasllmcli download HuggingFaceTB/SmolLM2-135M-Instruct --include="*.json,*.safetensors" \
  --output=bin/models/smollm2-135m-instruct
```

`download` resumes an interrupted file and checks each file against the SHA-256 or Git blob ID that the Hub lists before it replaces the local copy. Gated repositories need an access token in `HF_TOKEN`. Downloads need a server that supports TLS 1.3.

The CLI accepts a native model file, a supported GGUF file or a local Hugging Face model directory. Qwen hybrid, Inkling, Ministral 3, Liquid LFM3 and Gemma 4 E4B read the source weights directly. The conversion path for older architectures caches its output beside the source. The LCL, VCL and FMX applications discover these sources in the `models` directory beside the executable.

To use checkpoints stored elsewhere, create a UTF-8 text file named `models.paths` beside the desktop executable. Each line maps a dropdown name to a checkpoint file or Hugging Face model directory. Relative paths start at the folder containing `models.paths`. For a split GGUF, point to the first shard. The selector checks for all sibling shards and skips image projectors. Keep the dropdown name when moving a checkpoint so saved chats can find it again.

```text
Qwen3.8 Flash-Next (IQ2_XS)=/mnt/models/Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf
Inkling 2 Mini=../checkpoints/Inkling-2-Mini
Liquid LFM3-1.7B=../checkpoints/LFM3-1.7B-Q4_K_M.gguf
```

In the desktop chat, select **GPU** below **Tools** to use Vulkan on Linux and Windows or Metal on macOS. Clear the checkbox to use the CPU. The selection takes effect on the next message and preserves the chat history. The backend and device layer settings below determine the initial selection.

Selecting a saved chat displays its transcript. PasLLM restores the model context when you send the next message. You can select another chat while that restoration is in progress.

To ask before running a particular MCP tool, set `requires_confirmation` under that tool's name in the server entry in `tools.json`. Tools default to running immediately. For example, this configuration asks before `delete_track` on the local server.

```json
{
  "mcp": {
    "studio": {
      "endpoint": "http://localhost:8000/mcp",
      "tools": {
        "delete_track": { "requires_confirmation": true }
      }
    }
  }
}
```

The chat shows the pending call and its arguments. Click an action or use its shortcut.

| Action | Shortcut | Effect |
|---|---|---|
| Accept | Ctrl+1 | Run this call once. |
| Reject | Ctrl+2 | Return a rejection to the model for this call. |
| Accept All Same | Ctrl+3 | Run this call and all remaining calls in this assistant response. |
| Accept All | Ctrl+4 | Run this call and allow all tools for the rest of the open chat. |

Starting or reopening a chat clears its approvals. An MCP server can also request confirmation in a `tools/list` entry with `"_meta": { "pasllm/requires_confirmation": true }`. In a Pascal host, set `TChatSession.TTool.RequiresConfirmation` and handle `TChatSession.OnConfirmToolCall`. A flagged call with no handler returns a rejection.

**Auto-compact at (%)**, below **Context Window Size**, is off by default. When enabled, the chat checks the rendered prompt after a new message or tool result. At the selected threshold (80% by default), the local model summarizes earlier turns. The current request and its tool calls stay together. The visible history keeps every message. The session file caches the summary so reopening the chat can reuse it. Turning the option off stops future summaries.

| Setting | CLI option | Environment variable used by all four applications |
| --- | --- | --- |
| Backend (default `cpu`) | `--backend=cpu\|vulkan\|metal` | `PASLLM_BACKEND` |
| Linux inference worker CPUs (default `default`) | `--cpu-cores=default\|physical` | `PASLLM_CPU_CORES` |
| GGUF CPU decode activations (default `q8_k`) | `--cpu-activations=f32\|q8_k` | `PASLLM_CPU_ACTIVATIONS` |
| Device layers (default `all`) | `--device-layers=all\|half\|N` | `PASLLM_DEVICE_LAYERS` |
| Vulkan device name | `--vulkan-device=NAME` | `PASLLM_VULKAN_DEVICE` |
| Qwen hybrid and Inkling placement (default `layers`) | `--language-placement=layers\|tiered` | `PASLLM_LANGUAGE_PLACEMENT` |
| Routed expert cache (default 128 MiB) | `--expert-cache-mib=N` | `PASLLM_EXPERT_CACHE_MIB` |
| Dense GPU weight cache (default `auto`) | `--dense-cache-mib=auto\|N` | `PASLLM_DENSE_CACHE_MIB` |
| GGUF vision projector | `--mmproj=FILE` | `PASLLM_MMPROJ` |

An explicit CLI option overrides the corresponding environment variable. Metal requires macOS. Use `--help` to print the inference options.

On Linux, `--cpu-cores=physical` uses one worker per physical core available to the inference thread.
Workers share a CPU set containing one allowed hardware thread per core. The Linux desktop checkbox
**Physical CPU cores (next start)** saves the choice for the next launch. An existing desktop preference
takes precedence over the environment. Pascal hosts can pass their own pool to `TPasLLM.Create` or set
`TPasLLMApplicationOptions.CPUCores` to `physical` and call `AcquireWorkerPool(OwnedPool)`. Free
`OwnedPool` after the inference instance. With `default`, the application uses the shared PasMP pool.

By default, the CLI and desktop use Q8_K activations for single-token CPU projections with Q4_K or
Q6_K weights. This can change logits and generated tokens. Set `PASLLM_CPU_ACTIVATIONS=f32` or pass
`--cpu-activations=f32` to use FP32 activations. Pascal hosts creating `TPasLLM` directly can enable
the same Q8_K path with `CPUQ8KActivations:=true` before creating the inference instance.

### Compact chat models

| Checkpoint | Inputs through the Pascal API and CLI | GGUF companion file |
| --- | --- | --- |
| Qwen3.5-4B, Qwen3.5-9B | Text and images | Matching Qwen vision projector for images |
| Ministral 3 3B Instruct 2512 | Text and images | Matching Pixtral projector for images |
| Liquid LFM3-1.7B | Text | None |
| Gemma 4 E4B-it | Text, images and audio | Matching Gemma 4 multimodal projector for images and audio |

These models accept local Hugging Face SafeTensors directories and quantized GGUF checkpoints. The desktop model selector opens them for text chat and tool calls. The CLI accepts ordered image and audio attachments with `generate`. Gemma reads the first 30 seconds of each audio file (WAV, AIFF, FLAC, MP3, Ogg Vorbis or Opus), mixed down to mono.

```bash
./bin/pasllmcli generate --model="$GEMMA4_GGUF" --backend=vulkan \
  --audio=take.wav --prompt="Transcribe the words in this recording." --steps=128
```

In Pascal, encode the conversation with `Model.Tokenizer.EncodeChat(Messages)`. Use content parts with `type` set to `text`, `image` or `audio`. Pass the images and audio clips in their order of appearance within each type to `ForwardMultimodal(Tokens, Images, Audio, Position, NextPosition)`. Each `TPasLLMLanguageAudio` contains mono floating-point `Samples` and their `SampleRate` in Hz. Continue generating at `NextPosition` after the expanded media sequence.

### Qwen hybrid and Inkling text and image models

The Qwen hybrid decoder also supports Qwen3.5, Qwen3.6 and Qwen3.8 dense 27B, Qwen3.5 and Qwen3.6 35B-A3B, Qwen3.8-Flash-Next, and a separate decoder supports Inkling 2 Mini. Qwen identifies 3.5-35B-A3B as the open-weight counterpart of its hosted Flash model. [Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)

Pass the Hugging Face directory containing the weights, configuration and tokenizer, or a GGUF shard with its siblings in the same directory. For images, the GGUF decoder uses a matching vision projector. Use `--mmproj` to select it explicitly. The HF releases include the vision weights. The Qwen loader also reads the published block-scaled FP8 layout. The Inkling loader supports its ModelOpt NVFP4 and MXFP8 experts.

Qwen4-35B-A3B loads from the original BF16 or FP8 checkpoint, or from quantized GGUF shards. For Hugging Face, keep the tokenizer files alongside the weights or retain the supplied `tokenizer-compat/` directory. For a sharded GGUF, the matching `mmproj-F16.gguf` can go next to the shards or in their parent directory. The CLI, desktop chat and Pascal API encode the Qwen4 roles, tool results and reasoning boundaries directly. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)

```bash
./bin/pasllmcli chat --model="$FLASH_GGUF" --backend=vulkan \
  --language-placement=tiered --device-layers=all --expert-cache-mib=128 --dense-cache-mib=128

./bin/pasllmcli generate --model="$QWEN_HF_DIR" --backend=vulkan --device-layers=half \
  --image=photo.jpg --prompt="Describe the scene." --steps=48
```

`--image` reads PNG, JPEG, BMP, QOI, PBM/PGM/PPM and PAM files on every target, Delphi included. Like the Hugging Face image processors, the CLI composites transparent pixels onto white before encoding the image.

* **Layer split.** `layers` places the linear projections of the requested suffix of decoder layers on the GPU. Earlier layers use the CPU. Routing, recurrent updates and attention bookkeeping run on the host. The dense cache retains eligible projection weights on the device up to its budget. Setting its size to zero streams dense weights in tiles.
* **Tiered experts.** `tiered` uses the same layer boundary. The CPU processes cold routed expert tiles. Repeatedly requested tiles enter a bounded least-recently-used cache and use the device assigned to the layer. The expert budget counts decoded FP32 weights in RAM. GPU-placed expert tiles can also occupy up to that amount of VRAM. A zero expert budget keeps routed expert calculations on the CPU and lets eligible dense projections use the GPU. The Flash n-gram lookup reads the selected rows from the checkpoint in both modes.

During single-token GPU decoding, eligible dense Q4_K and Q6_K GGUF matrices stay packed. The kernel decodes each superblock during the dot product and accumulates in FP32. The automatic dense cache (Pascal `DenseCacheMiB := -1`) shares the device budget between packed matrices and native FP32 GGUF weights, including Inkling's router and loop-control matrices. It reserves up to 2 GiB for other device allocations. Other dense projections retain the 128 MiB default. An explicit size caps the combined dense cache. Zero streams weights on each pass.

These sizes apply per inference instance. Activations, recurrent state, KV history, backend scratch buffers and the operating system's file cache use additional memory. The implementation issues the CPU and GPU projections in sequence. Use `--placement-stats` to print measured CPU/GPU projection counts, cache hits and retained bytes on exit. Throughput depends on storage, memory bandwidth, quantization and context length.

For Pascal callers, set `BackendType`, `DeviceLayers`, `LanguagePlacement`, `ExpertCacheMiB` and `DenseCacheMiB` on `TPasLLM` before creating the inference instance. Use `Model.Tokenizer.EncodeChat(Messages)` with text and image content parts. Pass the token array and the ordered RGB8 images to `ForwardMultimodal(Tokens, Images, Position, NextPosition)`. It returns the logits for the next token. Continue with `Forward(Token, NextPosition, false)`. The expanded grid determines `NextPosition`. `LanguagePlacementStats` reports projection counts, cache hits and bytes for the instance.

### Generate and edit images

`pasllmimage` reads local model weights. It accepts PNG, JPEG, BMP, QOI, PBM/PGM/PPM and PAM input images.
The extension of `--output` selects the format: PNG, JPEG, BMP, QOI, PPM or RGBA PAM. `--quality` sets the
JPEG quality (default 95). `--bits 16` writes a PNG with 16 bits per channel that keeps the decoder's precision
instead of rounding to 8 bits. On Linux, build it from the checkout root, then list the engines and options.

```bash
git submodule update --init --recursive
bash -c 'source tests/common.sh && pasllm_build src/pasllmimage/pasllmimage.dpr bin/pasllmimage'
./bin/pasllmimage --help
```

For a first image, point `--model` at the unpacked checkpoint, with its tokenizer, configuration and
weight files in the original directory layout. This example uses regular Z-Image on Vulkan.
Use `--device metal` on macOS or `--device cpu` for CPU inference (the default).

```bash
./bin/pasllmimage z-image --model /path/to/Z-Image --device vulkan \
  --width 768 --height 512 --seed 42 --prompt "Three red apples on linen in soft window light" --output apples.png
```

Regular Z-Image defaults to 50 steps and guidance 4. For eight evaluations and guidance 0, select
`z-image-turbo` and its matching checkpoint. Both accept `--steps` and `--guidance` and require pixel
dimensions divisible by 16. On either GPU backend, `--cpu-text` and `--cpu-vae` let you move the
text encoder and VAE to the CPU independently. The CLI reports component placement and progress on stderr.

#### Image engines

| CLI engine | Checkpoint and inputs |
|---|---|
| `z-image`, `z-image-turbo` | Regular and distilled Z-Image. Use the directory containing the tokenizer, text encoder, transformer and VAE. |
| `qwen-image` | Original Qwen-Image and 2512. |
| `qwen-image-edit`, `qwen-image-edit-plus` | Supply one `--reference` image for Edit, or repeat it for Edit-2509/2511. |
| `qwen-image-layered` | Supply an RGBA `--reference` and the desired `--layers` count. Provide a caption with `--prompt` or let the model generate one in Chinese (default) or English (`--caption-language en`). An output of `layer.png` produces `layer-1.png`, `layer-2.png` and so on. |
| `qwen-image-2.1` | Regular and Turbo. Both support transparency and multiple input images via repeated `--reference`. The checkpoint's published sigma schedule selects Turbo. Use `--upsampler DIR` with the matching text-to-image or editing prompt enhancer. Explicit dimensions override its suggested canvas. |
| `flux3-klein-base`, `flux3-klein` | Undistilled and distilled FLUX.3. Use the BFL directory containing `model.safetensors`, `text_encoder/` and `ae.safetensors`, or point to its `variants/fp8r` or `variants/nvfp4` subdirectory. Accepts up to ten reference images, a BFL box list via `--boxes` and a separate PUP checkpoint via `--upsampler`. |
| `moss-image` | MOSS-Image Base and SFT. Supply plain text or a compiled MOSS layout with `--prompt-file`. Pascal hosts can pass object and text boxes in pixel coordinates. |
| `stable-diffusion`, `sdxl`, `sdxl-turbo` | Classic SD 1.x/2.x and SDXL. Supports source images, inpainting and LoRA. SDXL Base can pass its latents directly to `--refiner DIR`. To load an original single-file checkpoint use `--model FILE.safetensors --config DIR` with its Diffusers configuration and tokenizer files. A separate single-file refiner takes `--refiner FILE.safetensors --refiner-config DIR`. |
| `sd-x4` | Stable Diffusion 4× upscaler. Supply the low-resolution image via `--source`. `--noise-level` sets its conditioning noise (default 20). |
| `sd3-medium`, `sd3.5-medium`, `sd3.5-large`, `sd3.5-large-turbo` | SD3/3.5 with both CLIP towers and T5. For a Stability single-file release use `--model FILE.safetensors --config DIR`. PasLLM reads any embedded text encoders from the file and loads the other encoders from their Diffusers subdirectories. SD3.5 Large accepts a Canny, depth or blur ControlNet as a Diffusers directory or standalone SafeTensors file via `--controlnet`, with a prepared map supplied via `--control-image FILE`. |

#### Edit an image or extract layers

To repaint part of a photo with SDXL, supply a black-and-white mask the same size as the photo.
White selects the area to repaint. Pixels under black retain their original RGBA values.

```bash
./bin/pasllmimage sdxl --model /path/to/stable-diffusion-xl-base-1.0 --device vulkan \
  --source photo.png --mask mask.png --strength 0.8 --prompt "A red apple on a linen cloth" --output edit.png
```

To separate the generated still life into three transparent layers, pass it to Qwen-Image-Layered as a
reference. This writes `apples-layer-1.png`, `apples-layer-2.png` and `apples-layer-3.png`.

```bash
./bin/pasllmimage qwen-image-layered --model /path/to/Qwen-Image-Layered --device vulkan \
  --reference apples.png --prompt "Three red apples on a linen cloth" --layers 3 --output apples-layer.png
```

#### Pascal host API

Add `PasLLM.Image` and `PasLLM.Image.Generation` to the host's `uses` clause. This function takes
the host's execution settings and returns one image from a local SDXL Base checkpoint.

```pascal
function RenderCover(const aDirectory:string;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Request:TPasLLMImageRequest;
    Images:TPasLLMImageLayers;
begin

 Request:=TPasLLMImageRequest.Defaults(TPasLLMImageModel.SDXL);
 Request.Directory:=aDirectory;
 Request.Prompt:='Three red apples on linen in soft window light';
 Request.Seed:=42;

 Images:=PasLLMGenerateImage(Request,aExecution);
 result:=Images[0];

end;
```

Each image contains `Width`, `Height` and a top-to-bottom `RGBA` byte array with straight alpha.
`RGBA16` holds the same pixels with 16 bits per channel, rounded from the decoder output.
For Qwen-Image-Layered, keep the full array returned by `PasLLMGenerateImage`.
The host owns the worker pool and GPU backends in `TPasLLMImageExecution`. A `nil` backend selects
the CPU for that component. Return `false` from the optional `Progress` callback to cancel generation.
For comparisons with another renderer, set `InitialNoise` or pass `--noise` with a SafeTensors file
containing the interleaved height × width × channels tensor `noise`.

#### Image files

`PasLLM.Image.Codec` reads and writes image files as `TPasLLMImagePixels`. `PasLLMLoadImageFile` detects
the format from the file content; 16-bit PNG, PGM, PPM and PAM images also fill `RGBA16`.
`PasLLMSaveImageFile` takes the format from the extension. Its `aQuality` sets the JPEG quality and
`aSixteenBits` writes a 16-bit PNG. `PasLLMDecodeImage` and `PasLLMEncodeImage` do the same in memory.

```pascal
Pixels:=PasLLMLoadImageFile('photo.jpg');
PasLLMSaveImageFile('photo.png',Pixels);
```

The units `PasLLM.Image.BMP`, `PasLLM.Image.PNG`, `PasLLM.Image.JPEG` and `PasLLM.Image.QOI` provide the
individual codecs on raw RGBA8 buffers; the PNG codec also handles 16 bits per channel. The JPEG decoder
supports baseline and progressive files, and the encoder has an option to encode the way PIL does with libjpeg.
Where available, PNG compression uses zlib (Free Pascal on Linux and Android, Delphi's `System.ZLIB`). JPEG
decoding uses a TurboJPEG library found at runtime, otherwise Free Pascal's `FPReadJPEG` or, under Delphi, the
Pascal decoder. Define `PasLLMPureImageCodecs` to use only the Pascal code paths, which give the same pixels on
every target.

#### Audio files

`PasLLM.Audio.Codec` reads and writes audio files as `TPasLLMAudioSamples`: 32-bit float samples stored channel by
channel, like the buffers of `PasLLM.Music`. `PasLLMLoadAudioFile` detects the format from the file content and
decodes WAV (also RF64 and BW64, integer, float, A-law, mu-law and IMA ADPCM), AIFF and AIFF-C, FLAC (native and in
Ogg), MPEG audio Layer 1 to 3 with gapless trimming, Ogg Vorbis and Ogg Opus. `PasLLMSaveAudioFile` takes the format
from the extension: `.wav`, `.aif`/`.aiff`, `.flac`, `.mp3`, `.ogg` (Vorbis) or `.opus`. Set `Bits` (and `Float`) of
the options for WAV, AIFF and FLAC, and `Quality` for the lossy formats: the bit rate in kbit/s for MP3 and Opus, the
quality from -1 to 10 for Vorbis. `PasLLMDecodeAudio` and `PasLLMEncodeAudio` work in memory.

```pascal
Audio:=PasLLMLoadAudioFile('take.mp3');
Options:=PasLLMAudioDefaultEncodeOptions;
Options.Bits:=24;
PasLLMSaveAudioFile('take.flac',Audio,Options);
```

`PasLLM.Audio.Resample` converts the sample rate with a Kaiser-windowed sinc and changes the channel count, mixing
surround layouts down to stereo. `PasLLM.Audio.Metadata` reads and writes cue points, sampler loops, acid and bext
chunks and the tags of WAV and AIFF files. The codec units `PasLLM.Audio.WAV`, `.AIFF`, `.FLAC`, `.MPEG`, `.Vorbis`
and `.Opus` can also be used on their own.

### Separate music with DeFormer

Download one of the [official DeFormer checkpoints](https://huggingface.co/facebook/DeFormer/tree/main).
The weights are licensed under [CC BY-NC 4.0](https://huggingface.co/facebook/DeFormer/blob/main/LICENSE).
PasLLM reads the original `deformer_s.pt`, `deformer_m.pt`, `deformer_paper.pt` and
`deformer_paper_adv.pt` archives directly. The reader recognizes the released FP32 layouts,
checks the ZIP records and never executes pickle. Re-exported models with a different manifest
are unsupported. Inference runs in Pascal and requires no Python installation.

Build the CLI from the repository root with Free Pascal and the project submodules. A 64-bit build
and Vulkan are recommended for full recordings. DeFormer-S has the smallest checkpoint.

```bash
bash tests/deformer/run.sh
tests/deformer/build/pasllmseparate --model=deformer_s.pt --backend=vulkan \
  --source=song.flac --output=stems
tests/deformer/build/pasllmseparate --model=deformer_m.pt --backend=vulkan \
  --source=song.wav --output=selected --stems=vocals,piano --format=flac
```

By default the CLI uses the CPU and writes twelve stereo float32 WAV files. Use `--format=flac`
for 24-bit FLAC. The output directory must have no files with the requested names.
`--stems` accepts a comma-separated subset of `drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`,
`wind`, `pitched_perc`, `keys`, `sitar`, `sfx` and `strings`. Selecting fewer stems saves decoder work.
All twelve slots still participate in the joint attention layers.

Mono input is duplicated to stereo. The separator processes four-second windows at 44.1 kHz.
`--overlap=0.5` is the default. The last window ends at the end of the recording. Weighted
overlap-add uses a periodic Hann window with a minimum weight of 0.01. The outputs retain the
input rate and frame count. PasLLM uses its own sinc resampler and FP32 layers on both backends.

Pascal hosts can reuse a separator for multiple songs. The optional PasMP pool and GPU backend
belong to the caller and must outlive the separator. Without either, the same API runs on one CPU thread.

```pascal
Separator:=TPasLLMDeFormer.Create('deformer_s.pt',Pool,Backend);
try
 Audio:=PasLLMLoadAudioFile('song.flac');
 Stems:=Separator.Separate(Audio,[TPasLLMDeFormerSource.Vocals]);
 Vocals:=Stems[TPasLLMDeFormerSource.Vocals];
finally
 FreeAndNil(Separator);
end;
```

For numerical tests, set `DEFORMER_CHECKPOINT` to an absolute checkpoint path and
`DEFORMER_ORIGINAL` to a separate [reference checkout](https://github.com/facebookresearch/DeFormer).
With PyTorch and NumPy installed, `bash tests/deformer/run.sh --cpu` compares full attention sequences.
`--vulkan` also compares intermediate layers and every sample of all twelve stems. `--files` exercises
overlap, stem selection, short mono input, sample-rate conversion and file output. The last two tests
use CUDA for the FP32 reference. The CLI itself only needs the chosen PasLLM backend.

### Generate music with ACE-Step

`pasllmmusic` turns a description into a 48 kHz stereo audio file using ACE-Step 1.5. On Linux, build with Free Pascal and the project submodules. Set `ACESTEP_CHECKPOINTS` to the directory containing `Qwen3-Embedding-0.6B/`, `vae/` and the chosen model's directory with its weights and `silence_latent.pt`.

Pascal applications can call `PasLLM.Music` to render ACE-Step, YuE2, HeartMuLa, MuLaCover, MiniMax Music 3 or Stable Audio 3 Small Music Base into a stereo buffer. The returned `SampleRate` gives the playback rate. YuE2 also accepts a piano-roll score in musical ticks or ABC text. [Pascal host API and example](docs/acestep_yue2_setup.md#pascal-host-api)

```bash
mkdir -p build/music
fpc -O3 -Fisrc -Fusrc -Fuexternals/rnl/src -Fuexternals/pinja/src -Fuexternals/pasdblstrutils/src \
  -Fuexternals/pasjson/src -Fuexternals/pasmp/src -Fuexternals/flre/src -Fuexternals/gusl/src \
  -FUbuild/music -FEbin src/pasllmmusic/pasllmmusic.dpr
export ACESTEP_CHECKPOINTS=/path/to/ACE-Step-1.5/checkpoints
./bin/pasllmmusic --backend=vulkan --prompt="Warm electric piano, upright bass and brushed drums" \
  --bpm=96 --duration=10 --seed=42 --output=jazz.wav
```

For non-Turbo generation, select `--model=xl-sft` or `--model=xl-base`. The CLI loads the four weight shards using the index in the chosen model directory.

Omit `--duration` to let the local 5-Hz language model predict the song length from the description and lyrics before diffusion. A supplied `--bpm` also conditions that prediction. The CLI looks for `acestep-5Hz-lm-1.7B/`, then `acestep-5Hz-lm-4B/`, under the checkpoints directory. With neither LM installed it reports the upstream fallback of 120 seconds. An explicit duration skips the language model.

| Model option | Checkpoint directory | Default diffusion steps | Allowed `--steps` |
| --- | --- | ---: | ---: |
| `turbo` (default) | `acestep-v15-turbo/` | 8 | 1–20 |
| `xl-base` | `acestep-v15-xl-base/` | 32 | 1–200 |
| `xl-sft` | `acestep-v15-xl-sft/` | 50 | 1–200 |

```bash
./bin/pasllmmusic --model=xl-sft --backend=vulkan --duration=10 --seed=42 \
  --prompt="Warm electric piano, upright bass and brushed drums" --output=jazz-xl-sft.wav
```

By default the CLI generates an instrumental on the CPU. For vocals, add `--lyrics-file=lyrics.txt --language=de` or pass the lyrics directly with `--lyrics="..."`. The CLI prints the seed and reports each completed diffusion step and the elapsed diffusion time on stderr. A successful run replaces the requested file and prints its path on stdout.

The extension of `--output` selects the format for every model: `.wav`, `.aif`/`.aiff`, `.flac`, `.mp3`, `.ogg` (Vorbis)
or `.opus`. WAV, AIFF and FLAC are written with 16 bits unless `--bits=24` or `--bits=32` asks for more. `--quality` sets the bit rate of MP3 (default 192 kbit/s) and Opus (default 128 kbit/s) and the quality of
Vorbis (-1 to 10, default 6).

ACE-Step also works on existing songs. `--source=FILE` takes a song in any of the formats above, resampled to 48 kHz
and mixed down to stereo, and `--task` selects what happens to it: `repaint` regenerates the range from
`--repaint-start` to `--repaint-end` seconds, with `--seam=balanced`, `conservative` or `aggressive` for the way it
meets the rest; `cover` renders the song in the described style, `--cover-strength` and `--cover-noise-strength` set
how closely it follows the source; `lego` adds the instrument of `--track=NAME` in the range, `extract` isolates it,
and `complete` adds the instruments of repeated `--track` options. Every ACE-Step model repaints and covers; only
`xl-base` also does lego, extract and complete. `--timbre=FILE` gives a timbre reference for any task.

```bash
./bin/pasllmmusic --prompt="Same song with a brass section" --source=song.flac --task=repaint \
  --repaint-start=20 --repaint-end=35 --output=song-brass.flac
```

### Generate music with ACE Music v1 Flash

PasLLM runs [ACE Music](https://acemusic.ai) v1 Flash locally on the CPU, on Vulkan or on Metal
(`--backend=metal` on macOS).
Download the [Flash checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) separately
and review its [Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
The weights have their own terms, including attribution requirements for applications and services.
Point `ACEMUSIC_CHECKPOINTS` or `--checkpoints=DIR` at a directory containing `lm/`, `dit/` and `decoder/`.
Keep each directory's tokenizer and configuration files together with the weights.
The optional `drafter/` enables DSpark. Generation needs no Python process or network access.

```bash
export ACEMUSIC_CHECKPOINTS=/path/to/ACE-Music-V1-Flash
./bin/pasllmmusic --model=ace-music-v1-flash --backend=vulkan --seed=42 \
  --prompt="Warm acoustic piano and double bass" --duration=30 --output=piano.flac

./bin/pasllmmusic --model=ace-music-v1-flash --backend=vulkan --seed=42 \
  --prompt="Quiet folk duet" --lyrics-file=words.txt --plan-only=yes --plan-out=duet.plan
./bin/pasllmmusic --model=ace-music-v1-flash --backend=vulkan --seed=42 \
  --prompt="Quiet folk duet" --lyrics-file=words.txt --plan-file=duet.plan \
  --plan=full --abc-out=duet.abc --state-out=duet.state --output=duet.wav

./bin/pasllmmusic --model=ace-music-v1-flash --backend=vulkan --resume=duet.state \
  --retake=12 --seed=43 --output=variation.wav
```

The plan has six fields, `bpm`, `caption`, `duration`, `keyscale`, `language` and `timesignature`.
Edit the values or leave fields out for the model to fill. `--plan-caption=TEXT` replaces its description.
With `--plan-caption-prompt=yes` the later language model passes also use that description.
Use `--plan=full` for generated ABC or `--abc-file=score.abc` for a score-based cover.
`--score-only=yes --abc-out=FILE` stops after the score. `--score-semitones=N` transposes the supplied score,
while `--score-octaves=N` shifts only the vocal line. The score supplies tempo, key and meter unless overridden.

Save direct prompts, lyrics, seed, numeric controls and sampling profiles in the Flash app's
`acemusic-generation-inputs` JSON format with `--inputs-out=FILE`. Omit the audio output to save inputs
without loading weights. Load them with `--inputs-in=FILE` and override individual values on the command
line. Local model paths and runtime options stay local. Keep a supplied plan or cover score in its own file.
Use binary checkpoints for continuations. Portable JSON supports direct generation without a bound adapter.

For an LM LoRA, pass `--lora=FILE` or the folder containing `adapter_model.safetensors` and its optional
`adapter_config.json`. Use `--lora-scale=0.8` to adjust the strength (default 1, maximum 2).
The adapter modifies the physical projections before the model repeats its middle layers. PasLLM keeps
these matrices in private BF16 memory. The checkpoint on disk stays unchanged.

For covers from recordings, install [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) and
[MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) by m-a-p separately.
Their weights are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use.
Put the two `model.safetensors` files in `SheetSage2/` and `MERT-v2-FullSong/` below
`SHEETSAGE2_CHECKPOINTS`. The native transcriber downmixes and resamples the recording to 24 kHz.
It reads full 300-second windows, even for short input, and keeps one tempo and meter and one melody
per voice for the ABC export. For longer recordings the second window is decoded independently.
Check the score before using it as a cover. To go straight to audio, replace `--transcribe-only=yes`
with `--prompt="..."` and `--output=cover.flac`.

```bash
./bin/pasllmmusic --model=ace-music-v1-flash --backend=vulkan --source=recording.wav \
  --sheetsage=/path/to/transcription-models --transcribe-only=yes --abc-out=recording.abc
```

The acoustic model takes 25 codes per second and outputs 48 kHz stereo. Automatic generation allows up to
600 seconds. `--max-duration=N` bounds an automatic run. `--duration=N` also conditions the song length.
Flash accepts fractional seconds from 0.08 and fractional BPM up to 300. The token budget rounds down to whole frames.
Set `--minimum-duration=N` to the same value for a fixed length. The default midpoint solver runs 16 intervals.
`--solver=euler`, `--solver=ab3` and `--steps=N` control the integration. `--whole-song=yes` renders all codes
in a single pass and can take considerably more memory. `--staged=yes` releases the language model before
windowed rendering. `--device-layers=N` limits the number of language model layers on the GPU.

On Vulkan and Metal the text encoders, diffusion transformer, solver, stereo decoder and inverse STFT
share device buffers. The solver submits both midpoint evaluations together. Each window returns the
latents needed for continuation and the stereo samples for streaming. The next window reuses its
overlap directly on the GPU.

The default language model runs its repeated layers and vocabulary sampling on the GPU when the
device can bind the full BF16 embedding table (1,150,341,120 bytes). Only the sampled ID returns
to the host for each draw. Tokenization, random draws, progress callbacks and file I/O use the CPU.
Partial layer placement, smaller storage buffer limits and DSpark verification use the existing
hybrid language model path. The acoustic stages still run on the GPU.

The default language model uses BF16. `--lm-precision=int4|int8|fp8|mxfp8` selects the corresponding
`lm-*` directory. PasLLM expands quantized matrices for projection, so file size does not predict VRAM use.
`--loop-depth=1..3` selects the number of shared layer passes. `--draft-tokens=1..8` enables optional
DSpark proposals verified against the target model's own draws. Use `--help` for the individual sampling controls.

The API uses `TPasLLMMusicModel.ACEMusicV1Flash` and `Request.Flash`. `Settings.OnAudio` receives a sample
offset and planar stereo floats. The CLI writes interleaved float32 to `--stream-pcm=FILE`.
Use `--pause-after=SECONDS --state-out=FILE` to stop at a music code boundary. `--resume=FILE` restores
the prompt, lyrics, plan, score, seed and codes. Repeat any non-default model, sampler and solver options.
`--render-codes=yes` decodes the saved codes directly. A retake also needs the rendered audio and latents
up to the cut. Use a separate state output to keep the original take.

See the [upstream project](https://github.com/ACE-Music/ACE-Music-V1-Flash) for the model architecture.
Run `bash tests/acemusic/run.sh --light` without weights. With `ACEMUSIC_CHECKPOINTS` set, run
`bash tests/acemusic/run.sh --cpu --window` or `bash tests/acemusic/run.sh --vulkan --window`
to compare block and single-position evaluation with the same DiT weights. This checks refiner queries,
outputs, convolution history and recurrent memory across a block boundary and a continuation.
For reference comparisons set
`ACEMUSIC_ORIGINAL` to a separate checkout with its Python dependencies and run the same script with
`--cpu`, `--vulkan` or `--metal`. The comparisons use fresh intermediate tensors from the reference implementation.
The GPU tests also compare Euler and AB3 with the CPU, including odd lengths and a continued window.
The Vulkan test counts uploads and readbacks across the text, solver, sampling and decoder stages.
For the optional transcriber use `bash tests/acemusic/run.sh --cpu --sheet` with the original
SheetSage2 Python sources next to its weights. Set `SHEETSAGE_SECONDS=300` for the full input window.

### Generate music with YuE2

The same Linux executable also runs YuE2-3B and its stereo decoder natively on CPU or Vulkan. It reads the two models from the local Hugging Face cache. For standalone checkpoints, pass `--checkpoints=/path/to/models` with `YuE2-3B/` and `YuE2-Vae/` underneath. The 3B directory must also contain the original `qwen.tiktoken`.

```bash
./bin/pasllmmusic --model=yue2 --backend=vulkan --seed=42 \
  --prompt="German melodic heavy metal, powerful female lead, twin guitars, 148 BPM" \
  --lyrics=$'[Verse]\nAus dunklem Stahl erwacht das Licht\n[Chorus]\nWir brechen durch die Nacht' \
  --output=stahllicht.wav
```

The default `--plan=off` generates music directly. Use `--plan=melody` to generate an ABC melody first or `--plan=full` for a score with chord symbols. To supply your own score, pass `--abc-file=score.abc`. Use `--lyrics-file=lyrics.txt` for longer lyrics. Include the vocal language and tempo in the style prompt.

By default YuE2 generates until it emits its music end token, with the original budget of 9,000 semantic tokens (360 seconds). The end token becomes available after 200 music tokens (8 seconds). To request a shorter maximum, pass e.g. `--duration=30`. The CLI reports whether the model ended the song or reached the limit. The acoustic solver defaults to 32 midpoint steps. To render a saved YuE2 performance, only the decoder weights are needed.

```bash
./bin/pasllmmusic --model=yue2 --backend=vulkan --latents=latent.npy --output=render.wav
```

### Generate vocals with HeartMuLa and MuLaCover

Both models take style tags and lyrics and produce 48 kHz stereo audio. Set `HEARTMULA_CHECKPOINTS` or pass `--checkpoints` to select the checkpoint directory. HeartMuLa reads `HeartMuLa-oss-3B/`, `tokenizer.json` and `HeartCodec-oss/` from that directory. MuLaCover reads `MuLaCover/`, `Qwen3-Embedding-0.6B/` and the same codec. The Pascal renderer runs locally on CPU or with Vulkan acceleration.

```bash
export HEARTMULA_CHECKPOINTS=/path/to/HeartMuLa/ckpt
./bin/pasllmmusic --model=heartmula --backend=vulkan --seed=42 \
  --prompt="melodic metal,harmonized guitars,spanish,female vocals" \
  --lyrics=$'[Verse]\nCanta la noche, despierta el mar\n[Chorus]\nVuelve la luz' \
  --output=canta.wav

./bin/pasllmmusic --model=mulacover --backend=vulkan --seed=42 \
  --prompt="acoustic folk, warm lead vocal" --lyrics-file=lyrics.txt \
  --melody-midi=melody.mid --chord-midi=chords.mid --output=cover.wav
```

Omit `--duration` to let the model end the song. The default maximum is 120 seconds for HeartMuLa and 300 seconds for MuLaCover, subject to the remaining context. Set `--duration=30` to cap generation at 30 seconds. Both models emit eight codes per 80 ms frame. HeartCodec uses ten diffusion steps by default. Before the first audio frame, the CLI reports progress loading the 28 backbone layers and processing the prompt through both guidance passes. It then reports generated frames and completed diffusion steps.

For HeartMuLa, put short, comma-separated style tags in `--prompt` and the words to sing in `--lyrics` or `--lyrics-file`. Separate sections with headings such as `[Verse]` and `[Chorus]`. The CLI and host API default to a song guidance scale of 3.0 for HeartMuLa and 1.5 for MuLaCover. Use `--cfg-scale=1.5` or `TPasLLMMusicRequest.GuidanceScale` to change it. A scale of 1 runs the conditioned pass alone. [HeartMuLa input examples](https://github.com/HeartMuLa/heartlib/tree/164788308875289016d2f7ab46dba7f77a649cf8#quickstart) · [Upstream generation CLI](https://github.com/HeartMuLa/heartlib/blob/164788308875289016d2f7ab46dba7f77a649cf8/examples/run_music_generation.py)

MuLaCover accepts a required melody and optional chord and drum files in Standard MIDI File format 0 or 1. Use `--drum-midi=drums.mid` for percussion. DAW hosts can pass the three tracks directly in `TPasLLMMusicRequest.NoteTracks`, with an independent ticks-per-quarter value for each track. The model conditions on a sixteenth-note grid, melody onsets and sustains, drum hits and chord pitch classes. Rendering can vary from the score in performance timing. Include the intended tempo and vocal language in the style tags.

MuLaCover by MuLa Labs licenses the weights under CC BY-NC 4.0. Commercial use of the weights or generated music requires separate written authorization. [MuLaCover](https://github.com/HeartMuLa/MuLaCover) · [Model and output terms](https://huggingface.co/HeartMuLa/MuLaCover/blob/main/MODEL_LICENSE)

### Generate vocals with MiniMax Music 3

Set `MINIMAX_MUSIC3_CHECKPOINTS` to the root of the MiniMax Music 3 checkpoint, alongside its `tokenizer/`, `language_model/`, `rvq_depth_decoder/`, `condition_encoder/`, `transformer/` and `vocoder/` directories. Describe the genre, tempo, language, voice and instrumentation in the caption. Put the words to sing in a UTF-8 lyrics file, with section headings such as `[Verse]` and `[Chorus]` on separate lines. [MiniMax model and caption guide](https://huggingface.co/MiniMaxAI/MiniMax-Music3)

```bash
export MINIMAX_MUSIC3_CHECKPOINTS=/path/to/MiniMax-Music3
./bin/pasllmmusic --model=minimax-music3 --backend=vulkan --seed=1414124 \
  --prompt="Industrial heavy metal, 136 BPM. German alto vocals, palm-muted guitars and double kick drums." \
  --lyrics-file=lyrics.txt --output=song.wav
```

Without `--duration`, the model can sing through to its end token, up to five minutes or the remaining context. Use `--duration=40` for a preview. The flow decoder defaults to 30 steps per window. The native vocoder produces 44.1 kHz stereo. DAWs can select `TPasLLMMusicModel.MiniMaxMusic3`, pass `Caption` and `Lyrics` to `PasLLMGenerateMusic`, and use the existing progress and cancellation callbacks.

### Generate an instrumental with Stable Audio 3

`--model=stable-audio-3` selects **Small Music Base**. Point `STABLE_AUDIO3_CHECKPOINTS` or `--checkpoints` at the directory containing `model_config.json`, `model.safetensors` and the `t5gemma-b-b-ul2/` text encoder. Describe the genre, instruments, tempo and arrangement in the prompt. [Small Music Base checkpoint](https://huggingface.co/stabilityai/stable-audio-3-small-music-base) · [Prompting guide](https://github.com/Stability-AI/stable-audio-3/blob/4007b6f2987bcb760626c2b4ae3e3541753984e9/docs/guides/prompting.md)

```bash
export STABLE_AUDIO3_CHECKPOINTS=/path/to/Stable-Audio-3/small-music-base
./bin/pasllmmusic --model=stable-audio-3 --backend=vulkan --duration=24 --seed=1414124 \
  --prompt="TrackType: Music, industrial heavy metal instrumental, 136 BPM, D minor. Four-note riff on palm-muted guitars, grinding bass and double kick drums." \
  --output=metal-instrumental.wav
```

The requested length is fixed at 1–120 seconds, with 120 seconds, 50 Euler steps and guidance 7.0 as defaults. The output is 44.1 kHz stereo. In the host API, select `TPasLLMMusicModel.StableAudio3SmallMusic`, put the prompt in `Caption` and leave `Lyrics` empty. The port is awaiting its first end-to-end comparison with the original weights.

### Building from Source

**FreePascal:**
```bash
git submodule update --init --recursive
mkdir -p build/cli
fpc -O3 -Fisrc -Fusrc -Fuexternals/rnl/src -Fuexternals/pinja/src -Fuexternals/pasdblstrutils/src \
  -Fuexternals/pasjson/src -Fuexternals/pasmp/src -Fuexternals/flre/src -Fuexternals/gusl/src \
  -FUbuild/cli -FEbin src/pasllmcli/pasllmcli.dpr
```

The Lazarus and Delphi projects under `src/` set these unit search paths themselves.

**Delphi:**
Open `src/pasllmcli/pasllmcli.dproj` in Delphi IDE and build.

## Project Structure

```
src/
  ├── PasLLM.pas              # Core inference engine
  ├── PasLLMChatControl.pas   # Chat interface control
  ├── PasLLM.Image.Codec.pas  # Image files: BMP, PNG, JPEG, QOI, PNM and PAM
  ├── PasLLM.Audio.Codec.pas  # Audio files: WAV, AIFF, FLAC, MP3, Ogg Vorbis and Opus
  ├── pasllmcli/              # Command-line interface
  ├── pasllmimage/            # Image generation and editing CLI
  ├── pasllmappfmx/           # FireMonkey GUI app
  ├── pasllmappvcl/           # VCL GUI app
  └── pasllmapplcl/           # Lazarus LCL GUI app
tools/
  └── convert.py              # Model conversion utilities
docs/
  └── quant_4bit_formats.md   # Detailed format specifications
```

## Conversion of Models

Models from Hugging Face can be converted to PasLLM format using the `convert.py` script in the `tools/` directory. Example usage:

```bash
cd ${modelpath}

# Q40NL conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q40nl --cpu ${pasllmbasepath}/bin/models/${modelname}_q40nl.safetensors

# Q41NL conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q41nl --cpu ${pasllmbasepath}/bin/models/${modelname}_q41nl.safetensors 

# Q42NL conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q42nl --cpu ${pasllmbasepath}/bin/models/${modelname}_q42nl.safetensors

# Q43NL conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q43nl --cpu ${pasllmbasepath}/bin/models/${modelname}_q43nl.safetensors

# Q40 conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q40 --cpu ${pasllmbasepath}/bin/models/${modelname}_q40.safetensors

# Q80 conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q80 --cpu ${pasllmbasepath}/bin/models/${modelname}_q80.safetensors

# Q3F8 conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype q3f8 --cpu ${pasllmbasepath}/bin/models/${modelname}_q3f8.safetensors

# FP8 conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype fp8 --cpu ${pasllmbasepath}/bin/models/${modelname}_fp8.safetensors

# FP16 conversion example
python ${pasllmbasepath}/tools/convert.py --config config.json --tokenizer tokenizer.json --models model*.safetensors --dtype fp16 --cpu ${pasllmbasepath}/bin/models/${modelname}_fp16.safetensors

# and so on for BF16 and FP32...

```

## Documentation

- [4-bit Quantization Formats](docs/quant_4bit_formats.md) - Complete specification of Q4*NL formats

## License

Dual-licensed under:
- **AGPL 3.0** for open-source use
- **Commercial license** available for proprietary applications (contact: benjamin@rosseaux.com)

## Author

**Benjamin Rosseaux** (BeRo)  
GitHub: [@BeRo1985](https://github.com/BeRo1985)  
Contact: benjamin@rosseaux.com

## Additional Information

- Code is compatible with both Delphi ≥11.2 and FreePascal ≥3.3.1
- Compiles on 32-bit and 64-bit platforms (x86-32, x86-64, ARM, ARM64), but 64-bit is preferred due to model sizes (32-bit may run out of memory). The 64-bit targets are more tested and verified. 32-bit support is unofficial and at your own risk.
- No platform-specific or third-party dependencies (unless out-ifdef-able)
