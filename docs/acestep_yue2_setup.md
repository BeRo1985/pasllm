# Setting up PasLLM with ACE-Step 1.5 and YuE2

This guide explains how to build the PasLLM music program `pasllmmusic`, download the ACE-Step 1.5 and YuE2 models and
generate the first songs. `pasllmmusic` runs both model families entirely in Pascal, on the CPU or on the GPU through
Vulkan. It needs neither Python nor PyTorch at runtime. The output is always a 48 kHz, 16-bit stereo WAV.

| | ACE-Step 1.5 | YuE2 |
|---|---|---|
| Method | Diffusion (DiT) over VAE latents, text conditioning with Qwen3-Embedding | Autoregressive 3B model for semantic tokens, followed by flow matching and a stereo decoder |
| CLI selection | `--model=turbo` (default), `--model=xl-base`, `--model=xl-sft` | `--model=yue2` |
| Inputs | Description, optional lyrics, language, tempo | Style description (including language and tempo), optional lyrics and ABC score |
| Length | `--duration` or prediction by the 5 Hz LM | Until the music end token, at most 360 s |
| Download | 10.1 GB (main package), XL models 20 GB each | 7.8 GB |
| Weight license | MIT | CC BY-NC 4.0, non-commercial only |

---

## 1. Requirements

- **Operating system:** Linux. Tested on Linux x86-64. For i386 and AArch64 Linux the CLI was only compiled to object
  code; other operating systems are untested. The CLI only knows `--backend=cpu` and `--backend=vulkan` (no Metal) and
  uses FPC-specific units (no Delphi).
- **Free Pascal ≥ 3.3.1 (trunk)**, e.g. installed with fpcupdeluxe. `Zipper` and `FPWavWriter` ship with FPC.
  The project submodule `externals/flre` supplies both FLRE for token boundaries and PUCU for Unicode NFC.
- **Vulkan (optional, for the GPU):** the Vulkan loader `libvulkan.so.1` and a driver with Vulkan 1.1 and a compute
  queue (NVIDIA driver, Mesa RADV or ANV). Check with `vulkaninfo --summary` from `vulkan-tools`. The loader is only
  opened at runtime; without Vulkan everything runs on the CPU.
- **Hugging Face CLI `hf` (optional)** for convenient downloads, e.g. `pipx install huggingface_hub` or
  `pip install -U huggingface_hub`. Older versions call it `huggingface-cli download …` and accept the same arguments.
  Without Python, `curl` works as well (section 4).
- **Disk space:** ACE-Step main package 10.1 GB, plus 8.4 GB for the 4B LM and 20 GB each for XL-Base and XL-SFT;
  YuE2 7.8 GB.

---

## 2. Getting PasLLM and building `pasllmmusic`

```bash
git clone --recursive https://git.rosseaux.net/BeRo1985/pasllm.git
# or from the GitHub mirror: git clone --recursive https://github.com/BeRo1985/pasllm.git
cd pasllm
# For a clone made without --recursive, fetch the submodules:
bash initsubmodules
```

Build with Free Pascal from the repository root. The command sets the search paths of all submodules and compiles
with `-O3`.

```bash
mkdir -p build/music
fpc -O3 -Fisrc -Fusrc -Fuexternals/rnl/src -Fuexternals/pinja/src -Fuexternals/pasdblstrutils/src \
  -Fuexternals/pasjson/src -Fuexternals/pasmp/src -Fuexternals/flre/src -Fuexternals/gusl/src \
  -FUbuild/music -FEbin src/pasllmmusic/pasllmmusic.dpr
./bin/pasllmmusic --help
```

- To use a compiler other than the `fpc` in `PATH`, call it by its path, e.g.
  `$HOME/fpcupdeluxe/fpc/bin/x86_64-linux/fpc.sh` instead of `fpc`.
- `--help` only works on its own. All other options take the form `--name=value`.

---

## 3. ACE-Step 1.5 models

### Directory layout

`pasllmmusic` expects the same `checkpoints` directory as the original ACE-Step 1.5 repository:

```
checkpoints/
├── Qwen3-Embedding-0.6B/      required: text encoder and tokenizer.json
├── vae/                       required: diffusion_pytorch_model.safetensors
├── acestep-v15-turbo/         --model=turbo: model.safetensors, silence_latent.pt
├── acestep-5Hz-lm-1.7B/       optional: predicts the song duration
├── acestep-5Hz-lm-4B/         optional: alternative when the 1.7B LM is missing
├── acestep-v15-xl-base/       optional, --model=xl-base: 4 shards + index, silence_latent.pt
└── acestep-v15-xl-sft/        optional, --model=xl-sft: 4 shards + index, silence_latent.pt
```

The CLI looks for the directory in this order: `--checkpoints=DIR`, then the environment variable
`ACESTEP_CHECKPOINTS`, otherwise `./checkpoints` relative to the current directory.

### Downloading

```bash
export ACESTEP_CHECKPOINTS=$HOME/models/acestep/checkpoints

# Main package: Qwen3-Embedding-0.6B, vae, acestep-v15-turbo, acestep-5Hz-lm-1.7B (10.1 GB)
hf download ACE-Step/Ace-Step1.5 --local-dir "$ACESTEP_CHECKPOINTS"

# Optional: larger 5 Hz LM (8.4 GB)
hf download ACE-Step/acestep-5Hz-lm-4B --local-dir "$ACESTEP_CHECKPOINTS/acestep-5Hz-lm-4B"

# Optional: XL models for higher quality (20 GB each)
hf download ACE-Step/acestep-v15-xl-base --local-dir "$ACESTEP_CHECKPOINTS/acestep-v15-xl-base"
hf download ACE-Step/acestep-v15-xl-sft --local-dir "$ACESTEP_CHECKPOINTS/acestep-v15-xl-sft"
```

Notes:

- If ACE-Step 1.5 is already installed for Python, `export ACESTEP_CHECKPOINTS=/path/to/ACE-Step-1.5/checkpoints` is
  enough. The original downloads into that directory on first start (`uv run acestep-download`).
- If you always pass a fixed `--duration`, you can skip the LM (6.3 GB instead of 10.1 GB):
  `hf download ACE-Step/Ace-Step1.5 --local-dir "$ACESTEP_CHECKPOINTS" --exclude "acestep-5Hz-lm-1.7B/*"`.
  Without an LM and without `--duration`, the CLI generates 120 seconds, like the fallback of the original DiT.
- The CLI only uses `acestep-5Hz-lm-1.7B` or `acestep-5Hz-lm-4B` for the duration prediction. It does not use
  `acestep-5Hz-lm-0.6B`, `acestep-v15-xl-turbo` or the 2B variants `acestep-v15-base`, `acestep-v15-sft` and
  `acestep-v15-turbo-shift*`.
- The CLI reads the original SafeTensors directly; no conversion step is needed.

---

## 4. YuE2 models

Two repositories are needed: `m-a-p/YuE2-3B` (language model, acoustic synthesis, `qwen.tiktoken`) and
`m-a-p/YuE2-Vae` (stereo decoder). Both are public and not gated; the weights are licensed under CC BY-NC 4.0 and thus
only for **non-commercial** use. See the `LICENSE` file of each repository for details.

### Option A: Hugging Face cache (default)

Without `--checkpoints`, `pasllmmusic --model=yue2` looks for the models in the local HF cache: `$HF_HUB_CACHE`,
otherwise `$HF_HOME/hub`, otherwise `~/.cache/huggingface/hub`. The CLI reads the revision from `refs/main` there and
does not access the network.

```bash
hf download m-a-p/YuE2-3B model.safetensors qwen.tiktoken
hf download m-a-p/YuE2-Vae model.safetensors
```

Without file names, `hf download` fetches the whole repository (README, examples and Python code as well, about 40 MB
more).

### Option B: separate directory

```bash
YUE2=$HOME/models/yue2
hf download m-a-p/YuE2-3B model.safetensors qwen.tiktoken --local-dir "$YUE2/YuE2-3B"
hf download m-a-p/YuE2-Vae model.safetensors --local-dir "$YUE2/YuE2-Vae"
```

Then run with `--checkpoints="$YUE2"`. The CLI expects `YuE2-3B/model.safetensors`, `YuE2-3B/qwen.tiktoken` and
`YuE2-Vae/model.safetensors` below it.

- `ACESTEP_CHECKPOINTS` does not apply to YuE2; only `--checkpoints` does.
- If you put `YuE2-3B/` and `YuE2-Vae/` into the ACE-Step `checkpoints` directory, the same `--checkpoints` works for
  both model families.

### Option C: without Python, using curl

```bash
YUE2=$HOME/models/yue2
mkdir -p "$YUE2/YuE2-3B" "$YUE2/YuE2-Vae"
curl -L -C - -o "$YUE2/YuE2-3B/model.safetensors" https://huggingface.co/m-a-p/YuE2-3B/resolve/main/model.safetensors
curl -L -o "$YUE2/YuE2-3B/qwen.tiktoken" https://huggingface.co/m-a-p/YuE2-3B/resolve/main/qwen.tiktoken
curl -L -C - -o "$YUE2/YuE2-Vae/model.safetensors" https://huggingface.co/m-a-p/YuE2-Vae/resolve/main/model.safetensors

# Checksums from the weights_manifest.json of both repositories
sha256sum "$YUE2/YuE2-3B/model.safetensors" "$YUE2/YuE2-Vae/model.safetensors"
# 1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9  …/YuE2-3B/model.safetensors
# 807ce9d5149fa27c5ad3e6582058469852e908f6c5acc8c8aa338e7ab7751346  …/YuE2-Vae/model.safetensors
```

`-C -` resumes interrupted downloads. Run with `--checkpoints="$YUE2"` as in option B.

---

## 5. Generating the first songs

The CLI reports progress and the seed on stderr; on success it prints the path of the WAV on stdout. An existing output
file is replaced, and the target directory must exist. Without `--backend`, `PASLLM_BACKEND` applies, otherwise `cpu`.

### ACE-Step

```bash
# Short instrumental test on the GPU
./bin/pasllmmusic --backend=vulkan --prompt="Warm electric piano, upright bass and brushed drums" \
  --bpm=96 --duration=10 --seed=42 --output=jazz.wav

# With German vocals; without --duration the 5 Hz LM predicts the length
cat > lyrics.txt <<'EOF'
[Verse]
Leise klingt die Melodie
[Chorus]
Durch die Nacht, so hell wie nie
EOF
./bin/pasllmmusic --backend=vulkan --language=de --lyrics-file=lyrics.txt --seed=7 \
  --prompt="Soft folk melody, acoustic guitar and a clear German vocal" --output=folk.wav

# XL-SFT with 50 steps (default)
./bin/pasllmmusic --model=xl-sft --backend=vulkan --duration=30 --seed=42 \
  --prompt="Cinematic orchestral build-up, strings and brass" --output=orchestra.wav
```

| `--model` | Directory | Steps (default) | `--steps` |
|---|---|---:|---:|
| `turbo` | `acestep-v15-turbo/` | 8 | 1–20 |
| `xl-base` | `acestep-v15-xl-base/` | 32 | 1–200 |
| `xl-sft` | `acestep-v15-xl-sft/` | 50 | 1–200 |

The XL models use APG guidance with scale 7. Empty lyrics produce an instrumental (`[Instrumental]`).

### YuE2

```bash
# Short test: at most 10 seconds
./bin/pasllmmusic --model=yue2 --backend=vulkan --duration=10 --seed=42 \
  --prompt="Acoustic folk, solo female voice, fingerpicked guitar, German, 92 BPM" \
  --lyrics=$'[Verse]\nMorgenlicht, der Himmel klar\n[Chorus]\nIch singe, was einmal war' \
  --output=yue2-test.wav

# Full song: ends at the music end token (after 8 s at the earliest, 360 s at the latest)
./bin/pasllmmusic --model=yue2 --backend=vulkan --seed=42 \
  --prompt="German melodic heavy metal, powerful female lead, twin guitars, 148 BPM" \
  --lyrics-file=lyrics.txt --output=stahllicht.wav
```

- For YuE2, language and tempo belong in `--prompt`; `--language` and `--bpm` are rejected.
- `--plan=off` (default) generates music directly. `--plan=melody` first generates an ABC melody, `--plan=full` an ABC
  score with chords; the model then follows that score.
- Your own score: `--abc-file=score.abc` (UTF-8, implies `--plan=full` unless `--plan=melody` is given). Example of
  the structure:

  ```
  X:1
  M:4/4
  L:1/16
  Q:1/4=88
  V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
  K:C
  % verse
  V: Vocal
  E2G2A2G2E2D2C4|D2E2G2E2D2C2D4|E2G2A2c2B2A2G4|F2E2D2E2G2E2C4|
  ```

- `--duration=N` limits the length to N seconds (25 tokens per second). At the end the CLI reports whether the model
  ended the song itself or the limit was reached.
- `--minimum-duration=N` holds back the music end token until N seconds (1–360, at most `--duration`). With the same
  value as `--duration` the song lasts exactly that long. Without it the model may end the song after 8 s.
- `--steps` sets the midpoint steps of the acoustic synthesis (default 32, 1–200).
- To decode saved YuE2 latents (NumPy `float32`, shape `[frames,64]`), only `YuE2-Vae` is needed:
  `./bin/pasllmmusic --model=yue2 --backend=vulkan --latents=latent.npy --output=render.wav`
- For YuE2 the seed must fit into a signed 64-bit value.

---

### Pascal host API

Use `PasLLM.Music`, `PasLLM.Music.Score` and `PasLLM.Types` from `src`. A host calls the synchronous renderer
on its own worker thread. A zero-initialized request selects ACE-Step Turbo, seed zero and the model's default
duration and sampling steps. A zero-initialized settings record selects the CPU. Set `Settings.Checkpoints` to
the model root. For YuE2 an empty path selects the local Hugging Face cache. For ACE-Step it selects `./checkpoints`.

For a MiniMax Music 3 song select `TPasLLMMusicModel.MiniMaxMusic3`. Set `Request.Caption` to the style, tempo and vocal description and `Request.Lyrics` to the UTF-8 text. Leave `Request.Seconds` at zero for automatic song end. An empty checkpoint path uses `MINIMAX_MUSIC3_CHECKPOINTS` or the local `MiniMax-Music3` directory. Use the returned 44,100 Hz sample rate when importing the stereo buffer into a DAW project. [MiniMax Music 3 CLI example](../README.md#generate-vocals-with-minimax-music-3)

For a Stable Audio 3 instrumental select `TPasLLMMusicModel.StableAudio3SmallMusic`. Set `Caption` and an exact length in `Seconds` (1–120, zero selects 120). `GuidanceScale` defaults to 7.0 and `Steps` to 50. Leave the lyrics, vocal language and score fields empty. The API reports `Prompt`, `Diffusion` and `Decoding` progress and returns planar 44,100 Hz stereo. [Stable Audio 3 CLI example](../README.md#generate-an-instrumental-with-stable-audio-3)

The example renders a vocal phrase with Spanish lyrics and an English style description. Both notes are quarters,
with middle C on beat one and E on beat two. The initial C chord selects a full YuE2 plan.

```pascal
uses PasLLM.Types,PasLLM.Music.Score,PasLLM.Music;

procedure RenderPhrase(out aAudio:TPasLLMMusicAudio);
var Request:TPasLLMMusicRequest;
    Settings:TPasLLMMusicSettings;
    Notes:TPasLLMMusicNotes;
begin

 Request:=Default(TPasLLMMusicRequest);
 Settings:=Default(TPasLLMMusicSettings);
 Request.Model:=TPasLLMMusicModel.YuE2;
 Request.Caption:='Intimate acoustic duet';
 Request.VocalLanguage:='es';
 Request.Lyrics:='[Verse]'+#10+'Canta conmigo';
 Request.Seed:=42;

 Request.Score.TicksPerQuarter:=480;
 Request.Score.MeterNumerator:=4;
 Request.Score.MeterDenominator:=4;
 Request.Score.LengthTicks:=1920;
 SetLength(Request.Score.Tempos,1);
 Request.Score.Tempos[0].QuarterNotesPerMinute:=96;

 SetLength(Notes,2);
 Notes[0].Pitch:=60;
 Notes[0].DurationTicks:=480;
 Notes[1].Pitch:=64;
 Notes[1].StartTick:=480;
 Notes[1].DurationTicks:=480;
 Request.Score.Voices[TPasLLMMusicVoice.Vocal]:=Notes;

 SetLength(Request.Score.Chords,1);
 Request.Score.Chords[0].Symbol:='C';

 aAudio:=PasLLMGenerateMusic(Request,Settings);

end;
```

- **Audio** is planar float32. Sample `i` of channel `c` is `Audio.Samples[c * Audio.FrameCount + i]`.
  Use the returned `Channels` and `SampleRate`. The caller owns the resulting managed array.
- **Score input.** Tick zero is the clip start. Each vocal or instrumental voice accepts sorted, nonoverlapping
  MIDI pitches 0–127 with a positive duration. Both voices can play simultaneously. Supply chord symbols in tick
  order. Rests, ties across barlines and exact fractional note lengths are serialized automatically. Set `PickupTicks`
  for a short first bar and `LengthTicks` for trailing rests. A zero length ends the score at the last note.
  The structured adapter accepts an optional major/minor key and a single integer quarter-note tempo at tick zero.
  It writes the layout of the release's own scores: both voices, named, in blocks of up to four bars with the vocal
  block first, harmony in the vocal voice and whole bars of rest as `Z`.
  Score time describes the composition. The recorded performance can deviate from those positions.
- **Score selection.** With the default plan, a structured score selects melody or full according to the presence
  of chords. Alternatively assign UTF-8 ABC directly to `Request.ABC`. Supplied ABC defaults to full.
  For model-generated ABC set `Plan` to `Melody` or `Full` and leave both score inputs empty.
- **Capabilities.** Use `PasLLMMusicFeatures(Model)` before enabling controls. ACE-Step supports lyrics and
  a target duration. YuE2 also advertises natural song end, melody, chords and ABC. Its explicit duration
  sets an upper bound. YuE2 also advertises `MinimumDuration`: `MinimumSeconds` keeps the music end token out of
  the draw until that many seconds, at most `Seconds`, so that `MinimumSeconds:=Seconds` gives a song of exactly
  `Seconds`. The current rendering API rejects structured tempo changes and scores for ACE-Step.
- **Progress and cancellation.** `OnProgress(Stage,Completed,Total,Message)` and `IsCancelled()` run synchronously
  on the calling thread. A zero total denotes a stage notification. A worker can read a host-owned atomic stop flag
  in `IsCancelled`. Cancellation raises `EPasLLMMusicCancelled` at a checkpoint between stages, tokens, solver
  steps or decoder tiles. An active kernel or weight read can finish first. Keep callback objects alive and
  treat input arrays as read-only until the call returns.

## 6. All options

| Option | Effect |
|---|---|
| `--prompt=TEXT` | Description or style (required, except with `--latents`) |
| `--output=FILE.wav` | Output file (required) |
| `--model=NAME` | `turbo` (default), `xl-base`, `xl-sft`, `yue2`, `heartmula`, `mulacover`, `minimax-music3`, `stable-audio-3` |
| `--checkpoints=DIR` | ACE-Step `checkpoints`, or the parent directory of `YuE2-3B/` and `YuE2-Vae/` |
| `--backend=cpu\|vulkan` | Compute backend; default from `PASLLM_BACKEND`, otherwise `cpu` |
| `--duration=N` | ACE-Step takes a length of 1–600 s. YuE2 takes a maximum length of 1–360 s. Stable Audio 3 Small Music Base takes an exact length of 1–120 s. |
| `--minimum-duration=N` | YuE2 only: no music end before N seconds, 1–360 and at most `--duration` |
| `--cfg-scale=N` | Guidance scale for HeartMuLa, MuLaCover and Stable Audio 3 Small Music Base |
| `--steps=N` | Diffusion or midpoint steps, see above |
| `--seed=N` | Repeatable randomness; if omitted, generated at startup and printed on stderr |
| `--lyrics=TEXT` / `--lyrics-file=FILE` | Lyrics with section tags such as `[Verse]`, `[Chorus]` (UTF-8) |
| `--language=CODE` | ACE-Step only: vocal language, default `en` |
| `--bpm=N` | ACE-Step only: tempo |
| `--plan=off\|melody\|full` | YuE2 only: generate a score before the music |
| `--abc-file=FILE` | YuE2 only: your own ABC score |
| `--latents=FILE.npy` | YuE2 only: decode saved latents |

| Environment variable | Meaning |
|---|---|
| `ACESTEP_CHECKPOINTS` | Default for `--checkpoints` with ACE-Step |
| `STABLE_AUDIO3_CHECKPOINTS` | Directory containing the Small Music Base weights and the T5Gemma encoder |
| `PASLLM_BACKEND` | Default for `--backend` |
| `PASLLM_VULKAN_DEVICE` | Vulkan device as an index (`0`, `1`, …) or as part of its name, case-insensitive (`nvidia`, `radeon`); a value starting with a digit counts as an index. If unset: discrete before integrated, then the device with the most device memory |
| `HF_HUB_CACHE`, `HF_HOME` | Location of the Hugging Face cache for YuE2 |

---

## 7. Memory and run time

- The CLI loads the stages one after another and releases each before loading the next: for ACE-Step the LM, the text
  conditioning, the DiT and the VAE; for YuE2 the language model and acoustic synthesis, then the decoder.
- The ACE-Step DiT runs with Q8 weights on the CPU and on GPUs with up to 12 GiB of memory, and in BF16 on larger GPUs.
  The conversion happens while loading.
- On the GPU, YuE2 keeps the BF16 weights (7.3 GB) and the KV history of both guidance branches. If device memory is
  too small for the history, generation continues with a cache in RAM.
- Reference values on an RTX 4090 with Vulkan: ACE-Step Turbo, 10 s of music with 8 steps, 26 s including loading.
  YuE2, 240 s song: 6,000 semantic tokens in 85 s, the finished WAV with 32 acoustic steps after 15 min 36 s.
- YuE2 on the CPU is only suitable for short tests: one second of music (25 tokens) took about 80 s including prefill.

---

## 8. Verifying the installation

For ACE-Step, render a two-second clip on the CPU and, if available, on Vulkan. Each call reports its progress and
writes a 48 kHz, 16-bit stereo WAV:

```bash
export ACESTEP_CHECKPOINTS=$HOME/models/acestep/checkpoints
./bin/pasllmmusic --prompt="Short piano motif" --duration=2 --seed=1 --output=check-cpu.wav
./bin/pasllmmusic --backend=vulkan --prompt="Short piano motif" --duration=2 --seed=1 --output=check-vulkan.wav
file check-cpu.wav check-vulkan.wav
```

For YuE2, the short call from section 5 with `--duration=1 --steps=1` is a sufficient smoke test.

---

## 9. Common errors

| Message | Cause and fix |
|---|---|
| `Missing …/Qwen3-Embedding-0.6B/model.safetensors. Set --checkpoints …` | `ACESTEP_CHECKPOINTS` or `--checkpoints` does not point to the `checkpoints` directory, or the main package is missing. |
| `Missing …/acestep-v15-xl-sft/silence_latent.pt …` | The selected model has not been downloaded (section 3). |
| `No local ACE-Step 5-Hz LM found. Using the default duration of 120 s.` | Not an error: install an LM or pass `--duration`. |
| `Missing YuE2-Vae weights under …` or `Missing YuE2-3B weights under …` | The named YuE2 model is missing from the HF cache or below `--checkpoints`; see section 4. |
| `Unable to open file "…/models--m-a-p--YuE2-Vae/refs/main"` or `Invalid cached revision for …` | YuE2 is missing from the HF cache, the cache is somewhere else (`HF_HUB_CACHE`, `HF_HOME`) or incomplete: run `hf download` again or use option B. |
| `Include the YuE2 vocal language and tempo in --prompt` | `--language`/`--bpm` are not allowed with YuE2. |
| `No usable Vulkan device` | No driver with Vulkan 1.1 and a compute queue was found, or `PASLLM_VULKAN_DEVICE` matches no device; check `vulkaninfo --summary`. |
| `Expected --option=value. Use --help for usage.` | Every option needs `=value`; quote values that contain spaces. |
| `Output directory does not exist` | Create the target directory first. |
