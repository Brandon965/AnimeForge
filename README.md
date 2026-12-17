# AnimeForge (first version)

## Setup
    pip install -r requirements.txt
    python app.py
Python 3.12+ and `ffmpeg` on PATH. For NVIDIA, install the CUDA build of torch from pytorch.org.

## Use
- AMD / Intel: set an upscale model's "Run as ONNX" to On and choose DirectML. "Keep converted file"
  saves it for next time (Settings > Clear converted ONNX cache deletes them); "don't keep" converts
  again each launch. "Export to ONNX" saves a copy wherever you like. Not every model can convert.
- Settings > Processing device picks Auto, CPU, CUDA or DirectML for upscale models. For ONNX models
  install one of onnxruntime, onnxruntime-directml or onnxruntime-gpu, never two. PyTorch models
  (.pth, .safetensors) can't use DirectML and run on the CPU when it's selected.
- File > Open, then "+ Add to chain". The chain runs top to bottom; drag an effect's header to reorder,
  untick to bypass, and click its arrow to show or hide its settings.
- Resize: width x height or percent. Leave one side at 0 to keep the aspect ratio. With both set it
  stretches, unless "Pad, don't stretch" is ticked, which adds black bars. Put it after a model to set the final size.
- Upscalers: "Upscale model file" loads .pth / .safetensors models that spandrel supports, and .onnx.
  Switch a step's model from its "Model" dropdown, or "Browse…" for a new file.
  ONNX models need one RGB input in NCHW layout with 0..1 values, fp32 or fp16.
  For NVIDIA replace onnxruntime with onnxruntime-gpu; for AMD/Intel on Windows use onnxruntime-directml.
- VOSR 2 (still images only): set up https://github.com/cswry/VOSR with its weights and requirements,
  then point "VOSR 2" at that folder. It runs with the same Python as this app.
- Compare: wheel to zoom, drag to pan, drag the divider to wipe. Both sides always share the zoom.
- Timeline: click to scrub, wheel to zoom, Shift+wheel to scroll. Mark in/out, then make a region.
- Ctrl+T renders 5 seconds from the playhead and estimates the full render. Ctrl+M renders all.
  A cancelled render resumes if you render again to the same file with the same settings.

## Temporal Fix (video only)
Reduces flicker, mostly the kind AI upscalers add, so put it after the upscale model.
Uses vs_temporalfix by pifroggi: https://github.com/pifroggi/vs_temporalfix
- AI model: strength 0-3. Install PyTorch with CUDA for Nvidia. TensorRT and DirectML need the extra
  setup described on that page; the first TensorRT run builds an engine and takes a few minutes.
- Classic (CPU): strength (400-700 usually works), temporal radius, denoise. 2D animation only.
It reads neighbouring frames, so previews are slower and repeated drawings are not skipped.
To leave a scene alone, make a timeline region whose chain has it unticked.

## Deinterlace / IVTC and Descale
- Deinterlace / IVTC goes at the top of the chain (it's added there). IVTC turns telecined 29.97 into 23.976;
  double rate turns 29.97i into 59.94p. Set the field order; the wrong one looks jittery.
- Descale reverses a studio upscale. Put it before your AI model. It only helps if you pick the right
  native height and kernel: a wrong guess adds ringing, so compare in the A/B view.

## Plugin requirements
Settings > Plugin requirements shows which filter needs which pip package. Tick the ones you want and
press Install selected, then restart. A status bar button appears when a required one is missing.

## Adding a filter
Write one function in `filters.py`. It gets an RGB48 VapourSynth clip plus its settings:

    @register("Invert", strength=Slider("Strength", 1.0))
    def invert(clip, strength):
        return core.std.Expr(clip, f"x 65535 x - x - {strength} * +")

The menu, dropdown controls and preset checks are built from that line.
If it needs pip packages, add `needs="name"` or `needs=["a", "b"]` (and `optional=[...]` for extras).
`vs-mlrt` is accepted as a short name for `vapoursynth-mlrt-ort`. Restart the app to see it.

## Tests
`python test.py` (developer checks; needs ffmpeg).

## Limits
- Playback shows the original video without sound; processing shows when paused.
- Assumes constant frame rate and SDR BT.709 output.
- Not built yet: character cutouts, character library, background plates, stickers/GIFs, mask-aware filtering,
  interpolation, AviSynth.

Only load model files and VOSR folders you trust; loading them can run code.
