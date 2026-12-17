"""Turn .pth / .safetensors upscalers into ONNX, and cache the results. No Qt in here."""
import hashlib
import io
import os
import shutil
from pathlib import Path

import numpy as np

VERSION = 1  # bump when the export changes, so old cache files are ignored


def cache_dir():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "AnimeForge" / "onnx"


def cache_path(src):
    st = os.stat(src)
    key = f"{Path(src).resolve()}|{st.st_size}|{st.st_mtime_ns}|{VERSION}"
    return cache_dir() / f"{Path(src).stem}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.onnx"


def clear_cache():
    shutil.rmtree(cache_dir(), ignore_errors=True)


def convert(src):
    """Return the ONNX model as bytes, after checking it gives the same pixels as PyTorch.

    Tries flexible input sizes first, then a fixed 256x256 tile for models that can't trace that way.
    """
    import onnxruntime as ort
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    d = ModelLoader().load_from_file(str(src))
    if not isinstance(d, ImageModelDescriptor) or d.input_channels != 3 or d.output_channels != 3:
        raise ValueError("not an RGB image-to-image model")
    d.cpu().eval()

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = d.model  # registers the weights

        def forward(self, x):
            return d(x)  # keeps spandrel's padding and clamping

    errors = []
    gen = torch.Generator().manual_seed(0)
    for fixed in (False, True):
        try:
            size = (256, 256) if fixed else (64, 64)
            buf = io.BytesIO()
            axes = None if fixed else {"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}}
            with torch.inference_mode():
                torch.onnx.export(Wrapper().eval(), (torch.rand(1, 3, *size, generator=gen),), buf, opset_version=17,
                                  input_names=["input"], output_names=["output"], dynamic_axes=axes, dynamo=False)
            data = buf.getvalue()
            session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
            # flexible exports are checked at a different shape from the one they were traced with
            x = torch.rand(1, 3, *(size if fixed else (72, 104)), generator=gen)
            with torch.inference_mode():
                want = d(x).numpy()
            got = session.run(None, {"input": x.numpy()})[0]
            if got.shape != want.shape or np.abs(got - want).mean() > 2e-3:
                raise ValueError("converted model doesn't match the original")
            return data
        except Exception as e:
            errors.append(str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__)
    raise RuntimeError("This model can't be converted to ONNX.\n" + "\n".join(errors))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)  # never leave half a model behind


def onnx_for(src, keep):
    """What to hand ONNX Runtime: a cached file path, or the bytes if nothing should be saved."""
    if not keep:
        return convert(src)
    out = cache_path(src)
    if not out.exists():
        write(out, convert(src))
    return out
