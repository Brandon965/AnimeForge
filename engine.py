"""Decode, filter (VapourSynth), upscale and export. No Qt in here."""
import hashlib, json, os, shutil, subprocess, sys, tempfile, threading, time
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import vapoursynth as vs

import filters
import onnx_export

core = vs.core
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class Media:
    """Frame-accurate reader (assumes constant frame rate). One per thread."""

    def __init__(self, path, cache=24, fmt="rgb24"):
        self.path, self.fmt = str(path), fmt
        self.is_image = Path(path).suffix.lower() in IMAGE_EXT
        self.c = av.open(self.path)
        self.s = self.c.streams.video[0]
        self.s.thread_type = "AUTO"
        self.w, self.h = self.s.codec_context.width, self.s.codec_context.height
        self.fps = Fraction(self.s.average_rate or 24)
        if self.is_image:
            self.count = 1
        else:
            self.count = self.s.frames or self._count_packets()
        self.start = self.s.start_time or 0
        self._cache, self._max = OrderedDict(), cache
        self.keep_behind = 0
        self._gen, self._pos = None, -1

    def _count_packets(self):
        """Exact frame count without decoding (container durations can include audio padding)."""
        with av.open(self.path) as c:
            return max(1, sum(1 for p in c.demux(c.streams.video[0]) if p.size))

    def _index(self, f):
        if self.is_image or f.pts is None:
            return self._pos + 1
        return round(float((f.pts - self.start) * self.s.time_base) * float(self.fps))

    def frame(self, n):
        """RGB uint8 HxWx3."""
        n = max(0, min(n, self.count - 1))
        if n in self._cache:
            self._cache.move_to_end(n)
            return self._cache[n]
        if self._gen is None or n <= self._pos or n - self._pos > 90:
            if not self.is_image or self._gen is not None:
                self.c.seek(self.start + int(n / self.fps / self.s.time_base), stream=self.s)
            self._gen, self._pos = self.c.decode(self.s), -1
        last = None
        for f in self._gen:
            self._pos = self._index(f)
            last = f
            if self._pos >= n:
                break
            if self._pos >= n - self.keep_behind:
                self._cache[self._pos] = self._convert(f)
        if last is None:  # ran past the real end
            self._gen = None
            if self._cache:
                return next(reversed(self._cache.values()))
            raise IOError(f"could not decode frame {n}")
        img = self._convert(last)
        self._cache[n] = img
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return img

    def _convert(self, f):
        if self.fmt == "rgb24":
            return f.to_ndarray(format="rgb24")
        f = f.reformat(format=self.fmt)  # planar YUV: a tuple of planes
        return tuple(np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, :p.width].copy() for p in f.planes)

    def close(self):
        self.c.close()


class VSChain:
    """One VapourSynth graph per (size, filter list), fed frame by frame."""

    def __init__(self, w, h, steps):
        self.inbox, self.n = {}, 0
        blank = core.std.BlankClip(width=w, height=h, format=vs.RGB48, length=1 << 24)

        def feed(n, f):
            out = f.copy()
            src = self.inbox[n]
            for p in range(3):
                np.asarray(out[p])[:] = src[..., p]
            return out

        clip = core.std.ModifyFrame(blank, blank, feed)
        for name, settings in steps:
            clip = filters.FILTERS[name].fn(clip, **dict(settings))
        self.clip = clip

    def run(self, img16):
        n, self.n = self.n, self.n + 1
        self.inbox[n] = img16
        with self.clip.get_frame(n) as f:
            out = np.dstack([np.asarray(f[p]) for p in range(3)])
        del self.inbox[n]
        return out


class ClipGraph:
    """The whole chain as one lazy VapourSynth clip, so filters can look at neighbouring frames."""

    def __init__(self, path, chain):
        steps = [st for st in chain if st.get("on", True)]
        lead = steps.pop(0) if steps and filters.is_first(steps[0]) else None
        if any(map(filters.is_first, steps)):
            raise ValueError("Deinterlace / IVTC has to be at the top of the chain.")
        src = Media(path, cache=64, fmt="yuv420p" if lead else "rgb24")
        filters.source.size = (src.w, src.h)
        if src.is_image:
            raise ValueError("Temporal filters need video. Untick them for images.")
        src.keep_behind = 32
        lock = threading.Lock()

        def decode(n, f):
            out = f.copy()
            with lock:
                img = src.frame(n)
            for p in range(3):
                np.asarray(out[p])[:] = img[p] if lead else img[..., p].astype(np.uint16) * 257
            return out

        blank = core.std.BlankClip(width=src.w, height=src.h, format=vs.YUV420P8 if lead else vs.RGB48,
                                   length=src.count, fpsnum=src.fps.numerator, fpsden=src.fps.denominator)
        clip = core.std.ModifyFrame(blank, blank, decode)
        if lead:
            clip = filters.FILTERS[lead["name"]].fn(clip, **dict(filters.settings(lead)))
            clip = core.resize.Bicubic(clip, format=vs.RGB48, matrix_in_s="709" if src.h >= 720 else "170m")
        for st in steps:
            if st["type"] == "filter":
                clip = filters.FILTERS[st["name"]].fn(clip, **dict(filters.settings(st)))
            elif st["type"] == "model":
                                clip = self._model(clip, Model.get(st["path"], st.get("onnx", "off")), int(st.get("tile", 512)))
            else:
                raise ValueError("VOSR 2 is image only. Untick it for video.")
        self.clip = clip
        self.ratio = clip.num_frames / src.count  # output frames per source frame
        self.fps = Fraction(clip.fps_num, clip.fps_den) if lead else src.fps

    @staticmethod
    def _model(clip, model, tile):
        big = core.std.BlankClip(clip, width=clip.width * model.scale, height=clip.height * model.scale)

        def upscale(n, f):
            out = f[0].copy()
            res = model.run(np.dstack([np.asarray(f[1][p]) for p in range(3)]), tile=tile)
            for p in range(3):
                np.asarray(out[p])[:] = res[..., p]
            return out

        return core.std.ModifyFrame(big, [big, clip], upscale)

    def frame(self, n):
        with self.clip.get_frame(n) as f:
            return np.dstack([np.asarray(f[p]) for p in range(3)])

# ---------------- processing device ----------------
DEVICES = {"auto": "Auto", "cpu": "CPU", "cuda": "CUDA (NVIDIA)", "directml": "DirectML (AMD / Intel / NVIDIA)"}
PROVIDERS = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider"}
last_device = ""  # where the most recent model actually ran


def available_devices():
    found = {"auto", "cpu"}
    try:
        import onnxruntime as ort
        found |= {d for d, p in PROVIDERS.items() if p in ort.get_available_providers()}
    except ImportError:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            found.add("cuda")
    except ImportError:
        pass
    return found


def set_device(name):
    """Models reload on the new device the next time they're used."""
    if name not in DEVICES:
        raise ValueError(f"unknown device {name}")
    with Model._lock:
        filters.device = name
        Model._loaded.clear()


# ---------------- models ----------------
class Model:
    """Any image model spandrel understands (ESRGAN, Compact, SPAN, ...)."""
    _loaded, _lock = OrderedDict(), threading.Lock()

    @classmethod
    def get(cls, path, onnx="off"):
        """onnx: "off" runs the file as it is; "cached"/"temp" converts it to ONNX first."""
        native = str(path).lower().endswith(".onnx")
        key = (path, "off" if native else onnx)
        with cls._lock:
            if key not in cls._loaded:
                if native:
                    cls._loaded[key] = OnnxModel(path)
                elif onnx == "off":
                    cls._loaded[key] = cls(path)
                else:
                    cls._loaded[key] = OnnxModel(onnx_export.onnx_for(path, keep=onnx == "cached"))
                while len(cls._loaded) > 3:
                    cls._loaded.popitem(last=False)
            cls._loaded.move_to_end(key)
            return cls._loaded[key]

    def __init__(self, path):
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader
        d = ModelLoader().load_from_file(path)
        if not isinstance(d, ImageModelDescriptor) or d.input_channels != 3:
            raise ValueError("not an RGB image-to-image model")
        self.torch, self.scale, self.d = torch, d.scale, d.eval()
        cuda = torch.cuda.is_available()
        best = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
        if filters.device == "cuda" and not cuda:
            raise RuntimeError("CUDA is selected, but this PyTorch install can't use it.")
        # PyTorch models have no DirectML route here, so they run on the CPU
        self.dev = {"auto": best, "cuda": "cuda"}.get(filters.device, "cpu")
        self.half = self.dev == "cuda" and d.supports_half
        d.to(self.dev)
        if self.half:
            d.half()
        self.lock = threading.Lock()

    def run(self, img16, tile=512, pad=16):
        global last_device
        t, s = self.torch, self.scale
        last_device = self.dev.upper()
        h, w, _ = img16.shape
        x = t.from_numpy(img16.astype(np.float32) / 65535).permute(2, 0, 1)[None]
        out = np.empty((h * s, w * s, 3), np.uint16)
        with self.lock, t.inference_mode():
            for y in range(0, h, tile):
                for xx in range(0, w, tile):
                    y0, x0 = max(y - pad, 0), max(xx - pad, 0)
                    part = x[..., y0:min(y + tile + pad, h), x0:min(xx + tile + pad, w)].to(self.dev)
                    r = self.d(part.half() if self.half else part)[0].float().clamp(0, 1)
                    th, tw = min(tile, h - y) * s, min(tile, w - xx) * s
                    r = r[:, (y - y0) * s:(y - y0) * s + th, (xx - x0) * s:(xx - x0) * s + tw]
                    out[y * s:y * s + th, xx * s:xx * s + tw] = (r * 65535 + .5).permute(1, 2, 0).cpu().numpy().astype(np.uint16)
        return out


class OnnxModel:
    """Single-input, single-output NCHW RGB image models in 0..1, run by ONNX Runtime."""

    def __init__(self, path):
        import onnxruntime as ort
        have = ort.get_available_providers()
        want = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
        if filters.device != "auto":
            chosen = PROVIDERS.get(filters.device, "CPUExecutionProvider")
            if chosen not in have:
                raise RuntimeError(f"{DEVICES[filters.device]} is selected, but ONNX Runtime only offers {have}.")
            want = list(dict.fromkeys([chosen, "CPUExecutionProvider"]))
        use = [p for p in want if p in have]
        opts = ort.SessionOptions()
        if use[0] == "DmlExecutionProvider":  # required by DirectML
            opts.enable_mem_pattern = False
        self.s = ort.InferenceSession(path if isinstance(path, bytes) else str(path), opts, providers=use)
        inputs, outputs = self.s.get_inputs(), self.s.get_outputs()
        shape = inputs[0].shape
        if len(inputs) != 1 or len(outputs) != 1 or len(shape) != 4 or shape[1] not in (3, "3"):
            raise ValueError("needs an ONNX model with one RGB NCHW input and one output")
        types = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        if inputs[0].type not in types:
            raise ValueError(f"unsupported ONNX input type {inputs[0].type}")
        self.dtype, self.name = types[inputs[0].type], inputs[0].name
        # fixed sizes are ints, dynamic ones are names or None
        self.fh, self.fw = [d if isinstance(d, int) and d > 0 else None for d in shape[2:]]
        self.lock = threading.Lock()
        th, tw = self.fh or 64, self.fw or 64
        probe = self._infer(np.zeros((1, 3, th, tw), self.dtype))
        self.scale = probe.shape[2] // th
        if self.scale < 1 or probe.shape[1:] != (3, th * self.scale, tw * self.scale):
            raise ValueError(f"output {probe.shape} isn't a whole-number scale of the input")

    def _infer(self, x):
        return self.s.run(None, {self.name: x})[0]

    def run(self, img16, tile=512, pad=16):
        global last_device
        # the session says what it really got, which can be CPU if the GPU failed to start
        last_device = self.s.get_providers()[0].replace("ExecutionProvider", "").replace("Dml", "DirectML")
        s = self.scale
        h, w, _ = img16.shape
        # size of the block fed to the model, and of the part of it we keep
        bh, bw = self.fh or tile + 2 * pad, self.fw or tile + 2 * pad
        py, px = min(pad, (bh - 1) // 4), min(pad, (bw - 1) // 4)
        kh, kw = bh - 2 * py, bw - 2 * px
        x = (img16.astype(np.float32) / 65535).transpose(2, 0, 1)
        out = np.empty((h * s, w * s, 3), np.uint16)
        with self.lock:
            for y in range(0, h, kh):
                for xx in range(0, w, kw):
                    y0, x0 = max(y - py, 0), max(xx - px, 0)
                    part = x[:, y0:min(y + kh + py, h), x0:min(xx + kw + px, w)]
                    ph, pw = part.shape[1:]
                    # fixed models need the exact size; dynamic ones often need multiples of 8
                    th, tw = self.fh or -(-ph // 8) * 8, self.fw or -(-pw // 8) * 8
                    part = np.pad(part, ((0, 0), (0, th - ph), (0, tw - pw)), mode="edge")
                    r = self._infer(part[None].astype(self.dtype))[0].astype(np.float32).clip(0, 1)
                    oh, ow = min(kh, h - y) * s, min(kw, w - xx) * s
                    r = r[:, (y - y0) * s:(y - y0) * s + oh, (xx - x0) * s:(xx - x0) * s + ow]
                    out[y * s:y * s + oh, xx * s:xx * s + ow] = (r * 65535 + .5).transpose(1, 2, 0).astype(np.uint16)
        return out


def vosr2(img16, repo, scale):
    """Still images only: calls the official VOSR one-step script."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d, "in"), Path(d, "out")
        inp.mkdir(), out.mkdir()
        write_image(inp / "image.png", (img16 >> 8).astype(np.uint8))
        r = subprocess.run([sys.executable, "inference_vosr_onestep.py", "-c", "preset/ckpts/VOSR2",
                            "-i", str(inp), "-o", str(out), "-u", str(scale)],
                           cwd=repo, capture_output=True, text=True)
        files = sorted(out.rglob("*.png"))
        if r.returncode or not files:
            raise RuntimeError("VOSR 2 failed:\n" + (r.stderr or r.stdout)[-1500:])
        m = Media(files[0])
        res = m.frame(0).astype(np.uint16) * 257
        m.close()
        return res


def write_image(path, rgb8):
    h, w, _ = rgb8.shape
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-i", "-", "-frames:v", "1", "-update", "1", str(path)], input=rgb8.tobytes(), capture_output=True)
    if r.returncode:
        raise IOError(r.stderr.decode(errors="replace"))


# ---------------- the stack ----------------
class Processor:
    """Runs a chain top to bottom. A step is a dict: type, name, on, strength/path/repo/scale."""

    def __init__(self):
        self.graphs = {}
        self.clips = OrderedDict()

    def temporal(self, path, n, chain):
        """Source frame n through a chain that needs its neighbours."""
        g = self.graph(path, chain)
        return g.frame(min(int(n * g.ratio + 1e-6), g.clip.num_frames - 1))

    def graph(self, path, chain):
        """Graphs are kept so their frame cache is reused."""
        key = (str(path), os.path.getmtime(path), json.dumps(chain, sort_keys=True))
        if key not in self.clips:
            while len(self.clips) >= 4:
                self.clips.popitem(last=False)
            self.clips[key] = ClipGraph(path, chain)
        return self.clips[key]

    def run(self, img8, chain, is_image):
        filters.source.size = (img8.shape[1], img8.shape[0])
        img = img8.astype(np.uint16) * 257
        pending = []

        def flush(img):
            if not pending:
                return img
            key = (img.shape[1], img.shape[0], tuple(pending))
            cache_key = (key, filters.source.size)
            if cache_key not in self.graphs:
                if len(self.graphs) > 8:
                    self.graphs.clear()
                self.graphs[cache_key] = VSChain(*key)
            pending.clear()
            return self.graphs[cache_key].run(img)

        for st in chain:
            if not st.get("on", True):
                continue
            if filters.is_temporal(st):
                raise ValueError("Temporal filters need video. Untick them for images.")
            if st["type"] == "filter":
                pending.append((st["name"], filters.settings(st)))
                continue
            img = flush(img)
            if st["type"] == "model":
                img = Model.get(st["path"], st.get("onnx", "off")).run(img, tile=int(st.get("tile", 512)))
            elif st["type"] == "vosr2":
                if not is_image:
                    raise ValueError("VOSR 2 is image only. Untick it for video.")
                img = vosr2(img, st["repo"], st["scale"])
        return flush(img)


def chain_for(n, chain, regions):
    for r in regions:
        if r["start"] <= n <= r["end"]:
            return r["chain"]
    return chain


def same_drawing(a, b, thr):
    """True if no 8x8 block differs much, so a moving mouth still counts as new."""
    if a is None or a.shape != b.shape:
        return False
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    d = np.abs(a[:h, :w].astype(np.int16) - b[:h, :w]).reshape(h // 8, 8, w // 8, 8, 3)
    return d.mean(axis=(1, 3, 4)).max() < thr


# ---------------- export ----------------
SEG = 240  # frames per resumable segment


def _encoder(path, w, h, fps, crf):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p10le",
         "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-colorspace", "bt709",
         "-color_primaries", "bt709", "-color_trc", "bt709", str(path)], stdin=subprocess.PIPE)


def export(src, dst, chain, regions, reuse_thr=1.5, crf=16, first=0, last=None,
           progress=lambda *a: None, cancel=lambda: False):
    """Video to MKV (resumable) or image to image. Returns stats."""
    m = Media(src, cache=2)
    proc, t0 = Processor(), time.time()
    if m.is_image:
        out = proc.run(m.frame(0), chain, True)
        write_image(dst, (out >> 8).astype(np.uint8))
        return {"frames": 1, "reused": 0, "seconds": time.time() - t0}
    if Path(dst).resolve() == Path(src).resolve():
        raise ValueError("output would overwrite the source")
    last = m.count - 1 if last is None else min(last, m.count - 1)
    stamp = lambda p: [p, os.path.getsize(p), os.path.getmtime(p)]
    models = [stamp(s["path"]) for c in [chain] + [r["chain"] for r in regions] for s in c if s["type"] == "model"]
    key = hashlib.sha1(json.dumps([stamp(str(src)), chain, regions, models, reuse_thr, crf, first, last],
                                  sort_keys=True).encode()).hexdigest()[:12]
    job = Path(f"{dst}.{key}.parts")
    job.mkdir(exist_ok=True)
    timing = set()
    for c in [chain] + [r["chain"] for r in regions]:
        if any(filters.is_first(s) and s.get("on", True) for s in c):
            g = proc.graph(src, c)
            timing.add((g.clip.num_frames, g.fps))
        else:
            timing.add((m.count, m.fps))
    if len(timing) > 1:
        raise ValueError("Every timeline region needs the same Deinterlace / IVTC setting.")
    (count, fps), = timing
    ratio = count / m.count
    o_first, o_last = int(first * ratio + 1e-6), min(count, int((last + 1) * ratio + 1e-6)) - 1
    total, done, reused, size = o_last - o_first + 1, 0, 0, None
    parts = []
    for a in range(o_first, o_last + 1, SEG):
        b = min(a + SEG - 1, o_last)
        part = job / f"{a:08d}.mkv"
        parts.append(part)
        if part.exists():
            done += b - a + 1
            continue
        enc, prev_in, prev_out, prev_chain = None, None, None, None
        tmp = job / "writing.mkv"
        try:
            for k in range(a, b + 1):
                if cancel():
                    raise InterruptedError("cancelled; run the same export again to resume")
                n = min(int(k / ratio + 1e-6), m.count - 1)
                c = chain_for(n, chain, regions)
                temporal = any(map(filters.is_temporal, c))
                img = None if temporal else m.frame(n)
                if temporal:
                    out, prev_chain = proc.graph(src, c).frame(k), None  # every frame counts, no reuse
                elif c is prev_chain and reuse_thr > 0 and same_drawing(prev_in, img, reuse_thr):
                    out, reused = prev_out, reused + 1
                else:
                    # compare later frames to the drawing we processed, so slow drift can't pile up
                    out, prev_in = proc.run(img, c, False), img
                    prev_out, prev_chain = out, c
                if enc is None:
                    size = size or out.shape[:2]
                    enc = _encoder(tmp, size[1], size[0], fps, crf)
                if out.shape[:2] != size:
                    raise ValueError("all timeline regions must give the same output size (same model scale)")
                enc.stdin.write(out.tobytes())
                done += 1
                progress(done, total, (time.time() - t0))
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("ffmpeg encoder failed")
            tmp.replace(part)
        finally:
            if enc and enc.poll() is None:
                enc.kill()
    listing = job / "list.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    span = [] if first == 0 and last == m.count - 1 else ["-ss", str(float(o_first / fps)), "-t", str(float(total / fps))]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), *span, "-i", str(src),
                    "-map", "0:v", "-map", "1:a?", "-map", "1:s?", "-map", "1:t?", "-map_chapters", "1",
                    "-c", "copy", str(dst)], check=True)
    shutil.rmtree(job)
    return {"frames": total, "source_frames": last - first + 1, "reused": reused, "seconds": time.time() - t0}
