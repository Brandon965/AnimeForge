"""Every built-in filter. To add one, write a function and decorate it; no UI code needed.

A filter receives an RGB48 VapourSynth clip and its settings, and returns a clip.
Slider settings arrive as 0..1.
"""

from dataclasses import dataclass

import vapoursynth as vs
import threading
import deps

core = vs.core
source = threading.local()

device = "auto"


# ---------------- setting types ----------------
@dataclass
class Slider:
    label: str
    default: float  # 0..1, shown as 0..100

    def ok(self, v):
        return isinstance(v, (int, float)) and 0 <= v <= 1


@dataclass
class Int:
    label: str
    default: int
    low: int
    high: int
    when: tuple = None  # (other setting, value): greyed out unless it matches

    def ok(self, v):
        return isinstance(v, int) and self.low <= v <= self.high


@dataclass
class Bool:
    label: str
    default: bool
    when: tuple = None

    def ok(self, v):
        return isinstance(v, bool)


@dataclass
class Choice:
    label: str
    default: str
    options: dict  # shown text -> stored value
    when: tuple = None

    def ok(self, v):
        return v in self.options.values()


@dataclass
class Float:
    label: str
    default: float
    low: float
    high: float
    step: float = 0.1
    when: tuple = None

    def ok(self, v):
        return isinstance(v, (int, float)) and self.low <= v <= self.high


# ---------------- registry ----------------
@dataclass
class Filter:
    fn: object
    params: dict
    temporal: bool = False  # needs neighbouring frames
    hide: bool = False  # hide settings that don't apply instead of greying them
    first: bool = False  # works on the source itself, so it has to lead the chain
    needs: tuple = ()  # pip packages it can't run without
    optional: tuple = ()  # pip packages that unlock extra settings


FILTERS = {}  # name -> Filter, in menu order


def register(
    name, temporal=False, hide=False, first=False, needs=(), optional=(), **params
):
    def add(fn):
        FILTERS[name] = Filter(
            fn, params, temporal, hide, first, deps.names(needs), deps.names(optional)
        )
        return fn

    return add


def new_step(name):
    return {
        "type": "filter",
        "name": name,
        **{k: p.default for k, p in FILTERS[name].params.items()},
    }


def settings(step):
    """A step's settings as a hashable tuple, used to cache VapourSynth graphs."""
    return tuple(
        (k, round(step[k], 2) if isinstance(p, Slider) else step[k])
        for k, p in FILTERS[step["name"]].params.items()
    )


def is_temporal(step):
    f = FILTERS.get(step.get("name"))
    return (
        step.get("type") == "filter" and step.get("on", True) and bool(f) and f.temporal
    )


def is_first(step):
    f = FILTERS.get(step.get("name"))
    return step.get("type") == "filter" and bool(f) and f.first


def valid(step):
    f = FILTERS.get(step.get("name"))
    return bool(f) and all(k in step and p.ok(step[k]) for k, p in f.params.items())


def upgrade(step):
    """Convert resize steps saved by earlier versions."""
    if step.get("name") != "Resize" or "value" not in step:
        return step
    new = {**new_step("Resize"), "kernel": step["kernel"], "on": step.get("on", True)}
    if step["mode"] == "percent":
        new.update(mode="percent", percent=step["value"])
    else:
        new.update(width=0, height=step["value"])
    return new


# ---------------- filters ----------------
def _blur(c, r):
    return core.std.BoxBlur(c, hradius=r, vradius=r, hpasses=2, vpasses=2)


def _smooth_flat(c, r, thr):
    """Blur only where the blur barely changes the pixel, so lines survive."""
    return core.std.Expr([c, _blur(c, r)], f"x y - abs {thr} < y x ?")


def _strength(default=0.4):
    return Slider("Strength", default)


@register("Deblock", strength=_strength())
def deblock(c, strength):
    soft = core.std.Convolution(c, [1, 2, 1, 2, 4, 2, 1, 2, 1])
    return core.std.Expr([c, soft], f"x y - abs {int(800 + 4000 * strength)} < y x ?")


@register("Denoise", strength=_strength())
def denoise(c, strength):
    return _smooth_flat(c, 1, int(300 + 2500 * strength))


@register("Deband", strength=_strength())
def deband(c, strength):
    return _smooth_flat(c, 8, int(150 + 900 * strength))


@register("Dehalo", strength=_strength())
def dehalo(c, strength):
    edges = core.std.Sobel(c)
    ring = core.std.Maximum(core.std.Maximum(edges))
    # only pull down bright overshoot in the ring around (not on) an edge
    return core.std.Expr(
        [c, _blur(c, 2), ring, edges],
        f"z 6000 > a 12000 < and x y > and x x y - {strength} * - x ?",
    )


@register("Line darken", strength=_strength())
def darken(c, strength):
    hi = core.std.Maximum(c)
    return core.std.Expr([c, hi], f"y x - 5000 > x y x - {0.5 * strength} * - x ?")


@register("Sharpen", strength=_strength())
def sharpen(c, strength):
    return core.std.Expr([c, _blur(c, 1)], f"x x y - {1.5 * strength} * +")


KERNELS = ["Lanczos", "Spline36", "Spline64", "Bicubic", "Bilinear", "Point"]


_SIZE, _PERCENT, _SCALE = ("mode", "size"), ("mode", "percent"), ("mode", "scale")


@register(
    "Resize",
    mode=Choice("Mode", "size", {"Width × height": "size", "Percent": "percent"}),
    width=Int("Width (0 = auto)", 0, 0, 16384, when=_SIZE),
    height=Int("Height (0 = auto)", 1080, 0, 16384, when=_SIZE),
    pad=Bool("Pad, don't stretch", False, when=_SIZE),
    percent=Int("Percent", 100, 1, 800, when=_PERCENT),
    kernel=Choice("Kernel", "Lanczos", {k: k for k in KERNELS}),
)
def resize(c, mode, width, height, pad, percent, kernel):
    """One side on auto keeps the aspect ratio. With both set it stretches, or pads with black bars."""

    def even(v):
        return max(2, round(v / 2) * 2)

    if mode == "percent":
        w, h = c.width * percent / 100, c.height * percent / 100
    else:
        w = width or (c.width * height / c.height if height else c.width)
        h = height or (c.height * width / c.width if width else c.height)
    w, h = even(w), even(h)
    scale = getattr(core.resize, kernel)
    if not (pad and mode == "size" and width and height):
        return scale(c, w, h)
    k = min(w / c.width, h / c.height)
    iw, ih = min(w, even(c.width * k)), min(h, even(c.height * k))
    left, top = (w - iw) // 2, (h - ih) // 2
    out = scale(c, iw, ih)
    if (iw, ih) == (w, h):
        return out
    return core.std.AddBorders(out, left, w - iw - left, top, h - ih - top)


# Crop
@register(
    "Crop",
    mode=Choice(
        "Mode",
        "size",
        {"Width * Height": "size", "Percent": "percent", "Source * Scale": "scale"},
    ),
    scale=Float("Source * Scale (0 = auto)", 0.0, 0.0, 1.0, when=_SCALE),
    width=Int("Width (0 = source)", 0, 0, 16384, when=_SIZE),
    height=Int("Height (0 = source)", 0, 0, 16384, when=_SIZE),
    percent=Int("Percent", 100, 1, 800, when=_PERCENT),
)
def crop(c, mode, width, height, percent, scale):
    pW, pH = source.size
    if mode == "scale":
        s = scale if scale > 0 else (c.width / pW)
        tW, tH = int(round(pW * s)), int(round(pH * s))

    sW, sH = 1 << c.format.subsampling_w, 1 << c.format.subsampling_h
    dX = max(c.width - tW, 0) // sW * sW
    dY = max(c.height - tH, 0) // sH * sH
    if dX or dY:
        l, t = dX // 2 // sW * sW, dY // 2 // sH * sH
        return core.std.Crop(c, left=l, right=dX - l, top=t, bottom=dY - t)


# Temporal Fix by pifroggi (Apache-2.0): https://github.com/pifroggi/vs_temporalfix
_AI, _CLASSIC = ("version", "ai"), ("version", "classic")


@register(
    "Temporal Fix",
    temporal=True,
    hide=True,
    needs="vs_temporalfix",
    optional=["vs-mlrt", "vs-mlrt-trt"],  # DirectML and TensorRT backends
    version=Choice("Version", "ai", {"AI model": "ai", "Classic (CPU)": "classic"}),
    ai_strength=Float("Strength (0-3)", 2.0, 0.0, 3.0, when=_AI),
    backend=Choice(
        "Backend",
        "auto",
        {
            "Auto": "auto",
            "TensorRT (RTX)": "tensorrt",
            "CUDA (Nvidia)": "cuda",
            "DirectML (Windows)": "directml",
            "CPU (very slow)": "cpu",
        },
        when=_AI,
    ),
    tiles=Int("Tiles (more = less VRAM)", 1, 1, 16, when=_AI),
    strength=Int("Strength", 500, 0, 2000, when=_CLASSIC),
    tr=Int("Temporal radius", 6, 1, 25, when=_CLASSIC),
    denoise=Bool("Denoise", False, when=_CLASSIC),
    debug=Bool("Show unfixed areas", False, when=_CLASSIC),
)
def temporal_fix(c, version, ai_strength, backend, tiles, strength, tr, denoise, debug):
    import vs_temporalfix  # imported late so the app still starts without it

    if version == "classic":
        return vs_temporalfix.classic(
            c, strength=strength, tr=tr, denoise=denoise, debug=debug
        )
    if backend == "auto":  # follow the app-wide processing device
        backend = device
        if backend == "auto":
            import torch

            backend = "cuda" if torch.cuda.is_available() else "cpu"
    half = backend in (
        "directml",
        "tensorrt",
    )  # these only take 16-bit float; the chain runs in RGB48
    if half:
        c = core.resize.Point(c, format=vs.RGBH)
    out = vs_temporalfix.model(
        c, strength=float(ai_strength), backend=backend, tiles=tiles
    )
    return core.resize.Point(out, format=vs.RGB48) if half else out


@register(
    "Descale",
    hide=True,
    needs="vapoursynth-descale",
    kernel=Choice(
        "Original upscaler",
        "bicubic",
        {
            "Bicubic": "bicubic",
            "Bilinear": "bilinear",
            "Lanczos": "lanczos",
            "Spline36": "spline36",
        },
    ),
    height=Int("Native height", 720, 240, 2160),
    b=Float("Bicubic b", 0.33, -1.0, 1.0, 0.05, when=("kernel", "bicubic")),
    c=Float("Bicubic c", 0.33, -1.0, 1.0, 0.05, when=("kernel", "bicubic")),
    taps=Int("Lanczos taps", 3, 2, 8, when=("kernel", "lanczos")),
)
def descale(clip, kernel, height, b, c, taps):
    """Reverses a studio upscale on luma, returning to the native resolution."""
    if height >= clip.height:
        raise ValueError(
            f"Descale: native height {height} must be below the video's {clip.height}"
        )
    width = round(clip.width * height / clip.height / 2) * 2
    yuv = core.resize.Point(clip, format=vs.YUV444PS, matrix_s="709")
    y = core.std.ShufflePlanes(yuv, 0, vs.GRAY)
    if kernel == "bicubic":
        y = core.descale.Debicubic(y, width, height, b=b, c=c)
    elif kernel == "lanczos":
        y = core.descale.Delanczos(y, width, height, taps=taps)
    else:
        y = getattr(core.descale, "De" + kernel)(y, width, height)
    colour = core.resize.Bicubic(yuv, width, height)
    merged = core.std.ShufflePlanes([y, colour, colour], [0, 1, 2], vs.YUV)
    return core.resize.Point(merged, format=vs.RGB48, matrix_in_s="709")


# Works on the source's own fields, so it receives 8-bit YUV 4:2:0 and must come first.
@register(
    "Deinterlace / IVTC",
    temporal=True,
    first=True,
    needs=["vapoursynth-vivtc", "vapoursynth-bwdif"],
    mode=Choice(
        "Mode",
        "ivtc",
        {
            "IVTC (restore 24p)": "ivtc",
            "Field match only": "match",
            "Deinterlace (same rate)": "bwdif",
            "Deinterlace (double rate)": "bob",
        },
    ),
    order=Choice(
        "Field order", "tff", {"Top field first": "tff", "Bottom field first": "bff"}
    ),
)
def deinterlace(clip, mode, order):
    top = order == "tff"
    if mode in ("bwdif", "bob"):
        return core.bwdif.Bwdif(clip, field=int(top) + (2 if mode == "bob" else 0))
    matched = core.vivtc.VFM(clip, order=int(top))
    fallback = core.bwdif.Bwdif(
        clip, field=int(top)
    )  # for frames no field match could fix
    matched = core.std.FrameEval(
        matched,
        lambda n, f: fallback if f.props["_Combed"] else matched,
        prop_src=matched,
    )
    return core.vivtc.VDecimate(matched) if mode == "ivtc" else matched
