"""What each filter needs from pip, and whether it's there. No Qt in here."""
import importlib
import importlib.metadata
import importlib.util
import re

# friendly names that aren't what pip calls the package
ALIASES = {"vs-mlrt": "vapoursynth-mlrt-ort", "vs-mlrt-trt": "vapoursynth-mlrt-trt"}


def names(value):
    """Accepts "pkg" or ["pkg", ...]. Plain package names only, so nothing can smuggle in pip options."""
    out = []
    for name in [value] if isinstance(value, str) else value:
        name = ALIASES.get(name, name)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError(f"not a package name: {name!r}")
        out.append(name)
    return tuple(out)


def installed(name):
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        # copied in by hand rather than installed with pip
        return importlib.util.find_spec(name.replace("-", "_")) is not None


def table(filters):
    """{package: {"required": [filter names], "optional": [filter names]}}"""
    out = {}
    for filter_name, f in filters.items():
        for kind, packages in (("required", f.needs), ("optional", f.optional)):
            for package in packages:
                out.setdefault(package, {"required": [], "optional": []})[kind].append(filter_name)
    return out


def missing(f):
    return [p for p in f.needs if not installed(p)]
