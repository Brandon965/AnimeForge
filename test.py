import os, subprocess, tempfile, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np, torch, engine, filters

d = Path(tempfile.mkdtemp())
src = d / "clip.mkv"
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=12", "-f", "lavfi", "-i",
                "sine=d=12", "-shortest", "-c:v", "libx264", "-g", "48", "-c:a", "aac", str(src)], check=True)
m, seq = engine.Media(src), engine.Media(src, cache=400)
frames = [seq.frame(i) for i in range(m.count)]
for n in (200, 3, 97, 287, 0):
    assert np.array_equal(m.frame(n), frames[n]), f"seek wrong at {n}"
print("seek ok", m.count, "frames")

chain = [dict(filters.new_step(n), strength=.5, on=True) for n in filters.FILTERS if n not in ("Resize", "Temporal Fix", "Descale", "Deinterlace / IVTC")]
p = engine.Processor()
for st in chain:
    out = p.run(frames[10], [st], False)
    assert out.shape == (180, 320, 3)
    print(st["name"], "changed %.3f%% of values" % (100 * np.mean(out != frames[10].astype(np.uint16) * 257)))

# untrained tiny ESRGAN-compact: checks loading and that tiling has no seams
from spandrel.architectures.Compact.__arch.SRVGG import SRVGGNetCompact
torch.manual_seed(0)
torch.save(SRVGGNetCompact(num_feat=8, num_conv=2, upscale=2).state_dict(), d / "tiny.pth")
mod = engine.Model.get(str(d / "tiny.pth"))
img = frames[5].astype(np.uint16) * 257
assert np.abs(mod.run(img, tile=64).astype(int) - mod.run(img, tile=4096).astype(int)).max() <= 2
print("model + tiling ok, scale", mod.scale)

chain.append({"type": "model", "name": "tiny", "path": str(d / "tiny.pth"), "on": True})
dst = d / "out.mkv"
calls = []
try:
    engine.export(src, dst, chain, [], cancel=lambda: len(calls) > 260, progress=lambda *a: calls.append(a))
except InterruptedError:
    print("cancel ok")
seen = []
r = engine.export(src, dst, chain, [], progress=lambda a, *_: seen.append(a))
assert seen[0] > 240, "did not resume"
o = engine.Media(dst)
assert (o.w, o.h, o.count) == (640, 360, 288), (o.w, o.h, o.count)
assert "audio" in [s.type for s in o.c.streams]
print("export + resume + audio ok", r)
engine.export(src, d / "part.mkv", chain, [], first=48, last=95)
assert engine.Media(d / "part.mkv").count == 48

# GUI smoke test
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import app as ui
a = QApplication([]); a.setStyle("Fusion"); a.setStyleSheet(ui.STYLE)
w = ui.Main(); w.resize(1400, 850); w.show(); w.open(str(src))
w.add_step({"type": "filter", "name": "Sharpen", "strength": 1.0})
w.add_step({"type": "filter", "name": "Deband", "strength": .5})
w.goto(100); w.mark(0); w.goto(180); w.mark(1)
w.timeline.regions.append({"name": "Dark scene", "start": 100, "end": 180, "chain": []})
w.goto(60); w.view.zoom = 3.0
def finish():
    assert w.view.a != w.view.b, "preview never arrived"
    w.grab().save(sys.argv[1] if len(sys.argv) > 1 else str(d / "ui.png")); w.close(); a.quit()
QTimer.singleShot(4000, finish); a.exec()
print("gui ok")

still = d / "still.mkv"
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=24:d=2", "-c:v", "ffv1", str(still)], check=True)
r = engine.export(still, d / "still_out.mkv", [], [])
assert r["reused"] == 47, r
png = d / "a.png"; engine.write_image(png, frames[0]); engine.export(png, d / "b.png", chain, [])
assert engine.Media(d / "b.png").w == 640
print("reuse + image ok")

# ONNX: nearest-neighbour 2x has an exact expected answer, so tiling errors show up
from onnx import helper, TensorProto as T, save
def make(name, dtype, hw):
    g = helper.make_graph([helper.make_node("Resize", ["x", "", "s"], ["y"], mode="nearest",
                           coordinate_transformation_mode="asymmetric", nearest_mode="floor")], "g",
        [helper.make_tensor_value_info("x", dtype, [1, 3, *hw])],
        [helper.make_tensor_value_info("y", dtype, [1, 3, None, None])],
        [helper.make_tensor("s", T.FLOAT, [4], [1, 1, 2, 2])])
    save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(d / name))
    return str(d / name)
img = frames[7].astype(np.uint16) * 257
want = img.repeat(2, 0).repeat(2, 1)
for name, dtype, hw in [("dyn.onnx", T.FLOAT, ["h", "w"]), ("fixed.onnx", T.FLOAT, [64, 64]),
                        ("half.onnx", T.FLOAT16, ["h", "w"]), ("big.onnx", T.FLOAT, [256, 256])]:
    o = engine.Model.get(make(name, dtype, hw))
    got = o.run(img, tile=96)
    err = np.abs(got.astype(int) - want).max()
    assert o.scale == 2 and got.shape == want.shape and err <= (40 if dtype == T.FLOAT16 else 1), (name, err)
    print(name, "ok, max error", err)
engine.export(png, d / "onnx.png", [{"type": "model", "name": "o", "path": str(d / "fixed.onnx"), "on": True}], [])
assert engine.Media(d / "onnx.png").w == 640
print("onnx in chain ok")

rz = lambda mode, value: dict(filters.new_step("Resize"), on=True, mode="percent" if mode == "percent" else "size",
                              **({"percent": value} if mode == "percent" else {"height": value}))
assert p.run(frames[1], [rz("height", 90)], False).shape == (90, 160, 3)
assert p.run(frames[1], [rz("percent", 150)], False).shape == (270, 480, 3)
for k in filters.KERNELS:
    p.run(frames[1], [dict(rz("percent", 50), kernel=k)], False)
engine.export(src, d / "rz.mkv", chain + [rz("height", 270)], [], last=23)
assert (engine.Media(d / "rz.mkv").w, engine.Media(d / "rz.mkv").h) == (480, 270)
w2 = ui.Main(); w2.resize(1400, 850); w2.show(); w2.open(str(src))
w2.add_step({"type": "filter", "name": "Deband", "strength": .5})
w2.add_step(filters.new_step("Resize"))
w2.goto(60)
def done2():
    assert w2.view.b.height() == 1080, w2.view.b.height()
    w2.grab().save(str(d / "ui2.png")); w2.close(); a.quit()
QTimer.singleShot(4000, done2); a.exec()
print("resize ok")

w3 = ui.Main(); w3.resize(1400, 850); w3.show(); w3.open(str(src))
for name in ("Deband", "Sharpen"):
    w3.add_step({"type": "filter", "name": name, "strength": .5})
w3.add_step(rz("height", 360))
w3.add_step({"type": "model", "name": "fixed.onnx", "path": str(d / "fixed.onnx")})
names = lambda: [s["name"] for s in w3.chain]
w3.list.topLevelItem(1).setExpanded(False)
w3.move_step(1, 0)
assert names()[:2] == ["Sharpen", "Deband"] and not w3.list.topLevelItem(0).isExpanded()
w3.move_step(0, 2)
assert names()[:2] == ["Deband", "Sharpen"]
w3.list.topLevelItem(0).setCheckState(0, ui.Qt.Unchecked)
assert w3.chain[0]["on"] is False
body = w3.list.itemWidget(w3.list.topLevelItem(0).child(0), 0)
body.findChild(ui.QSlider).setValue(80)
assert w3.chain[0]["strength"] == .8
w3.list.setCurrentItem(w3.list.topLevelItem(1).child(0)); w3.remove_step()
assert names() == ["Deband", "Resize", "fixed.onnx"]
def done3():
    w3.grab().save(str(d / "ui3.png")); w3.close(); a.quit()
QTimer.singleShot(3000, done3); a.exec()
print("dropdowns ok")

o_rz = {"type": "resize", "name": "Resize", "mode": "height", "value": 250, "kernel": "Lanczos", "on": True}
assert filters.valid(filters.upgrade(o_rz)) and not filters.valid(dict(filters.new_step("Deband"), strength=9))

# a brand new filter needs no UI code
@filters.register("Invert", strength=filters.Slider("Strength", 1.0))
def invert(c, strength):
    return filters.core.std.Expr(c, f"x 65535 x - x - {strength} * +")
w4 = ui.Main(); w4.open(str(src))
assert "Invert" in [x.text() for x in w4.findChild(ui.QMenu).actions()]
w4.add_step(filters.new_step("Invert")); w4.add_step(filters.new_step("Resize"))
assert np.array_equal(p.run(frames[2], w4.chain[:1], False), 65535 - frames[2].astype(np.uint16) * 257)
box = w4.list.itemWidget(w4.list.topLevelItem(1).child(0), 0)
mode = box.findChildren(ui.QComboBox)[0]
width, height, percent = box.findChildren(ui.QSpinBox)
check = box.findChild(ui.QCheckBox)
assert width.isEnabled() and check.isEnabled() and not percent.isEnabled()
mode.setCurrentIndex(1); mode.activated.emit(1)
assert w4.chain[1]["mode"] == "percent" and percent.isEnabled() and not width.isEnabled()
check.setChecked(True); assert w4.chain[1]["pad"] is True
w4.close()
print("refactor ok")

# 320x180 (16:9) into a 400x400 square
def sq(**kw):
    return p.run(frames[30], [dict(filters.new_step("Resize"), on=True, width=400, height=400, **kw)], False)
stretched, padded = sq(), sq(pad=True)
assert stretched.shape == padded.shape == (400, 400, 3)
assert stretched[:40].max() > 0 and padded[:87].max() == 0 and padded[-87:].max() == 0 and padded[90:310].max() > 0
tall = p.run(frames[30], [dict(filters.new_step("Resize"), on=True, width=640, height=0)], False)
assert tall.shape == (360, 640, 3)
side = p.run(frames[30], [dict(filters.new_step("Resize"), on=True, width=640, height=180, pad=True)], False)
assert side.shape == (180, 640, 3) and side[:, :160].max() == 0 and side[:, -160:].max() == 0
w5 = ui.Main(); w5.resize(1400, 850); w5.show(); w5.open(str(src))
w5.add_step(dict(filters.new_step("Resize"), width=1080, height=1080, pad=True))
def done5():
    w5.grab().save(str(d / "ui5.png")); w5.close(); a.quit()
QTimer.singleShot(3000, done5); a.exec()
print("padding ok")

# ---- temporal fix: a static picture with flickering noise must get steadier ----
flick = d / "flicker.mkv"
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x192:r=24:d=1,loop=loop=-1:size=1:start=0",
                "-vf", "noise=alls=12:allf=t", "-frames:v", "30", "-c:v", "ffv1", str(flick)], check=True)
def wobble(get):
    f = [get(i).astype(float) / 257 for i in range(10, 16)]
    return np.mean([np.abs(f[i + 1] - f[i]).mean() for i in range(5)])
raw = engine.Media(flick, cache=40)
before = wobble(lambda i: raw.frame(i).astype(np.uint16) * 257)
tfx = lambda **kw: dict(filters.new_step("Temporal Fix"), on=True, **kw)
tp = engine.Processor()
for name, st in [("classic", tfx(version="classic")), ("ai", tfx(backend="cpu"))]:
    after = wobble(lambda i: tp.temporal(flick, i, [st]))
    print(f"{name}: flicker {before:.2f} -> {after:.2f}")
    assert after < before
    assert filters.valid(st)
# chained after an upscaler, random access matches in-order output, and export works
both = [{"type": "model", "name": "o", "path": str(d / "fixed.onnx"), "on": True}, tfx(version="classic")]
r = engine.export(flick, d / "tf.mkv", both, [])
o = engine.Media(d / "tf.mkv"); assert (o.w, o.h, o.count) == (640, 384, 30), (o.w, o.h, o.count)
a1 = engine.Processor().temporal(flick, 20, both); a2 = engine.Processor().temporal(flick, 20, both)
assert np.array_equal(a1, a2)
try:
    p.run(frames[0], [tfx()], True); raise SystemExit("image should be refused")
except ValueError:
    pass
# interface: each version shows only its own settings
w6 = ui.Main(); w6.resize(1400, 850); w6.show(); w6.open(str(flick))
w6.add_step(filters.new_step("Temporal Fix"))
box = w6.list.itemWidget(w6.list.topLevelItem(0).child(0), 0)
ver = box.findChildren(ui.QComboBox)[0]
ai_w, cl_w = box.findChild(ui.QDoubleSpinBox), box.findChildren(ui.QCheckBox)[0]
def shot(path):
    w6.grab().save(path)
def step1():
    assert ai_w.isVisible() and not cl_w.isVisible(); shot(str(d / "tf_ai.png"))
    ver.setCurrentIndex(1); ver.activated.emit(1)
    QTimer.singleShot(3000, step2)
def step2():
    assert cl_w.isVisible() and not ai_w.isVisible() and w6.chain[0]["version"] == "classic"
    shot(str(d / "tf_classic.png")); print(w6.statusBar().currentMessage()); w6.close(); a.quit()
QTimer.singleShot(5000, step1); a.exec()
print("temporal fix ok")

# swapping a model keeps the step's place and settings
import shutil
other = str(d / "other.onnx"); shutil.copy(d / "dyn.onnx", other)
(d / "bad.onnx").write_bytes(b"nope")
w7 = ui.Main(); w7.resize(1400, 850); w7.show(); w7.open(str(src))
errors = []; w7.sig.error.disconnect(); w7.sig.error.connect(errors.append)
w7.add_step({"type": "filter", "name": "Deband", "strength": .5})
first = str(d / "fixed.onnx")
w7.add_step({"type": "model", "name": w7.load_model(first), "path": first, "tile": 128})
spin = lambda: a.processEvents()
def body():
    return w7.list.itemWidget(w7.list.topLevelItem(1).child(0), 0)
w7.swap_model(w7.chain[1], other); spin()
assert [s["name"] for s in w7.chain] == ["Deband", "other.onnx"] and w7.chain[1]["tile"] == 128
combo = body().findChild(ui.QComboBox)
assert combo.currentText() == "other.onnx" and combo.count() == 2
i = combo.findData(first); combo.setCurrentIndex(i); combo.activated.emit(i); spin()
assert w7.chain[1]["path"] == first
w7.swap_model(w7.chain[1], str(d / "bad.onnx")); spin()
assert w7.chain[1]["path"] == first and errors and body().findChild(ui.QComboBox).currentText() == "fixed.onnx"
def done7():
    w7.grab().save(str(d / "swap.png")); w7.close(); a.quit()
QTimer.singleShot(3000, done7); a.exec()
print("model swap ok")

# ---- descale: a bicubic-upscaled picture should come back close to the original ----
def ff(*a): subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)
ff("-f", "lavfi", "-i", "testsrc2=s=640x360:d=1", "-frames:v", "1", str(d / "native.png"))
ff("-i", str(d / "native.png"), "-vf", "scale=1280:720:flags=bicubic+accurate_rnd+full_chroma_int:param0=0.333:param1=0.333", str(d / "up.png"))
nat, up = engine.Media(d / "native.png").frame(0), engine.Media(d / "up.png").frame(0)
def luma(a): return a @ np.array([.2126, .7152, .0722])
ds = dict(filters.new_step("Descale"), on=True, height=360)
got = engine.Processor().run(up, [ds], True) / 257
plain = engine.Processor().run(up, [dict(rz("height", 360), kernel="Bicubic")], True) / 257
e1, e2 = np.abs(luma(got) - luma(nat)).mean(), np.abs(luma(plain) - luma(nat)).mean()
print(f"descale luma error {e1:.2f} vs plain resize {e2:.2f}"); assert got.shape == (360, 640, 3) and e1 < e2
for k in ("bilinear", "lanczos", "spline36"):
    assert engine.Processor().run(up, [dict(ds, kernel=k)], True).shape == (360, 640, 3)

# ---- IVTC: telecine a 23.976 clip, then recover it ----
ff("-f", "lavfi", "-i", "testsrc2=s=320x240:r=24000/1001:d=2", "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(d / "film.mkv"))
ff("-i", str(d / "film.mkv"), "-f", "lavfi", "-i", "sine=d=2", "-vf", "telecine=first_field=top:pattern=23", "-shortest",
   "-c:v", "ffv1", "-pix_fmt", "yuv420p", "-c:a", "aac", str(d / "tc.mkv"))
dv = lambda **kw: dict(filters.new_step("Deinterlace / IVTC"), on=True, **kw)
film, tc = engine.Media(d / "film.mkv", cache=64), engine.Media(d / "tc.mkv")
g = engine.Processor().graph(d / "tc.mkv", [dv()])
assert abs(float(g.fps) - 23.976) < .01, g.fps
def best(k):  # decimation may shift by a frame, so compare against neighbours
    out = g.frame(k) / 257
    y = lambda a: a @ np.array([.299, .587, .114])  # colour conversions differ, brightness must not
    return min(np.abs(y(out) - y(film.frame(j))).mean() for j in range(max(0, k - 1), min(film.count, k + 2)))
errs = [best(k) for k in range(2, g.clip.num_frames - 3)]
print(f"ivtc {tc.count} -> {g.clip.num_frames} frames, worst error {max(errs):.2f}")
assert abs(g.clip.num_frames - tc.count * .8) <= 1 and max(errs) < 4
r = engine.export(d / "tc.mkv", d / "iv.mkv", [dv()], [])
o = engine.Media(d / "iv.mkv"); assert o.count == g.clip.num_frames and abs(float(o.fps) - 23.976) < .01, (o.count, o.fps)
assert "audio" in [s.type for s in o.c.streams]
r = engine.export(d / "tc.mkv", d / "bob.mkv", [dv(mode="bob"), {"type": "filter", "name": "Sharpen", "strength": .3, "on": True}], [], last=14)
assert engine.Media(d / "bob.mkv").count == 30
for mode in ("match", "bwdif"):
    assert engine.Processor().temporal(d / "tc.mkv", 7, [dv(mode=mode, order="bff")]).shape == (240, 320, 3)
try:
    engine.Processor().graph(d / "tc.mkv", [chain[0], dv()]); raise SystemExit("order should be enforced")
except ValueError:
    pass
w8 = ui.Main(); w8.open(str(d / "tc.mkv")); w8.add_step(filters.new_step("Sharpen")); w8.add_step(filters.new_step("Deinterlace / IVTC"))
assert w8.chain[0]["name"] == "Deinterlace / IVTC"; w8.close()
print("descale + ivtc ok")
