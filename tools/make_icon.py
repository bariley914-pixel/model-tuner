"""Draws assets/model-tuner.ico: a blue-violet tile with three tuning sliders."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
grad = Image.new("RGBA", (S, S))
top, bottom = (37, 99, 235), (124, 58, 237)
for y in range(S):
    t = y / (S - 1)
    c = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)) + (255,)
    ImageDraw.Draw(grad).line([(0, y), (S, y)], fill=c)
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([40, 40, S - 40, S - 40], radius=220, fill=255)
img.paste(grad, (0, 0), mask)

d = ImageDraw.Draw(img)
white, soft = (255, 255, 255, 255), (255, 255, 255, 110)
for y, knob in ((330, 0.70), (512, 0.32), (694, 0.56)):
    x0, x1 = 250, S - 250
    d.rounded_rectangle([x0, y - 22, x1, y + 22], radius=22, fill=soft)
    kx = x0 + (x1 - x0) * knob
    d.rounded_rectangle([x0, y - 22, kx, y + 22], radius=22, fill=white)
    d.ellipse([kx - 70, y - 70, kx + 70, y + 70], fill=white)

out = Path(__file__).resolve().parent.parent / "assets" / "model-tuner.ico"
out.parent.mkdir(exist_ok=True)
img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.resize((256, 256), Image.LANCZOS).save(out.with_suffix(".png"))
print(out)
