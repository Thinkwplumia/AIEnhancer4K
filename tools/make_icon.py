# -*- coding: utf-8 -*-
"""生成应用图标 assets/app.ico 与 app.png"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

SIZE = 512
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# 圆角渐变背景 (蓝紫)
margin = 24
radius = 110
top = (79, 140, 255)
bottom = (138, 92, 246)
grad = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
gd = ImageDraw.Draw(grad)
for y in range(margin, SIZE - margin):
    t = (y - margin) / (SIZE - 2 * margin)
    r = int(top[0] + (bottom[0] - top[0]) * t)
    g = int(top[1] + (bottom[1] - top[1]) * t)
    b = int(top[2] + (bottom[2] - top[2]) * t)
    gd.line([(margin, y), (SIZE - margin, y)], fill=(r, g, b, 255))
mask = Image.new("L", (SIZE, SIZE), 0)
md = ImageDraw.Draw(mask)
md.rounded_rectangle([margin, margin, SIZE - margin, SIZE - margin],
                     radius=radius, fill=255)
img.paste(grad, (0, 0), mask)

# 高光
hl = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
hd = ImageDraw.Draw(hl)
hd.ellipse([-140, -190, SIZE + 140, 240], fill=(255, 255, 255, 34))
img.paste(hl, (0, 0), Image.new("L", (SIZE, SIZE), 0))
r, g, b, a = img.split()
from PIL import ImageChops
img = Image.merge("RGBA", (r, g, b, a))
img.alpha_composite(hl)

# 文字 4K
text = "4K"
font = None
for name in ("msyhbd.ttc", "arialbd.ttf", "segoeuib.ttf"):
    try:
        font = ImageFont.truetype(name, 200)
        break
    except OSError:
        continue
if font is None:
    font = ImageFont.load_default()
d2 = ImageDraw.Draw(img)
bbox = d2.textbbox((0, 0), text, font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
x = (SIZE - tw) // 2 - bbox[0]
y = (SIZE - th) // 2 - bbox[1] - 30
# 阴影
d2.text((x + 6, y + 8), text, font=font, fill=(0, 0, 0, 90))
d2.text((x, y), text, font=font, fill=(255, 255, 255, 255))

# 底部小字 HD
font2 = None
for name in ("msyh.ttc", "arial.ttf", "segoeui.ttf"):
    try:
        font2 = ImageFont.truetype(name, 64)
        break
    except OSError:
        continue
if font2 is not None:
    t2 = "高清修复"
    b2 = d2.textbbox((0, 0), t2, font=font2)
    w2 = b2[2] - b2[0]
    d2.text(((SIZE - w2) // 2, y + th + 46), t2,
            font=font2, fill=(255, 255, 255, 215))

img.save(ASSETS / "app.png")
img.save(ASSETS / "app.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                                    (64, 64), (128, 128), (256, 256)])
print("icon saved:", ASSETS / "app.ico")
