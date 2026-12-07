"""
@file    make_thumbnail.py
         Renders the blog thumbnail and LinkedIn image for the novamac case study: a supernova on the arm of a
         spiral galaxy, a detection reticle around it, and its light curve along the bottom.
         Usage: python3 make_thumbnail.py <out.png> [scale]   (1200x627 times scale; LinkedIn wants 1.91:1)
@author  Dan Desjardins, with Claude Code
@date    December 2026
"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

OUT = sys.argv[1] if len(sys.argv) > 1 else "novamac-thumbnail.png"
K = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
W, H = int(1200 * K), int(627 * K)
rng = np.random.default_rng(1987)   # SN 1987A

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = np.zeros((H, W, 3), np.float32)


def blurred_noise(scale, seed):
    """Smooth random field in [0, 1], features about `scale` px across."""
    r = np.random.default_rng(seed)
    small = Image.fromarray((r.random((max(2, int(H / scale)), max(2, int(W / scale)))) * 255).astype(np.uint8))
    big = small.resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(scale / 3))
    a = np.asarray(big, np.float32) / 255
    return (a - a.min()) / (np.ptp(a) + 1e-6)


def add(rgb, field):
    img[...] += field[..., None] * np.array(rgb, np.float32)[None, None, :]


# Deep-space base: navy to violet, then two nebula layers (magenta and teal) that fade towards the text side.
t = xx / W
img[...] = (np.array([0.012, 0.016, 0.045]) * (1 - t)[..., None] + np.array([0.035, 0.02, 0.07]) * t[..., None])
fade = np.clip((xx / W - 0.25) / 0.5, 0, 1) ** 1.2
n1 = blurred_noise(180 * K, 1) ** 3
n2 = blurred_noise(90 * K, 2) ** 4
add((0.55, 0.10, 0.45), n1 * fade * 0.55)
add((0.05, 0.35, 0.45), n2 * fade * 0.45)

# Spiral galaxy, tilted: two log-spiral arms plus a bulge.
gx, gy, ang, tilt = 0.70 * W, 0.47 * H, np.deg2rad(-28), 0.55
dx, dy = xx - gx, yy - gy
u = dx * np.cos(ang) + dy * np.sin(ang)
v = (-dx * np.sin(ang) + dy * np.cos(ang)) / tilt
r = np.hypot(u, v) + 1e-3
th = np.arctan2(v, u)
rs = 95 * K
pitch = np.deg2rad(16)
arms = np.cos(2 * (th - np.log(r / rs) / np.tan(pitch))) * 0.5 + 0.5
arms = arms ** 3
dust = blurred_noise(14 * K, 3)
disc = np.exp(-r / rs) * (0.25 + 1.6 * arms * (0.55 + 0.9 * dust)) * np.clip(r / (12 * K), 0, 1)
bulge = np.exp(-(r / (26 * K)) ** 2) * 1.4 + np.exp(-r / (40 * K)) * 0.5
add((0.45, 0.62, 1.00), disc * 0.85)
add((1.00, 0.80, 0.55), bulge)
# Pink star-forming knots along the arms.
knots = (blurred_noise(5 * K, 4) > 0.78).astype(np.float32)
knots = np.asarray(Image.fromarray((knots * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6 * K)),
                   np.float32) / 255
add((1.0, 0.35, 0.65), knots * arms * np.exp(-r / (130 * K)) * 1.4)

# Stars: many faint, a few bright, denser behind the galaxy side.
for n, lo, hi, sig in ((5000, 0.05, 0.5, 0.6), (260, 0.4, 1.0, 1.0), (24, 0.8, 1.4, 1.6)):
    sx = rng.random(n) * W
    sy = rng.random(n) * H
    b = rng.uniform(lo, hi, n)
    tint = rng.choice([0, 1, 2], n, p=[0.6, 0.25, 0.15])
    cols = np.array([[1, 1, 1], [0.7, 0.8, 1.0], [1.0, 0.85, 0.65]], np.float32)[tint]
    layer = np.zeros((H, W, 3), np.float32)
    ix, iy = sx.astype(int), sy.astype(int)
    np.add.at(layer, (iy, ix), cols * b[:, None])
    layer = gaussian_filter(layer, (sig * K, sig * K, 0)) * (2 * np.pi * (sig * K) ** 2) ** 0.5
    img += layer * (0.35 + 0.65 * np.clip(xx / W * 1.6, 0, 1))[..., None]

# The supernova: on the outer arm, outshining the galaxy core. Core, halo, shock shell, diffraction spikes.
sx, sy = gx + 150 * K, gy - 108 * K
d = np.hypot(xx - sx, yy - sy)
shell_r = 46 * K
shell = np.exp(-((d - shell_r) / (5 * K)) ** 2) * (0.35 + 0.9 * blurred_noise(9 * K, 5))
add((1.0, 0.42, 0.18), shell * 0.9)
add((0.95, 0.25, 0.55), np.exp(-((d - shell_r * 0.72) / (9 * K)) ** 2) * 0.35)
add((0.70, 0.85, 1.00), np.exp(-(d / (60 * K)) ** 2) * 0.35)
add((1.0, 1.0, 1.0), np.exp(-(d / (5 * K)) ** 2) * 6 + np.exp(-(d / (14 * K)) ** 2) * 1.6)
for a in (0, 60, 120):
    aa = np.deg2rad(a + 8)
    along = (xx - sx) * np.cos(aa) + (yy - sy) * np.sin(aa)
    across = -(xx - sx) * np.sin(aa) + (yy - sy) * np.cos(aa)
    spike = np.exp(-(across / (1.1 * K)) ** 2) * np.exp(-np.abs(along) / (38 * K))
    add((0.85, 0.92, 1.0), spike * 1.3)

# Text side: darken the left so the type reads, then tone-map.
shade = np.clip(1 - (xx / W) / 0.52, 0, 1) ** 1.6
img *= (1 - 0.72 * shade)[..., None]
img = 1 - np.exp(-img * 1.25)
img = np.clip(img, 0, 1) ** (1 / 1.05)
out = Image.fromarray((img * 255).astype(np.uint8))
dr = ImageDraw.Draw(out, "RGBA")


def font(path, size, index=0):
    return ImageFont.truetype(path, int(size * K), index=index)


AV = "/System/Library/Fonts/Avenir Next.ttc"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
f_title = font(AV, 52, 0)     # Avenir Next Bold
f_eyebrow = font(MONO, 15)
f_stat = font(AV, 30, 0)
f_label = font(MONO, 13)
f_small = font(AV, 18, 5)     # Avenir Next Medium
f_tag = font(MONO, 14)

GOLD = (233, 176, 74)
ICE = (190, 222, 255)
WHITE = (246, 244, 238)
DIM = (170, 176, 196)

def draw_arrow(x, ymid, length, thick, col):
    """Right-pointing arrow (Avenir Next has no arrow glyph); returns its width."""
    head = thick * 3.2
    dr.line([(x, ymid), (x + length - head * 0.6, ymid)], fill=col, width=int(thick))
    dr.polygon([(x + length, ymid), (x + length - head, ymid - head * 0.75),
                (x + length - head, ymid + head * 0.75)], fill=col)
    return length


# Detection reticle around the supernova, like a survey cutout.
b = 74 * K
L = 16 * K
for (cx, cy, ex, ey) in ((-1, -1, 1, 0), (-1, -1, 0, 1), (1, -1, -1, 0), (1, -1, 0, 1),
                         (-1, 1, 1, 0), (-1, 1, 0, -1), (1, 1, -1, 0), (1, 1, 0, -1)):
    x0, y0 = sx + cx * b, sy + cy * b
    dr.line([(x0, y0), (x0 + ex * L, y0 + ey * L)], fill=GOLD + (235,), width=int(2 * K))
dr.text((sx - b, sy - b - 40 * K), "SN  128 x 128 px", font=f_tag, fill=GOLD + (240,))
dr.text((sx - b, sy - b - 21 * K), "2 HMC chains, diffusion prior", font=f_tag, fill=ICE + (210,))

# Light curve along the bottom: fast rise, slow decline, with error bars.
x0c, x1c, base = 0.56 * W, 0.97 * W, 0.93 * H
ts = np.linspace(-0.2, 1.0, 26)
mags = np.where(ts < 0, np.exp(-(ts / 0.07) ** 2), np.exp(-ts / 0.32))
pts = [(x0c + (x1c - x0c) * (tt + 0.2) / 1.2, base - 92 * K * m) for tt, m in zip(ts, mags)]
dr.line(pts, fill=GOLD + (120,), width=int(1.5 * K))
for (px, py), m in zip(pts, mags):
    e = (3 + 5 * (1 - m)) * K
    dr.line([(px, py - e), (px, py + e)], fill=GOLD + (150,), width=int(1 * K))
    dr.ellipse([px - 2.6 * K, py - 2.6 * K, px + 2.6 * K, py + 2.6 * K], fill=GOLD + (240,))
dr.line([(x0c, base + 6 * K), (x1c, base + 6 * K)], fill=DIM + (90,), width=int(1 * K))
dr.text((x0c, base + 10 * K), "light curve", font=f_label, fill=DIM + (200,))

# Left column: eyebrow, title, stats, footer.
X = 64 * K
dr.text((X, 58 * K), "CanDIAPL CASE STUDY  /  novamac ON DCP", font=f_eyebrow, fill=GOLD + (255,))
y = 96 * K
for line in ("An hour of", "supernova sampling,", "done in two minutes."):
    dr.text((X, y), line, font=f_title, fill=WHITE + (255,))
    y += 62 * K

y += 26 * K
stats = (("54 min", "2 min", "JAX on 8 CPU cores  >  jax-js on a DCP worker", "→"),
         ("8.9 GB", "1.3 GB", "GPU memory per run", "→"),
         ("296251.3", "296251.0", "same answer: final log density, JAX vs jax-js", "≈"))
for a, bb, lab, arrow in stats:
    wa = dr.textlength(a, font=f_stat)
    dr.text((X, y), a, font=f_stat, fill=DIM + (255,))
    if arrow == "→":
        wr = draw_arrow(X + wa + 14 * K, y + 21 * K, 30 * K, 3 * K, GOLD + (255,)) + 4 * K
    else:
        dr.text((X + wa + 12 * K, y + 2 * K), arrow, font=f_stat, fill=GOLD + (255,))
        wr = dr.textlength(arrow, font=f_stat)
    dr.text((X + wa + wr + 24 * K, y), bb, font=f_stat, fill=WHITE + (255,))
    dr.text((X, y + 38 * K), lab, font=f_label, fill=DIM + (230,))
    y += 70 * K

dr.line([(X, H - 70 * K), (X + 40 * K, H - 70 * K)], fill=GOLD + (255,), width=int(2 * K))
fx = X
for i, word in enumerate(("JAX", "JavaScript", "WebGPU", "DCP")):
    if i:
        fx += draw_arrow(fx + 10 * K, H - 45 * K, 18 * K, 2 * K, GOLD + (255,)) + 20 * K
    dr.text((fx, H - 58 * K), word, font=f_small, fill=WHITE + (235,))
    fx += dr.textlength(word, font=f_small)

out.save(OUT, optimize=True)
print("wrote", OUT, out.size)
