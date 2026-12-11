"""Render synthetic EAN-13 scenes and export tight, axis-aligned YOLO boxes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, __version__ as pillow_version


LEFT = (
    "0001101", "0011001", "0010011", "0111101", "0100011",
    "0110001", "0101111", "0111011", "0110111", "0001011",
)
PARITY = (
    "LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
    "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL",
)
INVERT = str.maketrans("01", "10")
CANVASES = ((900, 720), (720, 900), (900, 660), (1100, 780), (780, 1100))
PALETTES = (
    ((204, 165, 111), (135, 78, 43), (239, 221, 186)),
    ((142, 44, 43), (87, 24, 28), (250, 229, 173)),
    ((32, 93, 118), (19, 53, 74), (230, 239, 220)),
    ((75, 112, 75), (33, 71, 53), (238, 231, 196)),
    ((220, 210, 173), (179, 153, 111), (68, 53, 45)),
    ((173, 111, 62), (120, 60, 40), (253, 235, 193)),
    ((116, 68, 128), (68, 37, 85), (238, 219, 249)),
    ((204, 182, 52), (137, 100, 24), (250, 237, 189)),
    ((202, 206, 213), (63, 74, 87), (237, 245, 255)),
)
PRODUCTS = ("OAT FLAKES", "PASTA", "GREEN TEA", "RICE", "COCOA", "CEREAL")
FORMS = ("carton", "pouch", "bottle")
SURFACES = {
    "wood": ((122, 85, 55), (165, 132, 86), (85, 60, 40)),
    "stone": ((148, 143, 137), (75, 82, 88), (197, 191, 178)),
    "tile": ((202, 203, 191), (147, 161, 160), (91, 99, 111)),
    "fabric": ((141, 113, 101), (87, 105, 128), (173, 161, 134)),
}


def ean13(payload):
    digits = list(map(int, payload))
    check = -sum(n * (1 if i % 2 == 0 else 3) for i, n in enumerate(digits)) % 10
    digits.append(check)
    left = [
        LEFT[n] if mode == "L" else LEFT[n].translate(INVERT)[::-1]
        for n, mode in zip(digits[1:7], PARITY[digits[0]])
    ]
    right = [LEFT[n].translate(INVERT) for n in digits[7:]]
    return "101" + "".join(left) + "01010" + "".join(right) + "101", digits


def barcode(payload, rng):
    pattern, digits = ean13(payload)
    module = 5
    left = 65
    paper = rng.choice(((245, 241, 227), (240, 241, 235), (232, 223, 201), (224, 227, 214)))
    patch = Image.new("RGB", (590, 246), paper)
    mask = Image.new("L", patch.size)
    image_draw, mask_draw = ImageDraw.Draw(patch), ImageDraw.Draw(mask)
    ink = rng.choice(((23, 25, 24), (37, 34, 31), (40, 48, 63)))
    guards = {0, 2, 46, 48, 92, 94}
    for i, bit in enumerate(pattern):
        if bit == "1":
            x = left + i * module
            box = (x, 21, x + module - 1, 195 if i in guards else 181)
            image_draw.rectangle(box, fill=ink)
            mask_draw.rectangle(box, fill=255)
    digits_font = ImageFont.load_default(size=31)
    centers = [left - 20]
    centers += [left + (3 + (i + 0.5) * 7) * module for i in range(6)]
    centers += [left + (50 + (i + 0.5) * 7) * module for i in range(6)]
    for x, digit in zip(centers, digits):
        image_draw.text((x, 201), str(digit), fill=ink, font=digits_font, anchor="mt")
    return patch, mask


def material(size, color, rng, grain):
    width, height = size
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    light = 1 - rng.uniform(0.07, 0.19) * (x * x + y * y) + rng.uniform(-0.18, 0.18) * x
    texture = rng.standard_normal((height, width), dtype=np.float32) * grain
    texture += 2 * np.sin(rng.uniform(10, 29) * y + x * 2)
    pixels = light[..., None] * np.array(color, dtype=np.float32) + texture[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def background(canvas, surface, rng, noise):
    w, h = canvas
    color = rng.choice(SURFACES[surface])
    backdrop = material(canvas, color, noise, 4)
    detail = Image.new("RGBA", canvas)
    draw = ImageDraw.Draw(detail)
    if surface == "wood":
        for _ in range(170):
            y = rng.randrange(h)
            offset = rng.randrange(-9, 10)
            draw.line([(0, y), (w // 3, y + offset), (w * 2 // 3, y - offset), (w, y)],
                      fill=(45, 25, 16, rng.randint(8, 36)), width=rng.randrange(1, 4))
    elif surface == "stone":
        for _ in range(300):
            x, y = rng.randrange(w), rng.randrange(h)
            r = rng.randrange(1, 7)
            draw.ellipse((x, y, x + r, y + r), fill=(*rng.choice(((24, 24, 24), (248, 245, 238))), 34))
    elif surface == "tile":
        step = rng.randint(170, 345)
        grout = (41, 40, 39, 83)
        for x in range(rng.randrange(step), w, step):
            draw.line((x, 0, x, h), fill=grout, width=5)
        for y in range(rng.randrange(step), h, step):
            draw.line((0, y, w, y), fill=grout, width=5)
    else:
        for x in range(0, w, 4):
            draw.line((x, 0, x, h), fill=(30, 23, 20, 18))
        for y in range(0, h, 5):
            draw.line((0, y, w, y), fill=(245, 232, 214, 19))
    return Image.alpha_composite(backdrop.convert("RGBA"), detail.filter(ImageFilter.GaussianBlur(0.8))).convert("RGB")


def package_surface(payload, form, rng, noise):
    base, dark, light = rng.choice(PALETTES)
    panel = material((960, 720), base, noise, 3)
    draw = ImageDraw.Draw(panel, "RGBA")
    header = rng.randint(78, 111)
    draw.rectangle((0, 0, 959, header), fill=(*dark, 230))
    draw.rectangle((0, rng.randint(612, 653), 959, 719), fill=(*dark, 150))
    if rng.random() < 0.5:
        draw.polygon([(590, 0), (960, 0), (960, 720), (420, 720)], fill=(*light, 34))
    else:
        draw.ellipse((rng.randint(480, 710), 113, 1000, 585), fill=(*light, 55))
    headline = ImageFont.load_default(size=47)
    small = ImageFont.load_default(size=20)
    draw.text((48, 24), rng.choice(PRODUCTS), font=headline, fill=light)
    draw.text((50, 129), "INGREDIENTS  /  NUTRITION", font=small, fill=dark)
    width = rng.randint(310, 480) if form == "bottle" else rng.randint(325, 580)
    label, bars = barcode(payload, rng)
    height = round(width * label.height / label.width * rng.uniform(0.73, 1.08))
    size = (width, height)
    left, right = (163, 798) if form == "bottle" else (54, 906)
    offset = (rng.randint(left, right - width), rng.randint(300, 608 - height))
    for y in range(172, offset[1] - 16, 19):
        draw.line((52, y, rng.randint(365, 755), y), fill=(*dark, 135), width=rng.randrange(2, 5))
    draw.text((50, 653), f"NET WT  {rng.choice((150, 250, 400, 500))} g", font=small, fill=light)
    silhouette = Image.new("L", panel.size)
    outline = ImageDraw.Draw(silhouette)
    if form == "carton":
        outline.rounded_rectangle((0, 0, 959, 719), radius=8, fill=255)
        draw.rectangle((0, 695, 959, 719), fill=(22, 18, 15, 105))
        draw.line((4, 16, 950, 16, 950, 697), fill=(255, 255, 255, 80), width=3)
    elif form == "pouch":
        outline.polygon([(32, 4), (935, 18), (915, 103), (952, 604), (929, 713),
                         (31, 707), (14, 611), (42, 106)], fill=255)
        for y in (36, 43, 50, 667, 674, 681):
            draw.line((31, y, 932, y + 7), fill=(30, 22, 20, 70), width=3)
        for x in (68, 871):
            draw.line((x, 94, x + 20, 265, x - 14, 521, x + 11, 676), fill=(255, 255, 240, 54), width=14)
    else:
        outline.rounded_rectangle((104, 140, 855, 712), radius=104, fill=255)
        outline.polygon([(105, 252), (139, 159), (352, 101), (352, 75), (608, 75),
                         (608, 101), (820, 159), (855, 252)], fill=255)
        outline.rounded_rectangle((338, 13, 622, 89), radius=11, fill=255)
        draw.rectangle((338, 13, 622, 89), fill=(*dark, 255))
        for x in range(349, 621, 13):
            draw.line((x, 19, x, 80), fill=(255, 255, 255, 39), width=4)
        draw.rounded_rectangle((133, 204, 827, 640), radius=31, fill=(*light, 155))
        draw.text((177, 247), rng.choice(("LIQUID SOAP", "JUICE", "SHAMPOO")), font=headline, fill=dark)
        draw.line((176, 314, 682, 314), fill=(*dark, 115), width=3)
    label = label.resize(size, Image.Resampling.LANCZOS)
    if rng.random() < 0.55:
        x, y = offset
        draw.rounded_rectangle((x + 1, y + 2, x + width + 2, y + height + 3), radius=5, fill=(24, 21, 18, 88))
    panel.paste(label, offset)
    panel.putalpha(silhouette)
    mask = Image.new("L", panel.size)
    mask.paste(bars.resize(size, Image.Resampling.NEAREST), offset)
    return panel, ImageChops.multiply(mask, silhouette)


def camera_projection(source, canvas, rng, distant):
    width, height = canvas
    scale = rng.uniform(0.23, 0.36) if distant else rng.uniform(0.61, 1.25)
    half_w = width * scale / 2
    half_h = height * scale * rng.uniform(0.40, 0.58)
    turns = rng.choice((0, 0, 0, 1, 2, 3))
    angle = turns * math.pi / 2 + rng.uniform(-0.43, 0.43)
    if turns % 2:
        half_w, half_h = half_h, half_w
    cosine, sine = math.cos(angle), math.sin(angle)
    center = (width * rng.uniform(0.32, 0.68), height * rng.uniform(0.32, 0.68))
    corners = []
    for x, y in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)):
        x *= rng.uniform(0.80, 1.19)
        y *= rng.uniform(0.80, 1.19)
        corners.append((center[0] + x * cosine - y * sine, center[1] + x * sine + y * cosine))
    equations, values = [], []
    for (x, y), (u, v) in zip(corners, ((0, 0), (source[0], 0), source, (0, source[1]))):
        equations.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
        values.extend((u, v))
    return tuple(np.linalg.solve(equations, values))


def scene(seed, payload, form, distant):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    canvas = rng.choice(CANVASES)
    panel, bars = package_surface(payload, form, rng, noise)
    projection = camera_projection(panel.size, canvas, rng, distant)
    box = bars.transform(canvas, Image.Transform.PERSPECTIVE, projection, Image.Resampling.NEAREST).getbbox()
    if not box or min(box[2] - box[0], box[3] - box[1]) < 20:
        return None
    if box[0] < 2 or box[1] < 2 or box[2] > canvas[0] - 2 or box[3] > canvas[1] - 2:
        return None
    area_fraction = (box[2] - box[0]) * (box[3] - box[1]) / math.prod(canvas)
    if distant and area_fraction >= 0.012:
        return None
    surface = rng.choice(tuple(SURFACES))
    scene_image = background(canvas, surface, rng, noise)
    warped = panel.transform(canvas, Image.Transform.PERSPECTIVE, projection, Image.Resampling.BICUBIC)
    alpha = warped.getchannel("A")
    shadow = Image.new("L", canvas)
    shadow.paste(alpha.point(lambda value: value // 2), (rng.randint(-14, 20), rng.randint(9, 23)))
    scene_image.paste((30, 24, 17), (0, 0), shadow.filter(ImageFilter.GaussianBlur(16)))
    scene_image.paste(warped, (0, 0), warped)
    w, h = canvas
    glare = rng.random() < (0.45 if form in ("pouch", "bottle") else 0.13)
    if glare:
        x = rng.randint(box[0], box[2])
        y = rng.randint(box[1], box[3])
        width = rng.randint(25, 110)
        reflection = Image.new("L", canvas)
        ImageDraw.Draw(reflection).line((x - width, y - h // 3, x + width, y + h // 3),
                                        fill=rng.randint(48, 100), width=width)
        reflection = reflection.filter(ImageFilter.GaussianBlur(width / 2.7))
        scene_image.paste((255, 251, 234), (0, 0), ImageChops.multiply(reflection, alpha))
    light = rng.choices(("normal", "dim", "bright"), weights=(75, 15, 10))[0]
    brightness_range = {"normal": (0.88, 1.10), "dim": (0.65, 0.87), "bright": (1.11, 1.28)}[light]
    brightness = rng.uniform(*brightness_range)
    scene_image = ImageEnhance.Brightness(scene_image).enhance(brightness)
    blur = rng.uniform(0.04, 0.30) if distant else rng.uniform(0.08, 1.05)
    settings = {"surface": surface, "lighting": light, "brightness": brightness, "glare": glare, "blur_radius": blur}
    return scene_image.filter(ImageFilter.GaussianBlur(blur)), box, settings


def yolo_line(box, size):
    x1, y1, x2, y2 = box
    w, h = size
    values = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
    return "0 " + " ".join(f"{v:.8f}" for v in values) + "\n"


def render_sample(job):
    output, index, payload, seed = job
    form = FORMS[index % len(FORMS)]
    distant = index % 72 < len(FORMS)
    seeds = random.Random(seed)
    for attempt in range(64):
        local_seed = seeds.getrandbits(64)
        rendered = scene(local_seed, payload, form, distant)
        if rendered is not None:
            break
    else:
        raise RuntimeError(f"Could not place barcode in frame {index + 1}")
    image, box, settings = rendered
    stem = f"synthetic_barcode_{index + 1:05d}"
    image_path = f"images/{stem}.jpg"
    label_path = f"labels/{stem}.txt"
    image.save(output / image_path, quality=92)
    (output / label_path).write_text(yolo_line(box, image.size), encoding="ascii")
    _, digits = ean13(payload)
    return {
        "image": image_path, "label": label_path, "seed": local_seed,
        "method": "procedural_compositing", "package": form, "distant": distant,
        "ean13": "".join(map(str, digits)), "width": image.width, "height": image.height,
        "bbox_xyxy": box, "rejected_geometry": attempt, **settings,
    }


def validate(output, samples, count):
    image_hashes, pixel_hashes = set(), set()
    areas = []
    for sample in samples:
        path = output / sample["image"]
        with Image.open(path) as image:
            image.load()
            w, h = image.size
            if image.format != "JPEG" or (w, h) != (sample["width"], sample["height"]):
                raise ValueError(f"Image does not match manifest: {path}")
            pixel_hashes.add((image.size, sha256(image.tobytes()).hexdigest()))
        digest = sha256(path.read_bytes()).hexdigest()
        image_hashes.add(digest)
        sample["image_sha256"] = digest
        class_id, x, y, bw, bh = map(float, (output / sample["label"]).read_text().split())
        if class_id != 0 or not (0 <= x - bw / 2 < x + bw / 2 <= 1 and 0 <= y - bh / 2 < y + bh / 2 <= 1):
            raise ValueError(f"Invalid YOLO box: {sample['label']}")
        coordinates = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
        if any(abs(actual - expected) > 0.001 for actual, expected in zip(coordinates, sample["bbox_xyxy"])):
            raise ValueError(f"YOLO and pixel boxes disagree: {sample['label']}")
        areas.append(bw * bh)
    images = {file.name for file in (output / "images").glob("*.jpg")}
    labels = {file.name for file in (output / "labels").glob("*.txt")}
    if not count == len(images) == len(labels) == len(image_hashes) == len(pixel_hashes):
        raise ValueError("Unexpected file count or exact image duplicate")
    return {
        "accepted": count, "bounding_boxes": count, "unique_files": len(image_hashes),
        "unique_decoded_images": len(pixel_hashes), "rejected_geometry": sum(s["rejected_geometry"] for s in samples),
        "methods": dict(Counter(s["method"] for s in samples)),
        "packages": dict(Counter(s["package"] for s in samples)),
        "surfaces": dict(Counter(s["surface"] for s in samples)),
        "lighting": dict(Counter(s["lighting"] for s in samples)),
        "with_glare": sum(s["glare"] for s in samples),
        "box_area_below_1_percent": sum(a < 0.01 for a in areas),
        "median_box_area_percent": round(float(np.median(areas) * 100), 2),
    }


def save_preview(output, samples, seed):
    selection = random.Random(seed)
    distant = [s for s in samples if s["distant"]]
    regular = [s for s in samples if not s["distant"]]
    chosen = selection.sample(regular, min(12, len(regular))) + selection.sample(distant, min(4, len(distant)))
    preview = Image.new("RGB", (4 * 304, ((len(chosen) + 3) // 4) * 267), (245, 246, 247))
    text = ImageDraw.Draw(preview)
    for index, sample in enumerate(chosen):
        with Image.open(output / sample["image"]) as image:
            tile = image.copy()
        tile.thumbnail((288, 232))
        sx, sy = tile.width / sample["width"], tile.height / sample["height"]
        x1, y1, x2, y2 = sample["bbox_xyxy"]
        ImageDraw.Draw(tile).rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline="#ff4b35", width=2)
        x, y = index % 4 * 304, index // 4 * 267
        preview.paste(tile, (x + (304 - tile.width) // 2, y + 7))
        number = Path(sample["image"]).stem.rsplit("_", 1)[1]
        text.text((x + 12, y + 241), f"{number} / {sample['package']} / {sample['surface']}", fill="#222222")
    preview.save(output / "preview.png")


def generate(output, count, seed, workers):
    generator = random.Random(seed)
    (output / "images").mkdir()
    (output / "labels").mkdir()
    payloads = generator.sample(range(10**11), count)
    jobs = [
        (output, index, f"2{payload:011d}", generator.getrandbits(64))
        for index, payload in enumerate(payloads)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = []
        for number, sample in enumerate(pool.map(render_sample, jobs, chunksize=8), start=1):
            samples.append(sample)
            if number % 200 == 0 or number == count:
                print(f"Rendered {number}/{count}", flush=True)
    checks = validate(output, samples, count)
    manifest = {
        "seed": seed, "classes": ["barcode"], "usage": "training_only", "real_source_images": 0,
        "pillow_version": pillow_version, "numpy_version": np.__version__,
        "checks": checks, "samples": samples,
    }
    (output / "classes.txt").write_text("barcode\n", encoding="ascii")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    save_preview(output, samples, seed)
    print(f"Validated {count} image and box pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Destination directory that does not exist yet")
    parser.add_argument("--count", type=int, default=30, help="Number of generated images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.output.exists():
        parser.error("count and workers must be positive and output must not exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        generate(staged, args.count, args.seed, args.workers)
        staged.rename(args.output)
    print(f"Generated {args.count} images and annotations in {args.output}")


if __name__ == "__main__":
    main()
