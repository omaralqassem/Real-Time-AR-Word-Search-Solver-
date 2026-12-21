import json
import os
import random
import string
import unicodedata
import matplotlib

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARABIC_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
ARABIC_ALPHABET = np.array(ARABIC_LETTERS)
DOTS = {"ب": (1, 1), "ت": (2, 0), "ث": (3, 0), "ج": (1, 1), "خ": (1, 0), "ذ": (1, 0), "ز": (1, 0), "ش": (3, 0),
        "ض": (1, 0), "ظ": (1, 0), "غ": (1, 0), "ف": (1, 0), "ق": (2, 0), "ك": (1, 0), "ن": (1, 0), "ي": (2, 1)}
DOT_COUNT, DOT_UNDER = np.array([DOTS.get(ch, (0, 0)) for ch in ARABIC_LETTERS], dtype=np.float32).T
VARIANTS = {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"}
RIGHT_JOIN_ONLY = set("ادذرزوةؤأإآى")
TEMPLATE_FONTS = ["arial.ttf", "tahoma.ttf", "segoeui.ttf", "times.ttf"]
PATCH_SIZE, DOT_PENALTY, POS_PENALTY = 32, 0.12, 0.15


def _crop(img, ratio):
    h, w = img.shape
    mh, mw = int(h * ratio), int(w * ratio)
    return img[mh:h - mh, mw:w - mw] if (h > 2 * mh + 4 and w > 2 * mw + 4) else img


def _norm_rows(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def has_arabic(text):
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def detect_language(words_file):
    try:
        with open(words_file, "r", encoding="utf-8-sig") as f:
            return "ar" if has_arabic(f.read()) else "en"
    except OSError:
        return "en"


def normalize_arabic_word(token):
    return "".join(c for c in (VARIANTS.get(ch, ch) for ch in token) if c in ARABIC_LETTERS)


def find_font(names):
    folders = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")]
    try:
        folders.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf"))
    except ImportError:
        pass
    hits = (next((p for f in folders if os.path.isfile(p := os.path.join(f, n))), None) for n in names)
    return [p for p in hits if p]


def _joining_forms():
    forms = {}
    for code in range(0xFE70, 0xFF00):
        parts = unicodedata.decomposition(chr(code)).split()
        if len(parts) == 2 and parts[0].startswith("<"):
            forms.setdefault(chr(int(parts[1], 16)), {})[parts[0].strip("<>")] = chr(code)
    return forms


FORMS = _joining_forms()


def shape_arabic_word(word):
    glyphs = []
    for i, ch in enumerate(word):
        prev_j = i > 0 and word[i - 1] in FORMS and word[i - 1] not in RIGHT_JOIN_ONLY
        next_j = ch in FORMS and ch not in RIGHT_JOIN_ONLY and i + 1 < len(word) and word[i + 1] in FORMS
        form = "medial" if prev_j and next_j else "final" if prev_j else "initial" if next_j else "isolated"
        glyphs.append(FORMS.get(ch, {}).get(form, ch))
    return "".join(reversed(glyphs)).translate(str.maketrans("()[]", ")(]["))


def visual_text(text):
    if not has_arabic(text):
        return text
    return " ".join(shape_arabic_word(t) if has_arabic(t) else t for t in reversed(text.split(" ")))


def _ui_font(px):
    if not (paths := find_font(["segoeui.ttf", "tahoma.ttf", "arial.ttf", "DejaVuSans.ttf"])):
        raise RuntimeError("No Arabic font found (Tahoma / Arial / DejaVu Sans)")
    return ImageFont.truetype(paths[0], px)


def text_width(text, font_scale=0.5, thickness=1):
    if text.isascii():
        return cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]
    return int(_ui_font(int(font_scale * 36)).getlength(visual_text(text)))


def put_text(img, text, org, font_scale=0.5, color=(255, 255, 255), thickness=1):
    if text.isascii():
        cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)
        return img
    font, vis = _ui_font(int(font_scale * 36)), visual_text(text)
    l, t, r, b = font.getbbox(vis, anchor="ls")
    mask = Image.new("L", (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(mask).text((2 - l, 2 - t), vis, font=font, fill=255, anchor="ls", stroke_width=int(thickness >= 2))
    m = np.asarray(mask, np.float32) / 255.0
    x0, y0 = int(org[0] + l - 2), int(org[1] + t - 2)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(img.shape[1], x0 + m.shape[1]), min(img.shape[0], y0 + m.shape[0])
    if cx0 < cx1 and cy0 < cy1:
        m = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        is_color = img.ndim == 3
        m, col = (m[..., None], np.array(color, np.float32)) if is_color else (m, float(np.max(color)))
        img[cy0:cy1, cx0:cx1] = np.clip(img[cy0:cy1, cx0:cx1].astype(np.float32) * (1 - m) + col * m, 0, 255).astype(img.dtype)
    return img


def split_body_and_dots(binary, min_area=3):
    num, labels, stats, cents = cv.connectedComponentsWithStats(binary, connectivity=8)
    ih, iw = binary.shape
    comps = [i for i in range(1, num) if stats[i, cv.CC_STAT_AREA] >= min_area
             and 0.08 * iw <= cents[i][0] <= 0.92 * iw and 0.08 * ih <= cents[i][1] <= 0.92 * ih]
    if not comps:
        return None, []
    body = max(comps, key=lambda i: stats[i, cv.CC_STAT_AREA])
    return (labels == body).astype(np.uint8) * 255, [cents[i] for i in comps if i != body]


def letter_patch(body, dots, size=PATCH_SIZE, pad=7):
    canvas = np.zeros((size, size), np.float32)
    if body is None:
        return canvas
    ys, xs = np.nonzero(body)
    x0, y0 = xs.min(), ys.min()
    h, w = ys.max() - y0 + 1, xs.max() - x0 + 1
    scale = (size - 2 * pad) / max(h, w)
    resized = cv.resize(body[y0:y0 + h, x0:x0 + w], (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    yo, xo = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[yo:yo + resized.shape[0], xo:xo + resized.shape[1]] = resized > 127
    for cx, cy in dots:
        canvas[int(np.clip(yo + (cy - y0) * scale, 0, size - 1)), int(np.clip(xo + (cx - x0) * scale, 0, size - 1))] = 0.5
    return canvas


def normalize_cell_patch_ar(cell_gray, size=PATCH_SIZE, margin_ratio=0.14):
    inner = _crop(cell_gray, margin_ratio)
    block_size = max(11, (min(inner.shape) // 2) | 1)
    binary = cv.adaptiveThreshold(inner, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block_size, 20)
    return letter_patch(*split_body_and_dots(binary), size=size)


def extract_cells_and_features_ar(gray, rows, cols, size=PATCH_SIZE, margin_ratio=0.14):
    ys, xs = np.linspace(0, gray.shape[0], rows + 1, dtype=int), np.linspace(0, gray.shape[1], cols + 1, dtype=int)
    raw = [[gray[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] for c in range(cols)] for r in range(rows)]
    patches = np.array([[normalize_cell_patch_ar(c, size, margin_ratio) for c in row] for row in raw], np.float32)
    return patches, (patches == 0.5).sum(axis=(2, 3)).astype(np.int32), np.ones((rows, cols), np.float32), [[_crop(c, 0.10) for c in row] for row in raw]


def generate_arabic_templates(size=PATCH_SIZE, thicknesses=(0, 1, 2)):
    paths = find_font(TEMPLATE_FONTS) or find_font(["DejaVuSans.ttf"])
    if not paths:
        raise RuntimeError("No Arabic font found for the templates (Arial / Tahoma / DejaVu Sans)")
    vectors = []
    for ch in ARABIC_LETTERS:
        for path in paths:
            for thick in thicknesses:
                raw = Image.new("L", (128, 128), 0)
                ImageDraw.Draw(raw).text((64, 64), ch, font=ImageFont.truetype(path, 64), fill=255, anchor="mm", stroke_width=thick, stroke_fill=255)
                body, _ = split_body_and_dots(((np.asarray(raw) > 127) * 255).astype(np.uint8))
                vectors.append((letter_patch(body, [], size) >= 0.75).ravel())
    return {"lang": "ar", "size": size, "matrix": _norm_rows(np.stack(vectors).astype(np.float32)),
            "per_letter": len(paths) * len(thicknesses), "alphabet": ARABIC_ALPHABET}


def classify_scores_ar(patches_2d, template_bank, holes_2d=None, use_secondary_features=True):
    rows, cols, size, _ = patches_2d.shape
    flat = patches_2d.reshape(rows * cols, size, size)
    non_empty = np.count_nonzero(flat.reshape(len(flat), -1), axis=1) > 0
    body = _norm_rows((flat >= 0.75).reshape(len(flat), -1).astype(np.float32))
    scores = (body @ template_bank["matrix"].T).reshape(len(flat), 28, template_bank["per_letter"]).max(axis=2)
    if use_secondary_features:
        marks = (flat > 0.25) & (flat < 0.75)
        count = marks.sum(axis=(1, 2)).astype(np.float32)
        rows_any = (flat >= 0.75).any(axis=2)
        top = rows_any.argmax(axis=1)
        height = np.maximum(size - 1 - rows_any[:, ::-1].argmax(axis=1) - top + 1, 1)
        under = (((marks * np.arange(size)[None, :, None]).sum(axis=(1, 2)) / np.maximum(count, 1) + 0.5 - top) / height > 0.4).astype(np.float32)
        scores -= DOT_PENALTY * np.abs(count[:, None] - DOT_COUNT[None, :])
        scores -= POS_PENALTY * ((count[:, None] > 0) & (DOT_COUNT[None, :] > 0)) * (under[:, None] != DOT_UNDER[None, :])
    return np.clip(scores, -1.0, 1.0), non_empty


def bold_font(px):
    return ImageFont.truetype(find_font(["arialbd.ttf", "tahomabd.ttf", "DejaVuSans-Bold.ttf"])[0], px)


def draw_letter(draw, ch, cx, cy, font, fill=17):
    l, t, r, b = font.getbbox(ch)
    draw.text((cx - (l + r) / 2, cy - (t + b) / 2), ch, font=font, fill=fill)


def render_grid(grid, cell_px, blur=0.0):
    size, hi = len(grid), 96
    img = Image.new("L", (size * hi, size * hi), 250)
    d, font = ImageDraw.Draw(img), bold_font(int(hi * 0.58))
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            draw_letter(d, ch, (c + 0.5) * hi, (r + 0.5) * hi, font)
    d.rectangle([0, 0, size * hi - 1, size * hi - 1], outline=17, width=int(hi * 0.10))
    cam = cv.resize(np.asarray(img), (size * cell_px, size * cell_px), interpolation=cv.INTER_AREA)
    if blur > 0:
        cam = cv.GaussianBlur(cam, (0, 0), blur)
    return cv.resize(cam, (size * 48, size * 48), interpolation=cv.INTER_LINEAR)


def evaluate_reader(lang, bank, cell_px, blur=0.0, n_grids=6, size=12, use_dots=True):
    from .search import classify_patch_grid, extract_cells_and_features
    alphabet = ARABIC_LETTERS if lang == "ar" else list(string.ascii_uppercase)
    truth, pred, dotted, dots_ok = [], [], 0, 0
    for g in range(n_grids):
        rng = random.Random(100 + g)
        grid = [[rng.choice(alphabet) for _ in range(size)] for _ in range(size)]
        patches, holes, aspect, _ = extract_cells_and_features(render_grid(grid, cell_px, blur), size, size, size=bank["size"], lang=lang)
        letters, _, _ = classify_patch_grid(patches, bank, holes, aspect, use_dots, top_k=1)
        truth += grid
        pred += letters
        if lang == "ar":
            exp = np.array([[DOT_COUNT[ARABIC_LETTERS.index(ch)] for ch in row] for row in grid])
            mask = exp > 0
            dotted += int(mask.sum())
            dots_ok += int((mask & (holes == exp)).sum())
    acc = sum(t == p for tr, pr in zip(truth, pred) for t, p in zip(tr, pr)) / (len(truth) * size)
    return acc, dots_ok / max(dotted, 1), truth, pred


def benchmark_b1(results_path="./res/1_benchmark_results.json", out_dir="b1_results"):
    from .search import generate_letter_templates, save_confusion_matrix_report
    os.makedirs(out_dir, exist_ok=True)
    banks = {"ar": generate_letter_templates(lang="ar"), "en": generate_letter_templates(size=24)}
    sizes = [48, 40, 32, 28, 24, 20]
    res = {lang: {c: evaluate_reader(lang, bank, c) for c in sizes} for lang, bank in banks.items()}
    acc = {lang: {c: v[0] for c, v in d.items()} for lang, d in res.items()}
    smallest = lambda lang: min([c for c in sizes if acc[lang][c] >= 0.95], default=None)
    summary = {
        "grid_size": "12x12",
        "trials": 6,
        "ar_accuracy_cell32": round(acc["ar"][32], 3),
        "en_accuracy_cell32": round(acc["en"][32], 3),
        "ar_accuracy_without_dots_cell32": round(evaluate_reader("ar", banks["ar"], 32, use_dots=False)[0], 3),
        "ar_dots_read_cell32": round(res["ar"][32][1], 3),
        "ar_accuracy_blur1_cell40": round(evaluate_reader("ar", banks["ar"], 40, 1.0)[0], 3),
        "en_accuracy_blur1_cell40": round(evaluate_reader("en", banks["en"], 40, 1.0)[0], 3),
        "smallest_cell_px_for_95pct": {"ar": smallest("ar"), "en": smallest("en")},
        "ar_accuracy_by_cell_px": {str(c): round(v, 3) for c, v in acc["ar"].items()},
        "en_accuracy_by_cell_px": {str(c): round(v, 3) for c, v in acc["en"].items()},
    }
    for lang, bank in banks.items():
        _, _, truth, pred = evaluate_reader(lang, bank, 32, 0.0, n_grids=12)
        labels = ARABIC_LETTERS if lang == "ar" else list(string.ascii_uppercase)
        rep = save_confusion_matrix_report(truth, pred, os.path.join(out_dir, f"confusion_{lang}.png"), labels=labels)
        summary[f"{lang}_top_confused_pairs"] = [f"{t}->{p}:{n}" for (t, p), n in rep["top_errors"][:5]]
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    print(f"Saved results to: {results_path}")


if __name__ == "__main__":
    benchmark_b1()