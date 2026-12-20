import argparse
import json
import os
import random
import string
import unicodedata
from typing import List

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

 
ARABIC_LETTERS: List[str] = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
ARABIC_ALPHABET = np.array(ARABIC_LETTERS)
# (number of dots, 1 = dots under the body / 0 = over it). ك: its little inner stroke counts as one dot
DOTS = {"ب": (1, 1), "ت": (2, 0), "ث": (3, 0), "ج": (1, 1), "خ": (1, 0), "ذ": (1, 0), "ز": (1, 0), "ش": (3, 0),
        "ض": (1, 0), "ظ": (1, 0), "غ": (1, 0), "ف": (1, 0), "ق": (2, 0), "ك": (1, 0), "ن": (1, 0), "ي": (2, 1)}
DOT_COUNT = np.array([DOTS.get(ch, (0, 0))[0] for ch in ARABIC_LETTERS], dtype=np.float32)
DOT_UNDER = np.array([DOTS.get(ch, (0, 0))[1] for ch in ARABIC_LETTERS], dtype=np.float32)
VARIANTS = {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"}
RIGHT_JOIN_ONLY = set("ادذرزوةؤأإآى")  # letters that do not connect to the next letter
TEMPLATE_FONTS = ["arial.ttf", "tahoma.ttf", "segoeui.ttf", "times.ttf"]
PATCH_SIZE = 32
DOT_PENALTY = 0.12
POS_PENALTY = 0.15


def has_arabic(text: str):
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def detect_language(words_file: str):
    """'ar' if the words file has Arabic letters, else 'en'."""
    try:
        with open(words_file, "r", encoding="utf-8-sig") as f:
            return "ar" if has_arabic(f.read()) else "en"
    except OSError:
        return "en"


def normalize_arabic_word(token: str):
    """Keep only the 28 letters of the grid (no tashkeel / tatweel; أ إ آ -> ا, ة -> ه, ...)."""
    return "".join(c for c in (VARIANTS.get(ch, ch) for ch in token) if c in ARABIC_LETTERS)


def find_font(names: List[str]):
    """Paths of the fonts that exist on this PC (Windows fonts folder, then matplotlib's DejaVu)."""
    folders = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")]
    try:
        import matplotlib
        folders.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf"))
    except ImportError:
        pass
    found = []
    for name in names:
        for folder in folders:
            if os.path.isfile(os.path.join(folder, name)):
                found.append(os.path.join(folder, name))
                break
    return found


# ---- drawing Arabic text (cv.putText can not draw Arabic) ----
def _joining_forms():
    """Unicode 'presentation forms' of every letter: isolated / final / initial / medial."""
    forms = {}
    for code in range(0xFE70, 0xFF00):
        parts = unicodedata.decomposition(chr(code)).split()
        if len(parts) == 2 and parts[0].startswith("<"):
            forms.setdefault(chr(int(parts[1], 16)), {})[parts[0].strip("<>")] = chr(code)
    return forms


FORMS = _joining_forms()


def shape_arabic_word(word: str):
    """Connect the letters of a word and return the glyphs in drawing order (left to right)."""
    glyphs = []
    for i, ch in enumerate(word):
        joins_prev = i > 0 and word[i - 1] in FORMS and word[i - 1] not in RIGHT_JOIN_ONLY
        joins_next = ch in FORMS and ch not in RIGHT_JOIN_ONLY and i + 1 < len(word) and word[i + 1] in FORMS
        form = "medial" if (joins_prev and joins_next) else "final" if joins_prev else "initial" if joins_next else "isolated"
        glyphs.append(FORMS.get(ch, {}).get(form, ch))
    return "".join(reversed(glyphs)).translate(str.maketrans("()[]", ")(]["))


def visual_text(text: str):
    """Arabic words are connected and the words of the label are placed right to left."""
    if not has_arabic(text):
        return text
    return " ".join(shape_arabic_word(t) if has_arabic(t) else t for t in reversed(text.split(" ")))


def _ui_font(px: int):
    paths = find_font(["segoeui.ttf", "tahoma.ttf", "arial.ttf", "DejaVuSans.ttf"])
    if not paths:
        raise RuntimeError("No Arabic font found (Tahoma / Arial / DejaVu Sans)")
    return ImageFont.truetype(paths[0], px)


def text_width(text: str, font_scale: float = 0.5, thickness: int = 1):
    if text.isascii():
        return cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]
    return int(_ui_font(int(font_scale * 36)).getlength(visual_text(text)))


def put_text(img, text: str, org, font_scale: float = 0.5, color=(255, 255, 255), thickness: int = 1):
    """cv.putText that also draws Arabic. Works on BGR images and on 1-channel masks."""
    if text.isascii():
        cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)
        return img
    font, vis = _ui_font(int(font_scale * 36)), visual_text(text)
    l, t, r, b = font.getbbox(vis, anchor="ls")
    mask = Image.new("L", (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(mask).text((2 - l, 2 - t), vis, font=font, fill=255, anchor="ls", stroke_width=int(thickness >= 2))
    m = np.asarray(mask, dtype=np.float32) / 255.0
    x0, y0 = int(org[0] + l - 2), int(org[1] + t - 2)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(img.shape[1], x0 + m.shape[1]), min(img.shape[0], y0 + m.shape[0])
    if cx0 >= cx1 or cy0 >= cy1:
        return img
    m = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    region = img[cy0:cy1, cx0:cx1].astype(np.float32)
    col = np.array(color, dtype=np.float32) if img.ndim == 3 else float(np.max(color))
    region = region * (1 - m[..., None] if img.ndim == 3 else 1 - m) + col * (m[..., None] if img.ndim == 3 else m)
    img[cy0:cy1, cx0:cx1] = np.clip(region, 0, 255).astype(img.dtype)
    return img


# ---- reading a letter ----
def split_body_and_dots(binary: np.ndarray, min_area: int = 3):
    """Connected Components: the biggest one is the body, the other small ones are the dots (their centers)."""
    num, labels, stats, cents = cv.connectedComponentsWithStats(binary, connectivity=8)
    ih, iw = binary.shape
    comps = [i for i in range(1, num) if stats[i, cv.CC_STAT_AREA] >= min_area
             and 0.08 * iw <= cents[i][0] <= 0.92 * iw and 0.08 * ih <= cents[i][1] <= 0.92 * ih]
    if not comps:
        return None, []
    body = max(comps, key=lambda i: stats[i, cv.CC_STAT_AREA])
    return (labels == body).astype(np.uint8) * 255, [cents[i] for i in comps if i != body]


def letter_patch(body, dots, size: int = PATCH_SIZE, pad: int = 7):
    """Body centered in a (size x size) canvas (1.0). Every dot is ONE pixel (0.5) at its place,
    so the dots turn with the patch when the solver tries the 4 rotations."""
    canvas = np.zeros((size, size), dtype=np.float32)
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


def normalize_cell_patch_ar(cell_gray: np.ndarray, size: int = PATCH_SIZE, margin_ratio: float = 0.14):
    """Strip the grid border, threshold the cell and return its patch (body + dot pixels)."""
    h, w = cell_gray.shape
    mh, mw = int(h * margin_ratio), int(w * margin_ratio)
    inner = cell_gray[mh:h - mh, mw:w - mw] if (h > 2 * mh + 4 and w > 2 * mw + 4) else cell_gray
    block_size = max(11, (min(inner.shape) // 2) | 1)
    binary = cv.adaptiveThreshold(inner, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block_size, 20)
    return letter_patch(*split_body_and_dots(binary), size=size)


def extract_cells_and_features_ar(gray: np.ndarray, rows: int, cols: int, size: int = PATCH_SIZE, margin_ratio: float = 0.14):
    """Arabic version of search.extract_cells_and_features: (patches, dots_grid, aspect_grid, raw_cells)."""
    h, w = gray.shape
    ys, xs = np.linspace(0, h, rows + 1, dtype=int), np.linspace(0, w, cols + 1, dtype=int)
    patches = np.zeros((rows, cols, size, size), dtype=np.float32)
    dots_grid = np.zeros((rows, cols), dtype=np.int32)
    aspect_grid = np.ones((rows, cols), dtype=np.float32)
    raw_cells: List[List[np.ndarray]] = []
    for r in range(rows):
        row_raw = []
        for c in range(cols):
            cell = gray[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            patches[r, c] = normalize_cell_patch_ar(cell, size, margin_ratio)
            dots_grid[r, c] = np.count_nonzero(patches[r, c] == 0.5)
            ch, cw = cell.shape
            mh, mw = int(ch * 0.10), int(cw * 0.10)
            row_raw.append(cell[mh:ch - mh, mw:cw - mw] if (ch > 2 * mh + 4 and cw > 2 * mw + 4) else cell)
        raw_cells.append(row_raw)
    return patches, dots_grid, aspect_grid, raw_cells


def generate_arabic_templates(size: int = PATCH_SIZE, thicknesses=(0, 1, 2)):
    """Isolated-form templates of the 28 letters (several fonts and thicknesses), BODY only: the dots are removed."""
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
    mat = np.stack(vectors).astype(np.float32)
    mat -= mat.mean(axis=1, keepdims=True)
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    return {"lang": "ar", "size": size, "matrix": mat, "per_letter": len(paths) * len(thicknesses), "alphabet": ARABIC_ALPHABET}


def classify_scores_ar(patches_2d: np.ndarray, template_bank: dict, holes_2d=None, use_secondary_features: bool = True):
    """(n_cells, 28) scores + non-empty mask. Step 1: body matching. Step 2: dots decide inside the group."""
    rows, cols, size, _ = patches_2d.shape
    n = rows * cols
    flat = patches_2d.reshape(n, size, size)
    non_empty = np.count_nonzero(flat.reshape(n, -1), axis=1) > 0
    body = (flat >= 0.75).reshape(n, -1).astype(np.float32)
    body -= body.mean(axis=1, keepdims=True)
    body /= np.maximum(np.linalg.norm(body, axis=1, keepdims=True), 1e-6)
    scores = (body @ template_bank["matrix"].T).reshape(n, 28, template_bank["per_letter"]).max(axis=2)
    if use_secondary_features:
        marks = (flat > 0.25) & (flat < 0.75)
        count = marks.sum(axis=(1, 2)).astype(np.float32)
        rows_any = (flat >= 0.75).any(axis=2)
        top = rows_any.argmax(axis=1)
        height = np.maximum(size - 1 - rows_any[:, ::-1].argmax(axis=1) - top + 1, 1)
        mean_row = (marks * np.arange(size)[None, :, None]).sum(axis=(1, 2)) / np.maximum(count, 1)
        under = ((mean_row + 0.5 - top) / height > 0.4).astype(np.float32)
        scores = scores - DOT_PENALTY * np.abs(count[:, None] - DOT_COUNT[None, :])
        scores = scores - POS_PENALTY * ((count[:, None] > 0) & (DOT_COUNT[None, :] > 0)) * (under[:, None] != DOT_UNDER[None, :])
    return np.clip(scores, -1.0, 1.0), non_empty


# ---- B1 tools: printable Arabic sheet + reader benchmark ----
#   python -m rtws.arabic            -> arabic_puzzle/puzzle_ar_01.png (+ solution, truth) and words_ar.txt
#   python -m rtws.arabic --bench    -> b1_benchmark_results.json and b1_results/confusion_*.png


WORDS_AR = ["كاميرا", "بكسل", "نواة", "مرشح", "زاوية", "رؤية", "مصفوفة", "حافة", "روبوت"]


def bold_font(px):
    return ImageFont.truetype(find_font(["arialbd.ttf", "tahomabd.ttf", "DejaVuSans-Bold.ttf"])[0], px)


def make_puzzle(words, size=10, seed=7, absent=()):
    """Random Arabic word search: each word goes in one of the 8 directions (letters in reading order)."""
    from .search import DIRECTIONS
    rng = random.Random(seed)
    grid = [[None] * size for _ in range(size)]
    placed = {}
    for raw in sorted(words, key=len, reverse=True):
        word = normalize_arabic_word(raw)
        if raw in absent:
            continue
        for _ in range(2000):
            dr, dc, name = rng.choice(DIRECTIONS)
            r, c = rng.randrange(size), rng.randrange(size)
            coords = [(r + dr * k, c + dc * k) for k in range(len(word))]
            if 0 <= coords[-1][0] < size and 0 <= coords[-1][1] < size and all(grid[a][b] in (None, word[k]) for k, (a, b) in enumerate(coords)):
                for k, (a, b) in enumerate(coords):
                    grid[a][b] = word[k]
                placed[word] = {"word": raw, "start": coords[0], "end": coords[-1], "dir": name}
                break
    grid = [[ch or rng.choice(ARABIC_LETTERS) for ch in row] for row in grid]
    return grid, placed


def draw_letter(draw, ch, cx, cy, font, fill=17):
    l, t, r, b = font.getbbox(ch)
    draw.text((cx - (l + r) / 2, cy - (t + b) / 2), ch, font=font, fill=fill)


def render_puzzle(grid, words):
    """A4 page like the teacher's example: title, black Grid Frame, letters, word list."""
    img = Image.new("RGB", (1240, 1754), (250, 250, 248))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 90, 240, 1150, 1300
    cell = (x1 - x0) / len(grid)
    d.rectangle([x0, y0, x1, y1], outline=(17, 17, 17), width=12)
    font = bold_font(int(cell * 0.58))
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            draw_letter(d, ch, x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell, font, (17, 17, 17))
    title = visual_text("البحث عن الكلمات")
    d.text(((1240 - d.textlength(title, font=bold_font(92))) / 2, 70), title, font=bold_font(92), fill=(17, 17, 17))
    d.text((x1, 1370), visual_text("اعثر على هذه الكلمات"), font=bold_font(46), fill=(17, 17, 17), anchor="ra")
    for i, w in enumerate(words):
        d.text((x1 - 360 * (i % 3), 1460 + 76 * (i // 3)), visual_text(w), font=bold_font(52), fill=(40, 40, 40), anchor="ra")
    return cv.cvtColor(np.asarray(img), cv.COLOR_RGB2BGR), (x0, y0, x1, y1)


def save_puzzle(out_dir="arabic_puzzle", name="puzzle_ar_01", words=WORDS_AR, size=10, seed=7, absent=("روبوت",)):
    from .ARProjector import WORD_COLORS
    os.makedirs(out_dir, exist_ok=True)
    grid, placed = make_puzzle(words, size, seed, absent)
    page, (x0, y0, x1, _) = render_puzzle(grid, words)
    solution, cell = page.copy(), (x1 - x0) / size
    for i, p in enumerate(placed.values()):
        a, b = [(int(x0 + (c + 0.5) * cell), int(y0 + (r + 0.5) * cell)) for r, c in (p["start"], p["end"])]
        cv.line(solution, a, b, WORD_COLORS[i % len(WORD_COLORS)], int(cell * 0.42), cv.LINE_AA)
    cv.imwrite(os.path.join(out_dir, f"{name}.png"), page)
    cv.imwrite(os.path.join(out_dir, f"{name}_solution.png"), cv.addWeighted(solution, 0.42, page, 0.58, 0))
    with open(os.path.join(out_dir, f"{name}_truth.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": ["".join(row) for row in grid], "placements": placed}, f, ensure_ascii=False, indent=2)
    with open("words_ar.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    print(f"Saved {out_dir}/{name}.png (+ _solution.png, _truth.json) and words_ar.txt")


def render_grid(grid, cell_px, blur=0.0):
    """Warped grid as the reader gets it: cells that were cell_px wide in the camera, resampled to 48 px."""
    size, hi = len(grid), 96
    img = Image.new("L", (size * hi, size * hi), 250)
    d = ImageDraw.Draw(img)
    font = bold_font(int(hi * 0.58))
    for r in range(size):
        for c in range(size):
            draw_letter(d, grid[r][c], (c + 0.5) * hi, (r + 0.5) * hi, font)
    d.rectangle([0, 0, size * hi - 1, size * hi - 1], outline=17, width=int(hi * 0.10))
    cam = cv.resize(np.asarray(img), (size * cell_px, size * cell_px), interpolation=cv.INTER_AREA)
    if blur > 0:
        cam = cv.GaussianBlur(cam, (0, 0), blur)
    return cv.resize(cam, (size * 48, size * 48), interpolation=cv.INTER_LINEAR)


def evaluate_reader(lang, bank, cell_px, blur=0.0, n_grids=6, size=12, use_dots=True):
    """Letter accuracy on random grids (+ for Arabic: how many dotted letters got the right number of dots)."""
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
            for r in range(size):
                for c in range(size):
                    expected = DOT_COUNT[ARABIC_LETTERS.index(grid[r][c])]
                    dotted += expected > 0
                    dots_ok += expected > 0 and holes[r, c] == expected
    acc = sum(t == p for tr, pr in zip(truth, pred) for t, p in zip(tr, pr)) / (len(truth) * size)
    return acc, dots_ok / max(dotted, 1), truth, pred


def benchmark_b1(results_path="b1_benchmark_results.json", out_dir="b1_results"):
    from .search import generate_letter_templates, save_confusion_matrix_report
    os.makedirs(out_dir, exist_ok=True)
    banks = {"ar": generate_letter_templates(lang="ar"), "en": generate_letter_templates(size=24)}
    sizes = [48, 40, 32, 28, 24, 20]
    acc = {lang: {c: evaluate_reader(lang, bank, c)[0] for c in sizes} for lang, bank in banks.items()}
    smallest = lambda lang: min([c for c in sizes if acc[lang][c] >= 0.95], default=None)
    dots_read = {c: evaluate_reader("ar", banks["ar"], c)[1] for c in sizes}
    summary = {
        "grid_size": "12x12",
        "trials": 6,
        "ar_accuracy_cell32": round(acc["ar"][32], 3),
        "en_accuracy_cell32": round(acc["en"][32], 3),
        "ar_accuracy_without_dots_cell32": round(evaluate_reader("ar", banks["ar"], 32, use_dots=False)[0], 3),
        "ar_dots_read_cell32": round(dots_read[32], 3),
        "ar_accuracy_blur1_cell40": round(evaluate_reader("ar", banks["ar"], 40, 1.0)[0], 3),
        "en_accuracy_blur1_cell40": round(evaluate_reader("en", banks["en"], 40, 1.0)[0], 3),
        "smallest_cell_px_for_95pct": {"ar": smallest("ar"), "en": smallest("en")},
        "ar_accuracy_by_cell_px": {str(c): round(v, 3) for c, v in acc["ar"].items()},
        "en_accuracy_by_cell_px": {str(c): round(v, 3) for c, v in acc["en"].items()},
    }
    for lang, bank in banks.items():
        _, _, truth, pred = evaluate_reader(lang, bank, 32, 0.0, n_grids=12)
        labels = ARABIC_LETTERS if lang == "ar" else list(string.ascii_uppercase)
        res = save_confusion_matrix_report(truth, pred, os.path.join(out_dir, f"confusion_{lang}.png"), labels=labels)
        summary[f"{lang}_top_confused_pairs"] = [f"{t}->{p}:{n}" for (t, p), n in res["top_errors"][:5]]
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    print(f"Saved results to: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B1: Arabic puzzle sheet + reader benchmark")
    parser.add_argument("--bench", action="store_true", help="Arabic vs English reader benchmark")
    args = parser.parse_args()
    benchmark_b1() if args.bench else save_puzzle()
