import os
import json
import time
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


def normalize_odd_size(size, minimum=3):
    size = max(minimum, int(size))
    if size % 2 == 0:
        size += 1
    return size


def show_text_window(titles, window_name="Values"):
    line_height = 34
    padding = 20
    height = max(120, len(titles) * line_height + padding * 2)
    width = 680

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for idx, text in enumerate(titles):
        y_pos = padding + (idx + 1) * line_height - 10
        cv.putText(
            canvas,
            str(text),
            (20, y_pos),
            cv.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 200),
            2,
            cv.LINE_AA,
        )
    cv.imshow(window_name, canvas)


def motion_blur(img, size=15):
    size = normalize_odd_size(size, minimum=3)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    return cv.filter2D(img, -1, kernel)


def add_gaussian_noise(img, sigma=20.0):
    noise = np.random.normal(0, sigma, img.shape)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def calc_psnr(reference, target):
    if np.array_equal(reference, target):
        return float("inf")
    return cv.PSNR(reference, target)


def save_json(data, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    print(f"Saved results to: {filepath}")


class VideoSource:
    def __init__(self, source=0, width=1280, height=720):
        self.is_folder = isinstance(source, str) and os.path.isdir(source)
        self.cap = None
        self.image_paths = []
        self.index = 0

        if self.is_folder:
            valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
            for filename in sorted(os.listdir(source)):
                if filename.lower().endswith(valid_exts):
                    self.image_paths.append(os.path.join(source, filename))
            if len(self.image_paths) == 0:
                raise FileNotFoundError(f"No images found in folder: {source}")
        else:
            self.cap = cv.VideoCapture(source)
            if not self.cap.isOpened():
                raise IOError(f"Could not open camera source: {source}")
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        if self.is_folder:
            if self.index >= len(self.image_paths):
                return False, None
            frame = cv.imread(self.image_paths[self.index])
            self.index += 1
            if frame is None:
                return False, None
            return True, frame
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()


def apply_preprocessing(clean_gray, input_gray, k=5, bs=11, c=2, bilateral_d=9):
    k = normalize_odd_size(k, minimum=1)
    bs = normalize_odd_size(bs, minimum=3)

    t0 = time.perf_counter()
    gauss_img = cv.GaussianBlur(input_gray, (k, k), 0)
    t_gauss = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if k == 1:
        median_img = input_gray.copy()
    else:
        median_img = cv.medianBlur(input_gray, k)
    t_median = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bilateral_img = cv.bilateralFilter(input_gray, bilateral_d, 75, 75)
    t_bilateral = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ret_otsu, th_otsu = cv.threshold(gauss_img, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    t_otsu = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    th_adapt_mean = cv.adaptiveThreshold(
        gauss_img, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, bs, c
    )
    th_adapt_gauss = cv.adaptiveThreshold(
        gauss_img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, bs, c
    )
    t_adapt = (time.perf_counter() - t0) * 1000

    imgs = {
        "gauss": gauss_img,
        "median": median_img,
        "bilateral": bilateral_img,
        "otsu": th_otsu,
        "adapt_mean": th_adapt_mean,
        "adapt_gauss": th_adapt_gauss,
    }
    times = {
        "gaussian_ms": t_gauss,
        "median_ms": t_median,
        "bilateral_ms": t_bilateral,
        "otsu_ms": t_otsu,
        "adaptive_ms": t_adapt,
    }
    psnrs = {
        "in_db": calc_psnr(clean_gray, input_gray),
        "gaussian_db": calc_psnr(clean_gray, gauss_img),
        "median_db": calc_psnr(clean_gray, median_img),
        "bilateral_db": calc_psnr(clean_gray, bilateral_img),
    }
    return imgs, times, psnrs, int(ret_otsu)


def make_grid(tiles, tile_size=(360, 220)):
    labeled = []
    for img, title in tiles:
        small = cv.resize(img, tile_size)
        bgr = cv.cvtColor(small, cv.COLOR_GRAY2BGR)
        cv.putText(bgr, title, (8, 22), cv.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        labeled.append(bgr)
    top_row = np.hstack([labeled[0], labeled[1], labeled[2]])
    bottom_row = np.hstack([labeled[3], labeled[4], labeled[5]])
    return np.vstack([top_row, bottom_row])


def compare_on_image(
    image_path, k=5, bs=11, c=2, bilateral_d=9, motion_size=15, noise_sigma=20.0, results_path="t1_image_results.json"
):
    gray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image: {image_path}")

    noisy = add_gaussian_noise(gray, sigma=noise_sigma)
    t0 = time.perf_counter()
    motion_img = motion_blur(gray, motion_size)
    t_motion = (time.perf_counter() - t0) * 1000
    psnr_motion = calc_psnr(gray, motion_img)

    imgs, times, psnrs, otsu_t = apply_preprocessing(gray, noisy, k, bs, c, bilateral_d)

    results = {
        "image": image_path,
        "resolution": f"{gray.shape[1]}x{gray.shape[0]}",
        "noisy_psnr_db": round(psnrs["in_db"], 2),
        "gaussian": {"psnr_db": round(psnrs["gaussian_db"], 2), "time_ms": round(times["gaussian_ms"], 2)},
        "median": {"psnr_db": round(psnrs["median_db"], 2), "time_ms": round(times["median_ms"], 2)},
        "bilateral": {"psnr_db": round(psnrs["bilateral_db"], 2), "time_ms": round(times["bilateral_ms"], 2)},
        "motion_blur": {"psnr_db": round(psnr_motion, 2), "time_ms": round(t_motion, 2)},
        "otsu_T": otsu_t,
        "otsu_time_ms": round(times["otsu_ms"], 2),
        "adaptive_time_ms": round(times["adaptive_ms"], 2),
    }
    save_json(results, results_path)

    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    panels = [
        (gray, "Original"),
        (noisy, f"Noisy ({psnrs['in_db']:.1f} dB)"),
        (imgs["gauss"], f"Gaussian ({psnrs['gaussian_db']:.1f} dB | {times['gaussian_ms']:.1f} ms)"),
        (imgs["median"], f"Median ({psnrs['median_db']:.1f} dB | {times['median_ms']:.1f} ms)"),
        (imgs["bilateral"], f"Bilateral ({psnrs['bilateral_db']:.1f} dB | {times['bilateral_ms']:.1f} ms)"),
        (motion_img, f"Motion Blur ({psnr_motion:.1f} dB)"),
        (imgs["otsu"], f"Otsu (T={otsu_t})"),
        (imgs["adapt_gauss"], f"Adaptive Gauss (bs={bs}, C={c})"),
    ]
    for ax, (im, title) in zip(axs.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def live_preprocessing_loop(source=0,blur_ksize=5,block_size=11,c=2,bilateral_d=9,motion_size=15,noise_sigma=20.0,snapshot_dir="snapshots",width=1280,height=720,results_path="./res/t1_live_results.json",
):
    video = VideoSource(source, width=width, height=height)
    os.makedirs(snapshot_dir, exist_ok=True)
    paused = False
    use_noise = False
    use_motion_blur = False
    snapshot_count = 0
    frame = None
    prev_time = time.perf_counter()
    fps = 0.0
    median_fps = 0.0
    t_capture = 0.0
    actual_res = f"{width}x{height}"
    fps_history = []
    stage_times = {
        "capture_ms": [],
        "prep_ms": [],
        "gaussian_ms": [],
        "median_ms": [],
        "bilateral_ms": [],
        "otsu_ms": [],
        "adaptive_ms": [],
    }
    psnr_history = {
        "gaussian_db": [],
        "median_db": [],
        "bilateral_db": [],
    }

    try:
        while True:
            if not paused or frame is None:
                t0 = time.perf_counter()
                ret, frame = video.read()
                t_capture = (time.perf_counter() - t0) * 1000
                if not ret:
                    break

                curr_time = time.perf_counter()
                dt = curr_time - prev_time
                prev_time = curr_time
                if dt > 0:
                    fps = 1.0 / dt
                fps_history.append(fps)
                median_fps = float(np.median(fps_history))
            # downscale + grayscale + optional synthetic noise and motion Blur
            t0 = time.perf_counter()
            rows, cols, _ = frame.shape
            actual_res = f"{cols}x{rows}"
            frame_small = cv.resize(frame, (cols // 2, rows // 2))
            gray = cv.cvtColor(frame_small, cv.COLOR_BGR2GRAY)
            gray_input = gray
            if use_noise:
                gray_input = add_gaussian_noise(gray_input, sigma=noise_sigma)
            if use_motion_blur:
                gray_input = motion_blur(gray_input, motion_size)
            t_prep = (time.perf_counter() - t0) * 1000

            k = normalize_odd_size(blur_ksize, minimum=1)
            bs = normalize_odd_size(block_size, minimum=3)

            # filters + otsu + adaptive + PSNR
            imgs, times, psnrs, otsu_t = apply_preprocessing(gray, gray_input, k, bs, c, bilateral_d)

            if not paused:
                stage_times["capture_ms"].append(t_capture)
                stage_times["prep_ms"].append(t_prep)
                for key_name in times:
                    stage_times[key_name].append(times[key_name])
                for key_name in psnr_history:
                    if not np.isinf(psnrs[key_name]):
                        psnr_history[key_name].append(psnrs[key_name])

            # FPS overlay on display copy
            display_frame = frame.copy()
            status_text = f"FPS: {fps:.1f} | Med: {median_fps:.1f} | {actual_res}"
            if paused:
                status_text += " [PAUSED]"
            text_color = (0, 255, 0) if (not paused and median_fps >= 15.0) else (0, 0, 255)
            cv.putText(
                display_frame, status_text, (15, 35), cv.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2, cv.LINE_AA
            )

            grid = make_grid([
                (imgs["gauss"], f"Gaussian ({k}x{k})"),
                (imgs["median"], f"Median ({k}x{k})"),
                (imgs["bilateral"], f"Bilateral (d={bilateral_d})"),
                (imgs["otsu"], f"Otsu (T={otsu_t})"),
                (imgs["adapt_mean"], f"Adaptive Mean (bs={bs}, C={c})"),
                (imgs["adapt_gauss"], f"Adaptive Gauss (bs={bs}, C={c})"),
            ])

            cv.imshow("Full Frame", display_frame)
            cv.imshow("Preprocessing Grid", grid)

            psnr_in_str = "INF" if np.isinf(psnrs["in_db"]) else f"{psnrs['in_db']:.1f}"
            fps_ok = "OK" if median_fps >= 15.0 else "LOW"
            state_str = "PAUSED" if paused else "LIVE"
            noise_str = "ON" if use_noise else "OFF"
            motion_str = "ON" if use_motion_blur else "OFF"

            show_text_window([
                f"FPS: {fps:.1f} | Median FPS: {median_fps:.1f} (>=15: {fps_ok}) | {actual_res} | {state_str}",
                f"Stage 1 - Capture: {t_capture:.2f} ms | Stage 2 - Prep: {t_prep:.2f} ms",
                f"Stage 3 Time (ms) -> G: {times['gaussian_ms']:.2f} | M: {times['median_ms']:.2f} | B: {times['bilateral_ms']:.2f}",
                f"Stage 3 PSNR (dB) -> In: {psnr_in_str} | G: {psnrs['gaussian_db']:.1f} | M: {psnrs['median_db']:.1f} | B: {psnrs['bilateral_db']:.1f}",
                f"Stage 4 - Otsu: {times['otsu_ms']:.2f} ms | Adaptive: {times['adaptive_ms']:.2f} ms",
                f"Noise (n): {noise_str} | Motion Blur (m): {motion_str} | Snapshots (s): {snapshot_count}",
                f"Block Size (+/-): {bs} | C (*/): {c} | Blur Kernel (8/2): {k}x{k}",
                "Controls: p/Space (Pause), s (Snapshot), n (Noise), m (Motion), Esc (Exit)",
            ])

            key = cv.waitKey(1) & 0xFF

            # pause / resume
            if key == 27:
                break
            elif key in (ord("p"), ord("P"), ord(" ")):
                paused = not paused
                prev_time = time.perf_counter()
            elif key in (ord("s"), ord("S")):
                snapshot_count += 1
                filename = os.path.join(snapshot_dir, f"snapshot_{snapshot_count:02d}.png")
                cv.imwrite(filename, frame)
                print(f"saved snapshot: {filename}")
            elif key in (ord("n"), ord("N")):
                use_noise = not use_noise
            elif key in (ord("m"), ord("M")):
                use_motion_blur = not use_motion_blur
            elif key in (ord("+"), ord("=")):
                block_size += 2
            elif key in (ord("-"), ord("_")):
                block_size = max(3, block_size - 2)
            elif key == ord("*"):
                c += 1
            elif key == ord("/"):
                c -= 1
            elif key == ord("8"):
                blur_ksize += 2
            elif key == ord("2"):
                blur_ksize = max(1, blur_ksize - 2)
    except KeyboardInterrupt:
        print("idk actually why .")
    finally:
        video.release()
        cv.destroyAllWindows()
        if len(fps_history) > 0:
            median_times = {}
            for key_name, vals in stage_times.items():
                if len(vals) > 0:
                    median_times[key_name] = round(float(np.median(vals)), 2)

            median_psnr = {}
            for key_name, vals in psnr_history.items():
                if len(vals) > 0:
                    median_psnr[key_name] = round(float(np.median(vals)), 2)

            summary = {
                "source": str(source),
                "source_type": "image_folder" if video.is_folder else "camera",
                "resolution": actual_res,
                "frames_processed": len(fps_history),
                "median_fps": round(float(np.median(fps_history)), 2),
                "meets_15_fps_target": bool(np.median(fps_history) >= 15.0),
                "median_stage_times_ms": median_times,
                "median_psnr_db": median_psnr,
            }
            save_json(summary, results_path)


# mobile
if __name__ == "__main__":
    live_preprocessing_loop(source=0)

# laptop
# live_preprocessing_loop(source=1)

# run on an image folder
# live_preprocessing_loop(source="snapshots")

# compare on a saved snapshot
# compare_on_image("snapshots/snapshot_01.png")