import threading
import time

from .search import solve_grid


class SearchWorker:
    def __init__(self, templates, words, max_mismatches=2, try_rotations=True, use_secondary_features=True, free_path=False):
        self.templates = templates
        self.words = words
        self.max_mismatches = max_mismatches
        self.try_rotations = try_rotations
        self.use_secondary_features = use_secondary_features
        self.free_path = free_path
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._job = None
        self.solution = None
        self.t_solve_ms = 0.0
        self.solve_history_ms = []
        self._last_rot_idx = None
        self._busy = False
        self._locked_grid_shape = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, warped, rows, cols, force=False):
        with self._lock:
            if self._busy and not force:
                return False
            self._job = (warped.copy(), rows, cols)
            self._busy = True
            self._event.set()
            return True

    def get_latest(self):
        with self._lock:
            return self.solution, self.t_solve_ms

    def clear(self):
        with self._lock:
            self.solution = None
            self.t_solve_ms = 0.0
            self._last_rot_idx = None
            self._locked_grid_shape = None
    def stop(self):
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)

    def _loop(self):
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job, self._job, use_sec, free_path = self._job, None, self.use_secondary_features, self.free_path
            if job is None:
                continue

            warped, rows, cols = job
            t0 = time.perf_counter()
            sol = solve_grid(
    warped, rows, cols, self.words, self.templates,
    self.max_mismatches, self.try_rotations, self._last_rot_idx, use_sec, free_path
)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                if self.solution is not None and sol is not None:
                    merged = dict(self.solution["found"])
                    for w, matches in sol["found"].items():
                        if w not in merged:
                            merged[w] = matches
                        elif merged[w][0]["mismatches"] > 0 and matches[0]["mismatches"] == 0:
                            merged[w] = matches
                    sol["found"] = merged

                if sol is not None:
                    self.solution = sol
                    self._last_rot_idx = sol["rot_idx"]
                self.t_solve_ms = dt_ms
                self.solve_history_ms.append(dt_ms)
                self._busy = False

    def is_locked(self):
        with self._lock:
            if self.solution is None:
                return False
            found = self.solution["found"]
            return (
                len(found) == len(self.words)
                and all(ms[0]["mismatches"] == 0 for ms in found.values())
            )
    def submit(self, warped, rows, cols, force=False):
        with self._lock:
            if self._locked_grid_shape is not None and self._locked_grid_shape != (rows, cols):
                self.solution = None
                self._last_rot_idx = None
            if self.solution is not None and len(self.solution["found"]) == len(self.words):
                if all(ms[0]["mismatches"] == 0 for ms in self.solution["found"].values()):
                    return False

            if self._busy and not force:
                return False
            self._locked_grid_shape = (rows, cols)
            self._job = (warped.copy(), rows, cols)
            self._busy = True
            self._event.set()
            return True