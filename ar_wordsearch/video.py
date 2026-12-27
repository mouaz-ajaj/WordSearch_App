"""Live video, preprocessing, grid detection and perspective correction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time

import cv2 as cv
import numpy as np

if __package__:
    from .preprocessing import Preprocessing
    from .grid import find_grid_frame, draw_grid_frame
    from .perspective import rectify_grid
    from .dimensions import CELL_PX, fit_grid, draw_dimensions
    from .cells import build_cell_map, cell_panel, draw_centers, save_cells
    from .glyphs import extract_glyphs, glyph_arrays, glyph_preview
    from .reader import read_grid, reading_arrays, reading_preview
    from .solver import word_sources, read_orientations, solve, solution_data, solution_preview, letter_rows
    from .search import load_words
    from .file_picker import OpenButton, open_photos
    from .ruled_photo import rectify_ruled_photo
    from .live import LiveSession, live_preview
    from .lighting import alternate_glyphs
else:
    from preprocessing import Preprocessing
    from grid import find_grid_frame, draw_grid_frame
    from perspective import rectify_grid
    from dimensions import CELL_PX, fit_grid, draw_dimensions
    from cells import build_cell_map, cell_panel, draw_centers, save_cells
    from glyphs import extract_glyphs, glyph_arrays, glyph_preview
    from reader import read_grid, reading_arrays, reading_preview
    from solver import word_sources, read_orientations, solve, solution_data, solution_preview, letter_rows
    from search import load_words
    from file_picker import OpenButton, open_photos
    from ruled_photo import rectify_ruled_photo
    from live import LiveSession, live_preview
    from lighting import alternate_glyphs


WINDOW = "AR Word Search | Live video"
WIDTH, HEIGHT = 1280, 720
REQUESTED_FPS = 30
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class VideoSource:
    """Read a camera, a video file or a sorted image folder through read()."""

    def __init__(self, source=0):
        self.cap = None
        self.camera = isinstance(source, int)
        self.camera_index = source if self.camera else None
        self.first_read = True
        self.images = []
        self.index = 0
        self.delay_ms = 1 if self.camera else 30  # Lab 7 uses waitKey(30) for files.

        if not self.camera and os.path.isdir(source):
            self.delay_ms = 1000
            # A relative path avoids passing Arabic parent folders to imread on Windows.
            try:
                source = os.path.relpath(source)
            except ValueError:
                pass  # On different Windows drives we need the absolute path.
            for name in sorted(os.listdir(source)):
                path = os.path.join(source, name)
                if name.lower().endswith(IMAGE_TYPES) and os.path.isfile(path):
                    self.images.append(path)
            if not self.images:
                raise ValueError(f"No images in folder: {source}")
            return

        if not self.camera and not os.path.isfile(source):
            raise FileNotFoundError(f"Video or image folder not found: {source}")

        # Lab 7: VideoCapture, isOpened, read, release.
        if self.camera:
            self.start_time = time.perf_counter()
            print(f"Opening camera {source} ...", flush=True)
            if os.name == "nt":
                # DirectShow can avoid a long wait for the first frame on Windows.
                self.cap = cv.VideoCapture(source, cv.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap.release()
                    print("DirectShow unavailable. Trying Media Foundation ...", flush=True)
                    self.cap = cv.VideoCapture(source, cv.CAP_MSMF)
        if self.cap is None:
            self.cap = cv.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap.release()
            if self.camera:
                raise OSError(
                    f"Cannot open camera {source}. Close other camera apps. "
                    "On Windows, check Settings > Privacy & security > Camera > "
                    "Let desktop apps access your camera."
                )
            raise OSError(f"Cannot open video: {source}")
        if self.camera:
            # Request 720p. The actual size comes from the frame we receive.
            opened = time.perf_counter()
            backend = self.cap.getBackendName()
            print(f"Open ({backend}): {opened - self.start_time:.2f} s. Requesting 720p ...", flush=True)
            self.request_size()
            # Ask DirectShow for compressed frames at 720p. The driver may ignore either request.
            self.requested_mjpg = backend == "DSHOW"
            if self.requested_mjpg:
                self.cap.set(cv.CAP_PROP_FPS, REQUESTED_FPS)
                self.cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
                print(f"Requested MJPG at {REQUESTED_FPS} FPS. Measuring actual speed ...", flush=True)
            configured = time.perf_counter()
            print(f"Resolution setup: {configured - opened:.2f} s. Waiting for first frame ...", flush=True)

    def request_size(self):
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    def read(self):
        if self.cap is not None:
            if self.camera and self.first_read:
                read_start = time.perf_counter()
            ok, frame = self.cap.read()
            if self.camera:
                if self.first_read and self.requested_mjpg and (not ok or frame is None):
                    print("No frame in requested mode. Retrying standard 720p ...", flush=True)
                    self.cap.release()
                    self.cap = cv.VideoCapture(self.camera_index, cv.CAP_DSHOW)
                    if self.cap.isOpened():
                        self.request_size()
                        ok, frame = self.cap.read()
                # A driver can open successfully but reject the requested 720p mode.
                if self.first_read and (not ok or frame is None):
                    print("No first frame at 720p. Retrying the same camera at its default size.", flush=True)
                    self.cap.release()
                    if os.name == "nt":
                        self.cap = cv.VideoCapture(self.camera_index, cv.CAP_MSMF)
                    else:
                        self.cap = cv.VideoCapture(self.camera_index)
                    if self.cap.isOpened():
                        ok, frame = self.cap.read()
                if not ok or frame is None:
                    raise OSError(f"Camera {self.camera_index} did not deliver a frame. Check the camera or its privacy switch.")
                if self.first_read:
                    now = time.perf_counter()
                    height, width = frame.shape[:2]
                    print(f"First read: {now - read_start:.2f} s | Camera startup: {now - self.start_time:.2f} s", flush=True)
                    print(f"Camera {self.camera_index} live: {width}x{height}. Press Q or Esc to quit.", flush=True)
                    self.first_read = False
            return ok, frame

        if self.index == len(self.images):
            return False, None
        path = self.images[self.index]
        self.index += 1
        frame = cv.imread(path)
        if frame is None:
            raise OSError(f"Cannot read image: {path}")
        return True, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()


def detection_copy(frame):
    """Lab 1: resize takes (width, height). Keep the original for reading letters."""
    h, w = frame.shape[:2]
    return cv.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv.INTER_AREA)


def save_snapshot(frame, folder="snapshots"):
    """Save the unmarked full frame, even when the preview is paused."""
    os.makedirs(folder, exist_ok=True)
    name = f"frame_{time.time_ns()}.png"
    path = os.path.join(folder, name)
    ok, png = cv.imencode(".png", frame)
    if not ok:
        raise OSError(f"Cannot write snapshot: {path}")
    png.tofile(path)  # Support Arabic parent directories when running in PyCharm.
    print("Saved", os.path.abspath(path))
    return name


def preview(images, small, fps, read_ms, resize_ms, paused, message, mirror, details):
    h, w = images[0].shape[:2]
    available_height = HEIGHT - 144 if details else HEIGHT
    scale = min(1, WIDTH / (w * len(images)), available_height / h)
    panels = []
    for image in images:
        if scale < 1:
            image = cv.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                              interpolation=cv.INTER_AREA)
        # Mirror the images separately. Otsu stays on the left.
        if mirror:
            image = cv.flip(image, 1)
        panels.append(image)
    view = cv.hconcat(panels) if len(panels) == 2 else panels[0]
    if view.ndim == 2:
        view = cv.cvtColor(view, cv.COLOR_GRAY2BGR)
    elif view is images[0]:
        view = view.copy()

    state = "PAUSED" if paused else "LIVE"
    lines = [
        f"{state}   FPS {fps:.1f}   Read {read_ms:.1f} ms   Resize {resize_ms:.2f} ms",
        f"Full {w}x{h}  M Mirror {'ON' if mirror else 'OFF'}  G Grid  W Warp  D Count  J Cells  F Isolate  H Read  V Solve  Y T4",
        "0 Off  1 Gaussian  2 Median  3 Bilateral    O Otsu  A Adaptive  C Compare  T No threshold",
        message or "K Size 3/5   N Noise   B Blur   L Shadow   R Reset   Space Pause   S Save   Q Quit",
    ]
    if details:
        lines.extend(details[:2])
    # Lab 2/3: putText on a separate view so a snapshot stays clean.
    font = min(0.62, view.shape[1] / 1180)
    step = max(1, int(38 * font))
    header = len(lines) * step + 6
    if details:
        view = cv.copyMakeBorder(view, header, 0, 0, 0, cv.BORDER_CONSTANT, value=(38, 29, 20))
    else:
        view[:header] = (38, 29, 20)
    for i, line in enumerate(lines):
        color = (140, 240, 190) if i == 0 or i >= 4 else (245, 245, 245)
        cv.putText(view, line, (8, (i + 1) * step), cv.FONT_HERSHEY_SIMPLEX,
                   font, color, 1, cv.LINE_AA)
    if len(images) == 2:
        cv.putText(view, details[2], (view.shape[1] // 2 + 8, len(lines) * step),
                   cv.FONT_HERSHEY_SIMPLEX, font, (140, 240, 190), 1, cv.LINE_AA)
    return view


def grid_preview(frame, small):
    start = time.perf_counter()
    info = {}
    quad, score, tested = find_grid_frame(small, frame.shape, info)
    elapsed = (time.perf_counter() - start) * 1000
    status = "ACCEPT" if quad is not None else "REJECT"
    reason = info["reason"] or "Grid found"
    metrics = f"Candidates {tested}   Repeat {score:.2f}"
    if info["coverage"] is not None:
        metrics += f"   Coverage {info['coverage']:.0%}"
    if info["variation"] is not None:
        metrics += f"   Variation {info['variation']:.2f}"
    details = [f"T2.5  {status}   {reason}    {elapsed:.1f} ms    G Exit",
               metrics + "   X Save no-grid sample"]
    return (draw_grid_frame(frame, quad),), details


def save_warp(result, layout=None, cells=None, glyphs=None, readings=None, solution=None):
    """Save the clean grid and the two transforms from exactly the same frame."""
    os.makedirs("warps", exist_ok=True)
    stem = os.path.join("warps", f"grid_{time.time_ns()}")
    if not cv.imwrite(stem + ".png", result.warped):
        raise OSError("Cannot save the rectified grid.")
    data = dict(corners=result.corners, H=result.H, H_inv=result.H_inv,
                size=np.int32(result.warped.shape[1::-1]))
    if layout is not None:
        data.update(rows=layout.rows, cols=layout.cols, cell_px=CELL_PX,
                    row_profile=layout.row_profile, col_profile=layout.col_profile)
    if glyphs:
        data["glyphs"], data["glyph_valid"] = glyph_arrays(glyphs, layout)
    if solution:
        readings = solution.mapped_readings
        data["clockwise"] = solution.view.clockwise
        data["orientation_ambiguous"] = solution.ambiguous
    if readings:
        data.update(reading_arrays(readings, layout))
        with open(stem + ".txt", "w", encoding="utf-8") as out:
            for row in (letter_rows(solution) if solution else data["letters"]):
                out.write("".join(row) + "\n")
    np.savez(stem + ".npz", **data)
    if cells:
        save_cells(stem + ".json", cells, layout, readings,
                   solution_data(solution, cells) if solution else None)
    if solution:
        if not cv.imwrite(stem + "_solution.png", solution_preview(result.warped, solution)):
            raise OSError("Cannot write solution preview")
    print("Saved", os.path.abspath(stem), ".png .npz", ".json" if cells else "", ".txt" if readings else "")
    return os.path.basename(stem)


def warp_preview(frame, result, mirror=False, layout=None, cells=None, selected=None):
    """Number the input corners on a display copy; leave the output readable."""
    canvas = np.full((528, WIDTH, 3), (38, 29, 20), dtype=np.uint8)
    h, w = frame.shape[:2]
    scale = min(752 / w, 520 / h)
    vw, vh = max(1, int(w * scale)), max(1, int(h * scale))
    left, top = (760 - vw) // 2, (528 - vh) // 2
    display = cv.resize(frame, (vw, vh), interpolation=cv.INTER_AREA)
    if mirror:
        display = cv.flip(display, 1)
    if cells:
        draw_centers(display, cells, selected, (w, h), mirror, camera=True)
    canvas[top:top+vh, left:left+vw] = display
    if result is None:
        cv.putText(canvas, "No grid found", (896, 269), cv.FONT_HERSHEY_SIMPLEX,
                   0.85, (170, 190, 215), 2, cv.LINE_AA)
        return canvas

    points = (result.corners + 0.5) * [vw/w, vh/h] - 0.5
    if mirror:
        points[:, 0] = vw - 1 - points[:, 0]
    points = np.rint(points + [left, top]).astype(np.int32)
    cv.polylines(canvas, [points], True, (70, 225, 130), 2, cv.LINE_AA)
    for k, (x, y) in enumerate(points, 1):
        color = (0, 185, 255) if k == 1 else (90, 230, 145)
        cv.circle(canvas, (x, y), 12, color, -1, cv.LINE_AA)
        cv.putText(canvas, str(k), (x-6, y+6), cv.FONT_HERSHEY_SIMPLEX,
                   0.55, (30, 26, 20), 2, cv.LINE_AA)
    if cells:
        canvas[8:520, 760:1272] = cell_panel(result.warped, cells, selected)
    elif layout is None:
        canvas[8:520, 760:1272] = cv.resize(result.warped, (512, 512), interpolation=cv.INTER_AREA)
    else:
        canvas[8:520, 760:1272] = draw_dimensions(result.warped, layout)
    return canvas


def warp_screen(frame, result, fps, paused, mirror, timing, message, dimensions=False,
                layout=None, cells=None, selected=None, rejection=None, glyphs=None,
                readings=None, read_ms=0.0):
    if readings:
        view = reading_preview(result.warped, layout, glyphs, readings, selected)
    elif glyphs:
        view = glyph_preview(result.warped, layout, glyphs, selected)
    else:
        view = warp_preview(frame, result, mirror, layout, cells, selected)
    view = cv.copyMakeBorder(view, 100, 0, 0, 0, cv.BORDER_CONSTANT, value=(38, 29, 20))
    state = "PAUSED" if paused else "LIVE"
    label = "Camera / mirrored" if mirror else "Input / ordered corners"
    output = "Warp 640 x 640     1 TL    2 TR    3 BR    4 BL" if result is not None else "Waiting for grid"
    task = "T2.3" if dimensions else "T2.2"
    controls = "H Read   F Isolate   J Cells   D Count   W Warp   E Export   S Save raw   Space Pause   M Mirror   Q Quit"
    if dimensions and layout is not None:
        output = f"{layout.rows} rows x {layout.cols} cols    Cells: {CELL_PX} x {CELL_PX} px"
    if cells is not None:
        task = "T2.4"
        controls = "8 Up   2 Down   4 Left   6 Right    H Read   F Isolate   J Count    E Export    Space Pause    M Mirror    Q Quit"
        if cells:
            cell = cells[selected]
            x, y = cell.image_center
            u, v = cell.grid_center
            label = (f"{'Mirrored' if mirror else 'Input'}   Original xy ({x:.1f}, {y:.1f})"
                     f"    Row {cell.row}   Col {cell.col}   Neighbors {len(cell.neighbors)}")
            output = f"{layout.rows} x {layout.cols}    Warp xy ({u:.1f}, {v:.1f})"
    if glyphs is not None:
        task = "T3.1"
        controls = "Waiting for grid     F Cancel     Space Pause / resume     Q Quit"
        if glyphs:
            controls = "8 Up   2 Down   4 Left   6 Right    H Read    V Solve    E Export    Space Resume    Q Quit"
            ready = sum(g.valid for g in glyphs.values())
            label = f"Rectified grid    Row {selected[0]}   Col {selected[1]}    {glyphs[selected].status}"
            output = f"Isolated {ready}/{len(glyphs)}    Red = review"
    if readings is not None:
        task = "T3.2"
        controls = "Waiting for grid    H Cancel    Space Pause / resume    Q Quit"
        if readings:
            controls = "8 Up   2 Down   4 Left   6 Right    V Solve    F Isolation    E Export    Space Resume    Q Quit"
            timing = f"Read {read_ms:.1f} ms    {layout.rows} rows x {layout.cols} cols    Use an upright grid"
            label = "Rectified grid"
            count = sum(r.review for r in readings.values())
            output = f"Letters    Review {count}/{len(readings)}    ? Unknown"
    if rejection:
        label = "T2.5  REJECT    " + rejection
    lines = [
        (f"{task}   {state}   FPS {fps:.1f}    {timing}", (12, 25)),
        (message or controls, (12, 54)),
        (label, (12, 88)), (output, (762, 88)),
    ]
    for line, pos in lines:
        color = (145, 235, 185) if pos[1] != 54 else (240, 245, 248)
        if rejection and pos == (12, 88):
            color = (100, 162, 255)
        font = 0.62
        if pos[1] == 25:
            width = cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, font, 1)[0][0]
            font *= min(1, (view.shape[1] - 210) / max(width, 1))
        cv.putText(view, line, pos, cv.FONT_HERSHEY_SIMPLEX, font, color, 1, cv.LINE_AA)
    return view


def solve_photo(frame, words, filename):
    """Run T2 and T3 once, without touching any live or paused camera state."""
    quad, _, _ = find_grid_frame(detection_copy(frame), frame.shape)
    result, layout = fit_grid(frame, rectify_grid(frame, quad))
    if layout is None:
        result, layout = rectify_ruled_photo(frame)
    if layout is None:
        raise ValueError("No readable grid. Show the full border and flatten the page, then retry.")
    cells = build_cell_map(result, layout)
    glyphs = extract_glyphs(result.warped, cells)
    extra = alternate_glyphs(result.warped, cells)
    return result.warped, solve(read_orientations(glyphs, layout, alternate=extra), words, filename)


def run_live(source=0, mirror=False, grid=False, warp=False, dimensions=False, cells=False,
             glyphs=False, read=False, solving=False, words=None, states=False):
    lists = word_sources(source, words)
    list_index = 0
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grid-reader")

    def new_session():
        # All camera frames are CPU arrays. Avoid the first ORB call probing
        # the OpenCL driver while the preview is waiting for a frame.
        cv.ocl.setUseOpenCL(False)
        return LiveSession(lists[list_index] if lists else None, executor=reader)

    session = new_session() if states else None
    views = solution = None
    read = read or solving
    stream = VideoSource(source)
    glyphs = glyphs or read
    readings = None
    match_ms = 0.0
    cells = cells or glyphs
    isolated = None
    inspect_current = False
    dimensions = dimensions or cells
    cell_map = None
    selected = None
    moves = {"8": "N", "2": "S", "4": "W", "6": "E"}
    result = None
    layout = None
    processing = Preprocessing()
    button = OpenButton()
    changed = False
    paused = False
    fps = 0.0
    frame_times = []
    camera_times = []
    message = ""
    message_until = 0.0
    try:
        while True:
            if not paused:
                start = time.perf_counter()
                ok, frame = stream.read()
                if not ok:
                    if not frame_times:
                        raise OSError("The source delivered no frames.")
                    break
                after_read = time.perf_counter()
                small = detection_copy(frame)
                after_resize = time.perf_counter()
                read_ms = (after_read - start) * 1000
                resize_ms = (after_resize - after_read) * 1000

            if session is not None:
                if not paused:
                    session.step(frame, small)
            elif not paused or changed:
                if warp or dimensions:
                    tick = time.perf_counter()
                    info = {}
                    quad, _, _ = find_grid_frame(small, frame.shape, info)
                    detected = time.perf_counter()
                    previous = result.corners if result is not None and not stream.images else None
                    result = rectify_grid(frame, quad, previous)
                    rejection = None
                    if result is None:
                        rejection = info.get("reason") or "No reliable grid corners"
                    elapsed = time.perf_counter() - detected
                    timing = f"Detect {(detected-tick)*1000:.1f} ms    Refine + warp {elapsed*1000:.1f} ms"
                    if dimensions:
                        count_start = time.perf_counter()
                        old_size = layout.size if layout is not None else None
                        result, layout = fit_grid(frame, result)
                        if layout is None and result is not None:
                            rejection = "Unclear row or column count"
                            result = None
                        timing += f"    Count + final warp {(time.perf_counter()-count_start)*1000:.1f} ms"
                        if cells:
                            cell_map = build_cell_map(result, layout)
                            if not cell_map:
                                selected = None
                            elif old_size != layout.size or selected is None:
                                selected = ((layout.rows - 1) // 2, layout.cols // 2)
                            if glyphs:
                                tick = time.perf_counter()
                                isolated = extract_glyphs(result.warped if result else None, cell_map)
                                views = solution = None
                                readings = None
                                timing += f"   Isolate {(time.perf_counter()-tick)*1000:.1f} ms"
                elif grid:
                    images, details = grid_preview(frame, small)
                else:
                    images, details = processing.process(frame)
                changed = False
            if read and isolated and readings is None:
                tick = time.perf_counter()
                readings = read_grid(isolated)
                match_ms = (time.perf_counter() - tick) * 1000
            if solving and readings and solution is None:
                try:
                    if not lists:
                        raise ValueError("No words.txt found. Use --words PATH.")
                    path = lists[list_index]
                    requested = load_words(path)
                    if views is None:
                        extra = alternate_glyphs(result.warped, cell_map)
                        views = read_orientations(isolated, layout, readings, extra)
                    solution = solve(views, requested, path.parent.name + "/" + path.name)
                except (OSError, ValueError) as error:
                    print(error)
                    message = "Check words.txt: 5 to 10 English words, one per line."
                    message_until = time.perf_counter() + 4
                    solving = False
            if not paused:
                after_processing = time.perf_counter()
            if time.perf_counter() >= message_until:
                message = ""
            if session is not None:
                view = live_preview(frame, session, fps, paused, mirror, message)
            elif solution is not None:
                view = solution_preview(result.warped, solution)
                if message:
                    cv.rectangle(view, (600, 592), (1279, 649), (38, 29, 20), -1)
                    cv.putText(view, message, (618, 625), 0, 0.57, (145, 235, 185), 1, cv.LINE_AA)
            elif warp or dimensions:
                view = warp_screen(frame, result, fps, paused or bool(isolated), mirror, timing, message,
                                   dimensions, layout, cell_map, selected, rejection, isolated,
                                   readings=(readings or {}) if read else None, read_ms=match_ms)
            else:
                view = preview(images, small, fps, read_ms, resize_ms, paused, message, mirror, details)
            button.show(WINDOW, view)
            key = cv.waitKey(30 if paused or isolated else stream.delay_ms) & 0xFF

            # Lab 6: time the whole running loop, excluding paused iterations.
            if not paused:
                end = time.perf_counter()
                frame_times.append(end - start)
                recent = frame_times[-30:]
                fps = len(recent) / max(sum(recent), 1e-9)
                # Skip startup and report the next 30 live frames once.
                if stream.camera and 30 < len(frame_times) <= 60:
                    camera_times.append((read_ms, resize_ms, (after_processing - after_resize) * 1000,
                                         (end - after_processing) * 1000))
                    if len(camera_times) == 30:
                        capture_ms, resize, process, display = np.median(camera_times, axis=0)
                        median_fps = 1000 / max(np.median(np.sum(camera_times, axis=1)), 1e-6)
                        print(f"Camera check | {frame.shape[1]}x{frame.shape[0]} | Median FPS: {median_fps:.1f}"
                              f" | Read {capture_ms:.1f} ms | Resize {resize:.2f} ms"
                              f" | Process {process:.2f} ms | Display {display:.1f} ms",
                              flush=True)

            if key in (27, ord("q"), ord("Q")):
                break
            if button.clicked or key in (ord("i"), ord("I")):
                button.clicked = False
                open_photos(solve_photo)
                continue
            if key in (ord("y"), ord("Y")):
                # Neither a frozen T3 solution nor a T4 lock may cross modes.
                if session is not None:
                    session.cancel()
                session = new_session() if session is None else None
                paused = inspect_current = changed = False
                grid = warp = dimensions = cells = glyphs = read = solving = False
                result = layout = selected = isolated = readings = views = solution = None
                cell_map = {}
                message = ""
                continue
            if session is not None:
                if key in (ord("r"), ord("R"), 9):
                    if key == 9 and lists:
                        list_index = (list_index + 1) % len(lists)
                    if not lists:
                        lists = word_sources(source, words)
                    session.cancel()
                    session = new_session()
                    message = ""
                elif key in (ord("p"), ord("P"), ord(" ")):
                    paused = not paused
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                elif key in (ord("k"), ord("K")):
                    session.show_points = not session.show_points
                elif key in (ord("s"), ord("S")):
                    try:
                        message = "Saved " + save_snapshot(frame)
                    except (OSError, cv.error) as error:
                        print(error)
                        message = "Snapshot failed"
                    message_until = time.perf_counter() + 2
                continue
            if inspect_current or isolated:
                paused = bool(isolated)
                inspect_current = False
            if key == 9 and solution is not None:
                list_index = (list_index + 1) % len(lists)
                solution = None
                message = ""
            elif key in (ord("v"), ord("V")):
                solving = read = glyphs = dimensions = cells = True
                solution = None
                message = ""
                if not paused:
                    inspect_current = paused = True
                changed = not isolated
            elif cells and chr(key) in moves:
                if cell_map:
                    selected = cell_map[selected].neighbors.get(moves[chr(key)], selected)
            elif key in (ord("f"), ord("F"), ord("h"), ord("H")):
                want_read = chr(key).lower() == "h"
                # Switch F/H on the same paused data, without redetecting or re-reading.
                glyphs = solving or not glyphs or want_read != read
                solving = False
                read = glyphs and want_read
                dimensions = cells = True
                # Inspect the frame already on screen, even at the end of a folder.
                if glyphs and not paused:
                    inspect_current = True
                    paused = True
                changed = not (glyphs and isolated)
            elif key in (ord("j"), ord("J")):
                cells = glyphs or not cells
                glyphs = False
                dimensions = True
                changed = True
            elif key in (ord("d"), ord("D")):
                dimensions = cells or not dimensions
                cells = False
                changed = True
            elif key in (ord("w"), ord("W")):
                warp = True if dimensions else not warp
                dimensions = cells = False
                changed = True
            elif key in (ord("g"), ord("G")):
                grid = True if warp or dimensions else not grid
                warp = dimensions = cells = False
                changed = True
            else:
                changed = processing.select(chr(key).lower())
                if changed:
                    grid = False
                    warp = dimensions = cells = False
            if not cells:
                glyphs = False
                cell_map = selected = None
            if not glyphs:
                isolated = None
                read = False
                readings = None
                views = None
                solving = False
            if not solving:
                solution = None
            if not dimensions:
                layout = None
            if not (warp or dimensions):
                result = None
            if (warp or dimensions) and key in (ord("e"), ord("E")):
                try:
                    if result is None:
                        message = "No grid to export"
                    else:
                        message = "Saved " + save_warp(result, layout, cell_map, isolated,
                                                       readings if read else None, solution)
                except (OSError, cv.error) as error:
                    print(error)
                    message = "Warp export failed. Check the terminal."
                message_until = time.perf_counter() + 2
            if key in (ord("p"), ord("P"), ord(" ")):
                paused = not paused
                if not paused and isolated:
                    glyphs = read = solving = False
                    isolated = readings = views = solution = None
            if key in (ord("m"), ord("M")):
                mirror = not mirror
            negative = grid and not (warp or dimensions) and key in (ord("x"), ord("X"))
            if negative or key in (ord("s"), ord("S")):
                try:
                    if negative:
                        app = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        folder = os.path.join(app, "T2_5", "negatives")
                        message = "Saved no-grid sample " + save_snapshot(frame, folder)
                    else:
                        message = "Saved " + save_snapshot(frame)
                except (OSError, cv.error) as error:
                    print(error)
                    message = "Save failed. Check the terminal."
                message_until = time.perf_counter() + 2
    finally:
        if session is not None:
            session.cancel()
        reader.shutdown(wait=False)
        stream.release()
        cv.destroyAllWindows()
        if frame_times:
            median_fps = np.median(1.0 / np.maximum(frame_times, 1e-9))
            print(f"Frames: {len(frame_times)} | Median FPS: {median_fps:.1f}")


def main():
    parser = argparse.ArgumentParser(description="Live camera, video or image folder")
    parser.add_argument("--source", default="0", help="camera index (default 0), video path or image folder")
    parser.add_argument("--mirror", action="store_true", help="mirror the preview only (toggle with M)")
    parser.add_argument("--words", help="UTF-8 text file, one word per line (5 to 10 words)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--open", action="store_true", help="choose an image and words without a camera")
    modes.add_argument("--grid", action="store_true", help="show grid acceptance or rejection (G)")
    modes.add_argument("--warp", action="store_true", help="show perspective correction (toggle with W)")
    modes.add_argument("--dimensions", action="store_true", help="count rows and columns (toggle with D)")
    modes.add_argument("--cells", action="store_true", help="map centers and neighbors (toggle with J)")
    modes.add_argument("--glyphs", action="store_true", help="pause on the first grid to isolate its letters (F)")
    modes.add_argument("--read", action="store_true", help="read the first upright letter grid (H)")
    modes.add_argument("--solve", action="store_true", help="solve the first detected grid at four angles (V)")
    modes.add_argument("--states", action="store_true", help="T4 live states and ORB grid tracking (Y)")
    args = parser.parse_args()
    if args.open:
        open_photos(solve_photo)
        return
    source = int(args.source) if args.source.isdecimal() else args.source
    try:
        run_live(source, mirror=args.mirror, grid=args.grid, warp=args.warp,
                 dimensions=args.dimensions, cells=args.cells, glyphs=args.glyphs, read=args.read,
                 solving=args.solve, words=args.words, states=args.states)
    except (OSError, ValueError, cv.error) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
