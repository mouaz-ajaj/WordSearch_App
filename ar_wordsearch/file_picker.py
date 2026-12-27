"""Select a photo and word list with native dialogs. No camera is required."""

from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .search import load_words
    from .solver import solution_preview
else:
    from search import load_words
    from solver import solution_preview


TEST_DIR = Path(__file__).resolve().parents[1] / "myTest"


class OpenButton:
    """HighGUI callbacks only record clicks. Dialogs run after waitKey returns."""

    def __init__(self):
        self.clicked = False
        self.left = self.right = self.bottom = 0
        self.bound = False

    def mouse(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONUP and self.left <= x < self.right and 3 <= y < self.bottom:
            self.clicked = True

    def show(self, window, view):
        # Draw only on the disposable preview, outside the frame used for solving.
        width = view.shape[1]
        compact = width < 950
        self.right = width - 8
        self.left = max(0, self.right - (128 if compact else 174))
        self.bottom = 21 if compact else 32
        color = (145, 235, 185)
        cv.rectangle(view, (self.left, 3), (self.right-1, self.bottom-1), color, -1)
        cv.putText(view, "Open image  [I]", (self.left+10, 16 if compact else 23), 0,
                   0.43 if compact else 0.56, (38, 29, 20), 1 if compact else 2, cv.LINE_AA)
        cv.imshow(window, view)
        if not self.bound:
            try:
                cv.setMouseCallback(window, self.mouse)
                self.bound = True
            except cv.error:
                # Some HighGUI backends only support the keyboard shortcut.
                self.bound = True


def choose_pair(parent, ask):
    TEST_DIR.mkdir(exist_ok=True)
    name = ask(parent=parent, title="1 / 2    Choose grid image", initialdir=str(TEST_DIR),
               filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not name:
        return None
    image = Path(name)
    words = ask(parent=parent, title="2 / 2    Choose words (5-10, one per line)",
                initialdir=str(image.parent), filetypes=[("Word lists", "*.txt")])
    return (image, Path(words)) if words else None


def read_pair(image, word_file):
    words = load_words(word_file)
    data = np.fromfile(image, dtype=np.uint8)
    frame = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise ValueError("Cannot read the image. Choose a valid PNG or JPEG.")
    return frame, words


def open_photos(solve_photo):
    # Tk is a Python standard library UI component. Only load it on request.
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.withdraw()
    root.title("Word Search")
    root.attributes("-topmost", True)
    root.update_idletasks()
    try:
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        result = ttk.Label(root)
        result.pack()
        preview = None

        def choose():
            nonlocal preview
            while True:
                try:
                    pair = choose_pair(root, filedialog.askopenfilename)
                    if pair is None:
                        if preview is None:
                            root.quit()
                        return
                    image, words = pair
                    frame, requested = read_pair(image, words)
                    root.config(cursor="watch")
                    root.update_idletasks()
                    warped, solution = solve_photo(frame, requested, words.name)
                    picture = solution_preview(warped, solution, controls="")
                    scale = min(1, (root.winfo_screenwidth()-50)/picture.shape[1],
                                (root.winfo_screenheight()-170)/picture.shape[0])
                    small = cv.resize(picture, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                    photo = tk.PhotoImage(master=root, data=cv.imencode(".png", small)[1].tobytes())
                    result.configure(image=photo)
                    result.image = photo
                    preview = picture
                    root.title(f"Word Search   |   {image.name}   |   {words.name}")
                    root.deiconify()
                    root.attributes("-topmost", False)
                    return
                except (OSError, ValueError, cv.error) as error:
                    if not messagebox.askretrycancel("Cannot solve this image", str(error), parent=root):
                        if preview is None:
                            root.quit()
                        return
                finally:
                    root.config(cursor="")

        def save():
            path = filedialog.asksaveasfilename(parent=root, title="Save solution",
                initialdir=str(TEST_DIR), initialfile="solution.png",
                defaultextension=".png", filetypes=[("PNG image", "*.png")])
            if path:
                try:
                    cv.imencode(".png", preview)[1].tofile(path)
                except (OSError, cv.error) as error:
                    messagebox.showerror("Cannot save solution", str(error), parent=root)

        ttk.Button(bar, text="Open image", command=choose).pack(side="left", padx=4)
        ttk.Button(bar, text="Save solution", command=save).pack(side="left", padx=4)
        ttk.Button(bar, text="Close", command=root.quit).pack(side="right", padx=4)
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.bind("<Escape>", lambda event: root.quit())
        root.bind("<Control-o>", lambda event: choose())
        choose()
        if preview is not None:
            root.mainloop()
    finally:
        root.destroy()
