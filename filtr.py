import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk


class ImageFilterApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ЛР № 6 — Фильтрация и подавление шумов")
        self.root.geometry("1240x780")
        self.root.minsize(1000, 640)

        self.original_rgb: np.ndarray | None = None
        self.working_rgb: np.ndarray | None = None
        self.current_result: np.ndarray | None = None
        self.tk_img_left: ImageTk.PhotoImage | None = None
        self.tk_img_right: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._show_empty_placeholder()

    def _build_ui(self) -> None:
        control_frame = ttk.Frame(self.root, padding=12)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(
            control_frame, text="Выбрать фото...", command=self.open_image
        ).pack(fill=tk.X, pady=(0, 6))

        ttk.Button(
            control_frame, text="Сбросить к исходному", command=self.reset_to_original
        ).pack(fill=tk.X, pady=(0, 6))

        ttk.Button(
            control_frame, text="Сохранить результат...", command=self.save_image
        ).pack(fill=tk.X, pady=(0, 10))

        ttk.Separator(control_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Искусственный шум
        ttk.Label(
            control_frame, text="Искусственный шум:", font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(2, 4))

        self.noise_points_var = tk.BooleanVar(value=True)
        self.noise_lines_var = tk.BooleanVar(value=True)
        self.noise_circles_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(
            control_frame,
            text="Точки (импульсный шум)",
            variable=self.noise_points_var,
            command=self.regenerate_noise,
        ).pack(anchor="w")
        ttk.Checkbutton(
            control_frame,
            text="Линии",
            variable=self.noise_lines_var,
            command=self.regenerate_noise,
        ).pack(anchor="w")
        ttk.Checkbutton(
            control_frame,
            text="Окружности",
            variable=self.noise_circles_var,
            command=self.regenerate_noise,
        ).pack(anchor="w", pady=(0, 4))

        ttk.Button(
            control_frame, text="Перегенерировать шум", command=self.regenerate_noise
        ).pack(fill=tk.X, pady=(0, 10))

        ttk.Separator(control_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Режим обработки
        ttk.Label(
            control_frame, text="Режим обработки:", font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(2, 4))
        self.mode_var = tk.StringVar(value="none")
        modes = [
            ("Без фильтра", "none"),
            ("Шумоподавление: Равномерный фильтр", "uniform"),
            ("Шумоподавление: Фильтр Гаусса", "gauss"),
            ("Резкость: Ядро 3x3 (из методички)", "sharp_kernel"),
            ("Резкость: Unsharp Masking", "sharp_unsharp"),
            ("Спецэффект: Стекло", "glass"),
        ]
        for text, val in modes:
            ttk.Radiobutton(
                control_frame,
                text=text,
                variable=self.mode_var,
                value=val,
                command=self.update_preview,
            ).pack(anchor="w", pady=1)

        ttk.Separator(control_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        # Ползунок апертуры
        self.aperture_label = ttk.Label(
            control_frame, text="Апертура фильтра: 1 x 1", font=("Segoe UI", 9, "bold")
        )
        self.aperture_label.pack(anchor="w")
        self.aperture_var = tk.IntVar(value=1)
        tk.Scale(
            control_frame,
            from_=1,
            to=51,
            resolution=2,
            orient=tk.HORIZONTAL,
            variable=self.aperture_var,
            command=lambda _: self.update_preview(),
        ).pack(fill=tk.X, pady=(0, 8))

        # Ползунок сигмы (ниже ползунка апертуры)
        self.sigma_label = ttk.Label(
            control_frame, text="Сигма (σ): 0.7", font=("Segoe UI", 9, "bold")
        )
        self.sigma_label.pack(anchor="w")
        self.sigma_var = tk.DoubleVar(value=0.7)
        tk.Scale(
            control_frame,
            from_=0.1,
            to=10.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.sigma_var,
            command=lambda _: self.update_preview(),
        ).pack(fill=tk.X, pady=(0, 8))

        # Ползунок силы резкости
        self.sharp_label = ttk.Label(
            control_frame, text="Сила резкости: 0.0", font=("Segoe UI", 9, "bold")
        )
        self.sharp_label.pack(anchor="w")
        self.sharp_var = tk.DoubleVar(value=0)
        tk.Scale(
            control_frame,
            from_=0,
            to=10.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.sharp_var,
            command=lambda _: self.update_preview(),
        ).pack(fill=tk.X, pady=(0, 8))

        # Ползунок радиуса спецэффекта «Стекло»
        self.glass_label = ttk.Label(
            control_frame, text="Радиус «Стекла»: 0 px", font=("Segoe UI", 9, "bold")
        )
        self.glass_label.pack(anchor="w")
        self.glass_var = tk.IntVar(value=0)
        tk.Scale(
            control_frame,
            from_=0,
            to=50,
            resolution=1,
            orient=tk.HORIZONTAL,
            variable=self.glass_var,
            command=lambda _: self.update_preview(),
        ).pack(fill=tk.X, pady=(0, 8))

        self.compare_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            control_frame,
            text="Показывать «До / После» рядом",
            variable=self.compare_var,
            command=self.update_preview,
        ).pack(anchor="w", pady=(4, 0))

        # Правая область отображения
        view_frame = ttk.Frame(self.root, padding=10)
        view_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.left_title = ttk.Label(
            view_frame, text="Исходное фото", font=("Segoe UI", 10, "bold")
        )
        self.left_title.grid(row=0, column=0, pady=(0, 4))

        self.right_title = ttk.Label(
            view_frame, text="Результат", font=("Segoe UI", 10, "bold")
        )
        self.right_title.grid(row=0, column=1, pady=(0, 4))

        self.left_canvas = tk.Label(
            view_frame,
            text="добавьте фото",
            fg="#cccccc",
            bg="#1e1e1e",
            font=("Segoe UI", 16),
        )
        self.left_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 6))

        self.right_canvas = tk.Label(
            view_frame,
            text="добавьте фото",
            fg="#cccccc",
            bg="#1e1e1e",
            font=("Segoe UI", 16),
        )
        self.right_canvas.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        view_frame.columnconfigure(0, weight=1)
        view_frame.columnconfigure(1, weight=1)
        view_frame.rowconfigure(1, weight=1)

        self.view_frame = view_frame
        self.root.bind("<Configure>", self._on_resize)

    def _show_empty_placeholder(self) -> None:
        self.original_rgb = None
        self.working_rgb = None
        self.current_result = None
        self.tk_img_left = None
        self.tk_img_right = None
        self.left_canvas.config(image="", text="добавьте фото")
        self.right_canvas.config(image="", text="добавьте фото")

    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите фотографию",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return

        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            messagebox.showerror("Ошибка", "Не удалось открыть выбранное изображение.")
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        max_side = 1000
        h, w = rgb.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            rgb = cv2.resize(
                rgb,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        self.original_rgb = rgb
        self.working_rgb = rgb.copy()
        self.mode_var.set("none")
        self.update_preview()

    def reset_to_original(self) -> None:
        if self.original_rgb is None:
            return
        self.working_rgb = self.original_rgb.copy()
        self.mode_var.set("none")
        self.update_preview()

    def save_image(self) -> None:
        if self.current_result is None:
            messagebox.showwarning("Нет фото", "Сначала выберите фотографию.")
            return

        path = filedialog.asksaveasfilename(
            title="Сохранить результат",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
        )
        if not path:
            return

        bgr = cv2.cvtColor(self.current_result, cv2.COLOR_RGB2BGR)
        ext = "." + path.rsplit(".", 1)[-1].lower()
        ok, buf = cv2.imencode(ext, bgr)
        if ok:
            buf.tofile(path)
            messagebox.showinfo("Сохранено", f"Изображение сохранено:\n{path}")

    @staticmethod
    def gaussian_kernel_manual(ksize: int, sigma: float) -> np.ndarray:
        r = ksize // 2
        coords = np.arange(-r, r + 1, dtype=np.float32)
        x, y = np.meshgrid(coords, coords)
        kernel = np.exp(-(x ** 2 + y ** 2) / (2.0 * (sigma ** 2)))
        kernel /= np.sum(kernel)
        return kernel.astype(np.float32)

    def regenerate_noise(self) -> None:
        if self.original_rgb is None:
            messagebox.showwarning("Нет фото", "Сначала выберите фотографию.")
            return

        rng = np.random.default_rng()
        noisy = self.original_rgb.copy()
        h, w, _ = noisy.shape

        if self.noise_points_var.get():
            num_points = max(500, (h * w) // 130)
            pts_y = rng.integers(0, h, size=num_points)
            pts_x = rng.integers(0, w, size=num_points)
            noisy[pts_y, pts_x] = rng.choice([0, 255], size=(num_points, 1))

        if self.noise_lines_var.get():
            for _ in range(22):
                p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                color = tuple(int(c) for c in rng.integers(0, 256, size=3))
                cv2.line(noisy, p1, p2, color, int(rng.integers(1, 3)), lineType=cv2.LINE_AA)

        if self.noise_circles_var.get():
            for _ in range(16):
                center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                radius = int(rng.integers(8, 32))
                color = tuple(int(c) for c in rng.integers(0, 256, size=3))
                cv2.circle(
                    noisy, center, radius, color, int(rng.integers(1, 3)), lineType=cv2.LINE_AA
                )

        self.working_rgb = noisy
        self.update_preview()

    def _process_image(self) -> np.ndarray:
        assert self.working_rgb is not None
        base = self.working_rgb
        mode = self.mode_var.get()

        k = int(self.aperture_var.get())
        if k % 2 == 0:
            k += 1
        sigma = float(self.sigma_var.get())
        sharp_k = float(self.sharp_var.get())
        glass_r = int(self.glass_var.get())

        self.aperture_label.config(text=f"Апертура фильтра: {k} x {k}")
        self.sigma_label.config(text=f"Сигма (σ): {sigma:.1f}")
        self.sharp_label.config(text=f"Сила резкости: {sharp_k:.1f}")
        self.glass_label.config(text=f"Радиус «Стекла»: {glass_r} px")

        if mode == "none":
            return base.copy()

        if mode == "uniform":
            return cv2.blur(base, (k, k))

        if mode == "gauss":
            kernel = self.gaussian_kernel_manual(k, sigma)
            res = cv2.filter2D(base.astype(np.float32), -1, kernel)
            return np.clip(res, 0, 255).astype(np.uint8)

        if mode == "sharp_kernel":
            kernel = np.full((3, 3), -sharp_k / 8.0, dtype=np.float32)
            kernel[1, 1] = sharp_k + 1.0
            res = cv2.filter2D(base.astype(np.float32), -1, kernel)
            return np.clip(res, 0, 255).astype(np.uint8)

        if mode == "sharp_unsharp":
            blurred = cv2.GaussianBlur(base, (0, 0), sigmaX=2.0)
            amount = 0.4 * sharp_k
            return cv2.addWeighted(base, 1.0 + amount, blurred, -amount, 0)

        if mode == "glass":
            rng = np.random.default_rng(123)
            h, w, _ = base.shape
            dx = rng.integers(-glass_r, glass_r + 1, size=(h, w))
            dy = rng.integers(-glass_r, glass_r + 1, size=(h, w))
            x_idx, y_idx = np.meshgrid(np.arange(w), np.arange(h))
            src_x = np.clip(x_idx + dx, 0, w - 1)
            src_y = np.clip(y_idx + dy, 0, h - 1)
            return base[src_y, src_x]

        return base.copy()

    def _fit_to_box(
        self, rgb: np.ndarray, max_w: int, max_h: int
    ) -> ImageTk.PhotoImage:
        h, w = rgb.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        pil_img = Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(pil_img)

    def update_preview(self) -> None:
        if self.original_rgb is None or self.working_rgb is None:
            return

        self.current_result = self._process_image()
        show_compare = self.compare_var.get()

        total_w = max(400, self.view_frame.winfo_width() - 30)
        total_h = max(300, self.view_frame.winfo_height() - 45)

        if show_compare:
            self.left_title.grid()
            self.left_canvas.grid()
            self.right_title.grid(row=0, column=1)
            self.right_canvas.grid(row=1, column=1)

            box_w = total_w // 2 - 10
            self.tk_img_left = self._fit_to_box(self.original_rgb, box_w, total_h)
            self.left_canvas.config(image=self.tk_img_left, text="")

            self.tk_img_right = self._fit_to_box(self.current_result, box_w, total_h)
            self.right_canvas.config(image=self.tk_img_right, text="")
        else:
            self.left_title.grid_remove()
            self.left_canvas.grid_remove()
            self.right_title.grid(row=0, column=0, columnspan=2)
            self.right_canvas.grid(row=1, column=0, columnspan=2)

            self.tk_img_right = self._fit_to_box(self.current_result, total_w, total_h)
            self.right_canvas.config(image=self.tk_img_right, text="")

    def _on_resize(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self.update_preview()


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageFilterApp(root)
    root.mainloop()