import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import fitz  # PyMuPDF
import cv2
import numpy as np
import os

ROOM_TYPES = [
    "Unassigned", "Kitchen", "Office", "Hallway", "Closet", "Storage", "Stairwell", "Lobby", "Conference Room", "Classroom", "Washroom", "Utility", "Other",
]

PALETTE = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#34495e", "#e91e63", "#00bcd4",
]


class RoomExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Spacio — Floor Plan Analyser")

        self.pdf_path = None
        self.doc = None
        self.current_page = 0
        self.total_pages = 0
        self.original_image = None
        self.cv_image = None
        self.contours = []
        self.room_bboxes = []
        self.room_data = {}       # idx → {"label": str, "room_type": str}
        self.selected_idx = None
        self.photo_image = None
        self.current_page_pix = None

        self._build_ui()

    # ------------------------------------------------------------------ UI --

    def _build_ui(self):
        # Toolbar
        tb = tk.Frame(self.root, bd=1, relief=tk.FLAT)
        tb.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        tk.Button(tb, text="Load PDF", command=self.load_pdf).pack(side=tk.LEFT, padx=4)

        self.btn_prev = tk.Button(tb, text="◀", command=self.prev_page, state=tk.DISABLED, width=2)
        self.btn_prev.pack(side=tk.LEFT)
        self.page_label = tk.Label(tb, text="", width=12)
        self.page_label.pack(side=tk.LEFT)
        self.btn_next = tk.Button(tb, text="▶", command=self.next_page, state=tk.DISABLED, width=2)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        self.btn_detect = tk.Button(tb, text="Detect Rooms", command=self.process_image, state=tk.DISABLED)
        self.btn_detect.pack(side=tk.LEFT, padx=4)
        self.btn_debug = tk.Button(tb, text="Debug View", command=self.show_debug, state=tk.DISABLED)
        self.btn_debug.pack(side=tk.LEFT, padx=4)

        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        tk.Label(tb, text='Scale: 1" =').pack(side=tk.LEFT)
        self.scale_var = tk.StringVar()
        tk.Entry(tb, textvariable=self.scale_var, width=5).pack(side=tk.LEFT, padx=2)
        tk.Label(tb, text="ft").pack(side=tk.LEFT)
        tk.Button(tb, text="?", width=2, command=self._scale_help).pack(side=tk.LEFT, padx=2)

        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        self.status_label = tk.Label(tb, text="Load a PDF to begin.", anchor=tk.W)
        self.status_label.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)

        # Main area
        main = tk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True)

        # Canvas
        canvas_frame = tk.Frame(main)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        v_scroll = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL)
        h_scroll = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL)
        self.canvas = tk.Canvas(canvas_frame, bg="#555",
                                yscrollcommand=v_scroll.set,
                                xscrollcommand=h_scroll.set)
        v_scroll.config(command=self.canvas.yview)
        h_scroll.config(command=self.canvas.xview)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        self._build_sidebar(main)

    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, width=240, bd=1, relief=tk.SUNKEN)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        sb.pack_propagate(False)

        tk.Label(sb, text="Detected Rooms", font=("", 11, "bold")).pack(pady=(8, 2))

        list_frame = tk.Frame(sb)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=6)
        sb_scroll = tk.Scrollbar(list_frame)
        sb_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.room_listbox = tk.Listbox(list_frame, yscrollcommand=sb_scroll.set,
                                       selectmode=tk.SINGLE, activestyle="none")
        self.room_listbox.pack(fill=tk.BOTH, expand=True)
        sb_scroll.config(command=self.room_listbox.yview)
        self.room_listbox.bind("<<ListboxSelect>>", self.on_list_select)

        ttk.Separator(sb, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        tk.Label(sb, text="Selected Room", font=("", 10, "bold")).pack()

        form = tk.Frame(sb)
        form.pack(fill=tk.X, padx=8, pady=4)

        tk.Label(form, text="Label:", anchor=tk.W).grid(row=0, column=0, sticky=tk.W, pady=2)
        self.label_var = tk.StringVar()
        tk.Entry(form, textvariable=self.label_var).grid(row=0, column=1, sticky=tk.EW, pady=2)

        tk.Label(form, text="Type:", anchor=tk.W).grid(row=1, column=0, sticky=tk.W, pady=2)
        self.type_var = tk.StringVar(value=ROOM_TYPES[0])
        self.type_combo = ttk.Combobox(form, textvariable=self.type_var,
                                       values=ROOM_TYPES, state="readonly")
        self.type_combo.grid(row=1, column=1, sticky=tk.EW, pady=2)

        tk.Label(form, text="Area:", anchor=tk.W).grid(row=2, column=0, sticky=tk.W, pady=2)
        self.area_label = tk.Label(form, text="—", anchor=tk.W, fg="#444")
        self.area_label.grid(row=2, column=1, sticky=tk.W, pady=2)

        form.columnconfigure(1, weight=1)

        tk.Button(sb, text="Apply", command=self.apply_room_data, width=12).pack(pady=4)
        tk.Button(sb, text="Clear Label", command=self.clear_room_data, width=12).pack(pady=2)

        ttk.Separator(sb, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        self.summary_label = tk.Label(sb, text="", justify=tk.LEFT, anchor=tk.W,
                                      wraplength=220, fg="#333")
        self.summary_label.pack(padx=8, pady=4, fill=tk.X)

    # ---------------------------------------------------------------- PDF --

    def load_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("PDF Files", "*.pdf")])
        if not path:
            return
        try:
            if self.doc:
                self.doc.close()
            self.doc = fitz.open(path)
            self.pdf_path = path
            self.total_pages = len(self.doc)
            self.current_page = 0
            self.load_page(0)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load PDF:\n{e}")

    def load_page(self, page_num):
        try:
            page = self.doc[page_num]
            self.current_page_pix = page.get_pixmap(dpi=150)
            mode = "RGBA" if self.current_page_pix.alpha else "RGB"
            self.original_image = Image.frombytes(
                mode,
                [self.current_page_pix.width, self.current_page_pix.height],
                self.current_page_pix.samples,
            )
            self.cv_image = np.array(self.original_image.convert("RGB"))[:, :, ::-1].copy()

            self.contours = []
            self.room_bboxes = []
            self.room_data = {}
            self.selected_idx = None

            self.display_image(self.original_image)
            self.room_listbox.delete(0, tk.END)
            self.area_label.config(text="—")
            self.label_var.set("")
            self.type_var.set(ROOM_TYPES[0])
            self._refresh_summary()

            self.btn_detect.config(state=tk.NORMAL)
            self.btn_debug.config(state=tk.NORMAL)
            self.btn_prev.config(state=tk.NORMAL if page_num > 0 else tk.DISABLED)
            self.btn_next.config(state=tk.NORMAL if page_num < self.total_pages - 1 else tk.DISABLED)
            self.page_label.config(text=f"Page {page_num + 1} / {self.total_pages}")
            self.status_label.config(text=os.path.basename(self.pdf_path))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to render page {page_num + 1}:\n{e}")

    def prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self.load_page(self.current_page)

    def next_page(self):
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            self.load_page(self.current_page)

    def display_image(self, pil_image):
        self.canvas.delete("all")
        self.photo_image = ImageTk.PhotoImage(pil_image)
        self.canvas.config(scrollregion=(0, 0, pil_image.width, pil_image.height))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)

    # ----------------------------------------------------------- Detection --

    def _build_wall_mask(self):
        gray = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        # Use moderate dilation to seal most doorways
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(thresh, kernel, iterations=2)

    def _find_room_contours(self, walls):
        img_h, img_w = walls.shape
        min_area = (img_w * img_h) * 0.0005
        max_area = (img_w * img_h) * 0.50

        contours, hierarchy = cv2.findContours(walls, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return [], []

        room_contours, room_bboxes = [], []
        for i, cnt in enumerate(contours):
            if hierarchy[0][i][3] == -1:
                continue
            area = cv2.contourArea(cnt)
            if not (min_area < area < max_area):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = max(w, h) / max(min(w, h), 1)
            
            # If contour is very elongated or very large, try to split it using watershed
            if aspect > 8 or area > max_area * 0.3:
                split_contours = self._split_contour_watershed(cnt, walls, min_area)
                if len(split_contours) > 1:
                    for sub_cnt in split_contours:
                        sub_area = cv2.contourArea(sub_cnt)
                        if min_area < sub_area < max_area:
                            sx, sy, sw, sh = cv2.boundingRect(sub_cnt)
                            sub_aspect = max(sw, sh) / max(min(sw, sh), 1)
                            if sub_aspect < 15:
                                room_contours.append(sub_cnt)
                                room_bboxes.append((sx, sy, sw, sh))
                    continue
            
            # Keep as single room if splitting didn't work or wasn't needed
            if aspect < 15:
                room_contours.append(cnt)
                room_bboxes.append((x, y, w, h))

        return room_contours, room_bboxes
    
    def _split_contour_watershed(self, contour, walls, min_area):
        """Attempt to split a contour into multiple rooms using watershed."""
        try:
            # Create a mask for just this contour
            x, y, w, h = cv2.boundingRect(contour)
            mask = np.zeros(walls.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            
            # Invert to get the room interior (white)
            room_interior = cv2.bitwise_not(mask)
            
            # Distance transform to find room centers
            dist = cv2.distanceTransform(room_interior, cv2.DIST_L2, 5)
            
            # Find local maxima (room centers)
            # Normalize distance and threshold
            dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            _, sure_fg = cv2.threshold(dist_norm, 0.3 * dist_norm.max(), 255, cv2.THRESH_BINARY)
            
            # Find markers (connected components)
            sure_fg = sure_fg.astype(np.uint8)
            n_labels, markers = cv2.connectedComponents(sure_fg)
            
            # If only 1 or 2 components found, don't split
            if n_labels < 3:
                return [contour]
            
            # Watershed needs markers to be int32
            markers = markers.astype(np.int32)
            markers = markers + 1  # Background is 1, regions are 2+
            
            # Mark unknown region as 0
            unknown = cv2.subtract(room_interior, sure_fg)
            markers[unknown == 255] = 0
            
            # Apply watershed (needs 3-channel image)
            img_color = cv2.cvtColor(walls, cv2.COLOR_GRAY2BGR)
            markers = cv2.watershed(img_color, markers)
            
            # Extract individual room contours from watershed labels
            split_contours = []
            for label in range(2, n_labels + 1):
                region_mask = np.uint8(markers == label) * 255
                
                # Find contours of this region
                region_contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if region_contours:
                    largest = max(region_contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > min_area:
                        split_contours.append(largest)
            
            return split_contours if len(split_contours) > 1 else [contour]
        except Exception:
            # If watershed fails, return original contour
            return [contour]

    def process_image(self):
        if self.cv_image is None:
            return
        self.status_label.config(text="Detecting rooms…")
        self.root.update()

        walls = self._build_wall_mask()
        self.contours, self.room_bboxes = self._find_room_contours(walls)
        self.room_data = {}
        self.selected_idx = None

        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()

        count = len(self.contours)
        self.status_label.config(text=f"{count} rooms detected. Click a room to label it.")
        if count == 0:
            messagebox.showinfo("No rooms found",
                                "No rooms detected. Try Debug View to inspect the processed image.")

    # ----------------------------------------------------------- Overlays --

    def _room_color(self, idx):
        data = self.room_data.get(idx, {})
        if data.get("room_type", ROOM_TYPES[0]) != ROOM_TYPES[0]:
            return PALETTE[idx % len(PALETTE)]
        return "#aaaaaa"

    def _refresh_overlays(self):
        self.canvas.delete("room_shape")
        self.canvas.delete("room_label_tag")
        self.canvas.delete("selection")

        for idx, cnt in enumerate(self.contours):
            pts = cnt.reshape(-1, 2).tolist()
            flat = [c for pt in pts for c in pt]
            if len(flat) < 4:
                continue
            
            data = self.room_data.get(idx, {})
            is_labeled = data.get("room_type", ROOM_TYPES[0]) != ROOM_TYPES[0]
            color = self._room_color(idx)
            
            # Only fill labeled rooms; unlabeled rooms are outline-only
            if is_labeled:
                self.canvas.create_polygon(flat, outline=color, fill=color,
                                           stipple="gray25", width=2, tags="room_shape")
            else:
                self.canvas.create_polygon(flat, outline="#9b59b6", fill="",
                                           width=2, tags="room_shape")

            label = data.get("label") or data.get("room_type", "")
            if label and label != ROOM_TYPES[0]:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    self.canvas.create_text(cx, cy, text=label, fill="black",
                                            font=("Helvetica", 8, "bold"),
                                            tags="room_label_tag")

        if self.selected_idx is not None:
            self._draw_selection(self.selected_idx)

    def _draw_selection(self, idx):
        self.canvas.delete("selection")
        cnt = self.contours[idx]
        pts = cnt.reshape(-1, 2).tolist()
        flat = [c for pt in pts for c in pt]
        if len(flat) >= 4:
            self.canvas.create_polygon(flat, outline="#0078d7", fill="",
                                       width=3, tags="selection")

    # -------------------------------------------------------- Interaction --

    def on_canvas_click(self, event):
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        pt = (float(cx), float(cy))

        hit = None
        for i, cnt in enumerate(self.contours):
            if cv2.pointPolygonTest(cnt, pt, False) >= 0:
                hit = i
                break

        if hit is not None:
            self._select_room(hit)
        else:
            self.canvas.delete("selection")
            self.selected_idx = None

    def on_list_select(self, event):
        sel = self.room_listbox.curselection()
        if sel:
            self._select_room(sel[0])

    def _select_room(self, idx):
        self.selected_idx = idx
        self.room_listbox.selection_clear(0, tk.END)
        self.room_listbox.selection_set(idx)
        self.room_listbox.see(idx)
        self._draw_selection(idx)
        self._populate_editor(idx)

    def _populate_editor(self, idx):
        data = self.room_data.get(idx, {})
        self.label_var.set(data.get("label", ""))
        self.type_var.set(data.get("room_type", ROOM_TYPES[0]))
        self.area_label.config(text=self._area_text(idx))

    def apply_room_data(self):
        if self.selected_idx is None:
            return
        self.room_data[self.selected_idx] = {
            "label": self.label_var.get().strip(),
            "room_type": self.type_var.get(),
        }
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()

    def clear_room_data(self):
        if self.selected_idx is None:
            return
        self.room_data.pop(self.selected_idx, None)
        self.label_var.set("")
        self.type_var.set(ROOM_TYPES[0])
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()

    # --------------------------------------------------------- Sidebar ----

    def _area_text(self, idx):
        px_area = cv2.contourArea(self.contours[idx])
        try:
            scale_ft_per_inch = float(self.scale_var.get())
            # 150 DPI: 1 px = 1/150 drawing-inch; 1 drawing-inch = scale_ft_per_inch real feet
            ft_per_px = scale_ft_per_inch / 150.0
            sqft = px_area * (ft_per_px ** 2)
            return f"{sqft:,.1f} sq ft  ({px_area:,.0f} px²)"
        except (ValueError, ZeroDivisionError):
            return f"{px_area:,.0f} px²  (set scale for sq ft)"

    def _refresh_list(self):
        self.room_listbox.delete(0, tk.END)
        for idx in range(len(self.contours)):
            data = self.room_data.get(idx, {})
            label = data.get("label", "")
            rtype = data.get("room_type", ROOM_TYPES[0])
            name = label or (rtype if rtype != ROOM_TYPES[0] else f"Room {idx + 1}")
            px_area = cv2.contourArea(self.contours[idx])
            try:
                ft_per_px = float(self.scale_var.get()) / 150.0
                sqft = px_area * (ft_per_px ** 2)
                suffix = f"  {sqft:,.0f} ft²"
            except (ValueError, ZeroDivisionError):
                suffix = ""
            self.room_listbox.insert(tk.END, f"{name}{suffix}")

    def _refresh_summary(self):
        labeled = sum(1 for d in self.room_data.values()
                      if d.get("room_type", ROOM_TYPES[0]) != ROOM_TYPES[0])
        total = len(self.contours)
        try:
            ft_per_px = float(self.scale_var.get()) / 150.0
            total_sqft = sum(cv2.contourArea(c) * (ft_per_px ** 2) for c in self.contours)
            area_str = f"\nTotal area: {total_sqft:,.0f} sq ft"
        except (ValueError, ZeroDivisionError):
            area_str = ""
        self.summary_label.config(
            text=f"Rooms: {total}  |  Labeled: {labeled}{area_str}"
        )

    # ----------------------------------------------------------- Debug ----

    def show_debug(self):
        if self.cv_image is None:
            return
        walls = self._build_wall_mask()
        room_contours, _ = self._find_room_contours(walls)
        debug_rgb = cv2.cvtColor(walls, cv2.COLOR_GRAY2RGB)
        colors_bgr = [(80, 80, 255), (80, 255, 80), (255, 80, 80),
                      (60, 220, 255), (255, 80, 255), (60, 255, 220)]
        for i, cnt in enumerate(room_contours):
            cv2.drawContours(debug_rgb, [cnt], -1, colors_bgr[i % len(colors_bgr)], cv2.FILLED)
            cv2.drawContours(debug_rgb, [cnt], -1, (255, 255, 255), 1)

        win = tk.Toplevel(self.root)
        win.title(f"Debug — {len(room_contours)} rooms")
        lbl = tk.Label(win)
        lbl.pack()
        ph = ImageTk.PhotoImage(Image.fromarray(debug_rgb))
        lbl.config(image=ph)
        lbl.image = ph

    def _scale_help(self):
        messagebox.showinfo(
            "Scale Help",
            'Enter the real-world feet represented by 1 inch on the drawing.\n\n'
            'Common architectural scales:\n'
            '  1/8" = 1\'  →  enter  8\n'
            '  1/4" = 1\'  →  enter  4\n'
            '  1/16" = 1\'  →  enter 16\n\n'
            'After setting the scale, re-select a room or re-run detection to refresh areas.'
        )


if __name__ == "__main__":
    root = tk.Tk()
    w = min(1400, root.winfo_screenwidth() - 60)
    h = min(860, root.winfo_screenheight() - 60)
    root.geometry(f"{w}x{h}")
    RoomExtractorApp(root)
    root.mainloop()
