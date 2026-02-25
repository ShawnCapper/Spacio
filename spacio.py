import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import fitz  # PyMuPDF
import cv2
import numpy as np
import os
import copy
import json
from collections import deque

MAX_HISTORY = 50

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
        self.pages_data = {}      # page_num → {"contours": [], "room_bboxes": [], "room_data": {}}
        self.selected_idx = None
        self.photo_image = None
        self.current_page_pix = None

        # Editing state
        self.edit_mode = None        # None | "draw" | "edit_vertices" | "bridge"
        self.draw_points = []        # canvas (x, y) tuples for in-progress polygon
        self.multi_select = set()    # indices selected for merge / bulk delete
        self.drag_vertex_idx = None  # vertex index being dragged in edit_vertices
        self.drag_last = None        # last drag (x, y)

        # Bridge state (lines spanning gaps between rooms, used during merge)
        self.pending_bridges = []    # list of ((x1,y1),(x2,y2)) canvas-coord pairs
        self.bridge_start = None     # first click point while in bridge mode

        # Undo / redo
        self._undo_stack = deque(maxlen=MAX_HISTORY)
        self._redo_stack = deque(maxlen=MAX_HISTORY)

        self._build_ui()

    # ------------------------------------------------------------------ UI --

    def _build_ui(self):
        # Toolbar
        tb = tk.Frame(self.root, bd=1, relief=tk.FLAT)
        tb.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        tk.Button(tb, text="Load PDF", command=self.load_pdf).pack(side=tk.LEFT, padx=4)
        tk.Button(tb, text="Save Project", command=self.save_project).pack(side=tk.LEFT, padx=4)
        tk.Button(tb, text="Load Project", command=self.load_project).pack(side=tk.LEFT, padx=4)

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

        # Edit toolbar
        etb = tk.Frame(self.root, bd=1, relief=tk.FLAT)
        etb.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(0, 4))
        tk.Label(etb, text="Edit:").pack(side=tk.LEFT, padx=4)
        self.btn_draw = tk.Button(etb, text="Draw Room", command=self.toggle_draw_mode)
        self.btn_draw.pack(side=tk.LEFT, padx=2)
        self.btn_edit_verts = tk.Button(etb, text="Edit Vertices", command=self.toggle_edit_vertices_mode)
        self.btn_edit_verts.pack(side=tk.LEFT, padx=2)
        ttk.Separator(etb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        self.btn_delete = tk.Button(etb, text="Delete Room", command=self.delete_room, state=tk.DISABLED)
        self.btn_delete.pack(side=tk.LEFT, padx=2)
        self.btn_merge = tk.Button(etb, text="Merge Rooms", command=self.merge_rooms, state=tk.DISABLED)
        self.btn_merge.pack(side=tk.LEFT, padx=2)
        self.btn_bridge = tk.Button(etb, text="Draw Bridge", command=self.toggle_bridge_mode)
        self.btn_bridge.pack(side=tk.LEFT, padx=2)
        self.btn_clear_bridges = tk.Button(etb, text="Clear Bridges", command=self.clear_bridges,
                                           state=tk.DISABLED)
        self.btn_clear_bridges.pack(side=tk.LEFT, padx=2)
        ttk.Separator(etb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        self.btn_undo = tk.Button(etb, text="⟲ Undo", command=self.undo, state=tk.DISABLED, width=8)
        self.btn_undo.pack(side=tk.LEFT, padx=2)
        self.btn_redo = tk.Button(etb, text="⟳ Redo", command=self.redo, state=tk.DISABLED, width=8)
        self.btn_redo.pack(side=tk.LEFT, padx=2)
        ttk.Separator(etb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        tk.Label(etb, text="Simplify ε:").pack(side=tk.LEFT)
        self.simplify_var = tk.StringVar(value="0.5")
        tk.Entry(etb, textvariable=self.simplify_var, width=5).pack(side=tk.LEFT, padx=2)
        tk.Label(etb, text="%", fg="#555").pack(side=tk.LEFT)
        self.btn_simplify = tk.Button(etb, text="Simplify Room",
                                      command=self.simplify_room, state=tk.DISABLED)
        self.btn_simplify.pack(side=tk.LEFT, padx=2)
        self.btn_simplify_all = tk.Button(etb, text="Simplify All",
                                          command=self.simplify_all_rooms, state=tk.DISABLED)
        self.btn_simplify_all.pack(side=tk.LEFT, padx=2)
        tk.Label(etb, text=" Ctrl+click to multi-select for merge", fg="#888").pack(side=tk.LEFT, padx=8)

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
        self.canvas.bind("<Double-Button-1>", self.on_canvas_double_click)
        self.canvas.bind("<Motion>", self.on_canvas_motion)
        self.canvas.bind("<B1-Motion>", self.on_canvas_b1_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.root.bind("<Escape>", lambda e: self.cancel_draw())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-Z>", lambda e: self.redo())   # Ctrl+Shift+Z
        self.root.bind("<Control-y>", lambda e: self.redo())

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
            self.pages_data = {}
            self.load_page(0)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load PDF:\n{e}")

    def save_project(self):
        if not self.pdf_path:
            messagebox.showerror("Error", "No PDF loaded.")
            return
        
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
            title="Save Project"
        )
        if not path:
            return
            
        try:
            self._save_current_page_state()
            
            serializable_pages_data = {}
            for page_num, data in self.pages_data.items():
                serializable_pages_data[page_num] = {
                    "contours": [cnt.tolist() for cnt in data["contours"]],
                    "room_bboxes": data["room_bboxes"],
                    "room_data": data["room_data"]
                }
            
            project_data = {
                "pdf_path": self.pdf_path,
                "current_page": self.current_page,
                "pages_data": serializable_pages_data,
                "scale": self.scale_var.get()
            }
            
            with open(path, 'w') as f:
                json.dump(project_data, f, indent=2)
                
            self.status_label.config(text=f"Project saved to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save project:\n{e}")

    def load_project(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON Files", "*.json")],
            title="Load Project"
        )
        if not path:
            return
            
        try:
            with open(path, 'r') as f:
                project_data = json.load(f)
                
            pdf_path = project_data.get("pdf_path")
            if not pdf_path or not os.path.exists(pdf_path):
                messagebox.showerror("Error", f"PDF file not found: {pdf_path}")
                return
                
            # Load PDF
            if self.doc:
                self.doc.close()
            self.doc = fitz.open(pdf_path)
            self.pdf_path = pdf_path
            self.total_pages = len(self.doc)
            
            # Restore pages_data
            self.pages_data = {}
            if "pages_data" in project_data:
                for page_num_str, data in project_data["pages_data"].items():
                    page_num = int(page_num_str)
                    self.pages_data[page_num] = {
                        "contours": [np.array(cnt, dtype=np.int32) for cnt in data.get("contours", [])],
                        "room_bboxes": data.get("room_bboxes", []),
                        "room_data": {int(k): v for k, v in data.get("room_data", {}).items()}
                    }
            else:
                # Backwards compatibility for old project files
                contours_list = project_data.get("contours", [])
                room_data_str_keys = project_data.get("room_data", {})
                self.pages_data[project_data.get("current_page", 0)] = {
                    "contours": [np.array(cnt, dtype=np.int32) for cnt in contours_list],
                    "room_bboxes": project_data.get("room_bboxes", []),
                    "room_data": {int(k): v for k, v in room_data_str_keys.items()}
                }
            
            self.scale_var.set(project_data.get("scale", ""))
            
            # Load page
            self.current_page = project_data.get("current_page", 0)
            self.load_page(self.current_page)
            
            self.status_label.config(text=f"Project loaded from {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load project:\n{e}")

    def _save_current_page_state(self):
        if self.doc is None:
            return
        self.pages_data[self.current_page] = {
            "contours": [c.copy() for c in self.contours],
            "room_bboxes": list(self.room_bboxes),
            "room_data": copy.deepcopy(self.room_data)
        }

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

            page_state = self.pages_data.get(page_num, {"contours": [], "room_bboxes": [], "room_data": {}})
            self.contours = [c.copy() for c in page_state["contours"]]
            self.room_bboxes = list(page_state["room_bboxes"])
            self.room_data = copy.deepcopy(page_state["room_data"])

            self.selected_idx = None
            self.edit_mode = None
            self.draw_points = []
            self.multi_select.clear()
            self.drag_vertex_idx = None
            self.drag_last = None

            self._undo_stack.clear()
            self._redo_stack.clear()
            self._refresh_undo_buttons()

            self.display_image(self.original_image)
            self._refresh_overlays()
            self._refresh_list()
            self._refresh_summary()
            self._update_edit_button_states()

            self.area_label.config(text="—")
            self.label_var.set("")
            self.type_var.set(ROOM_TYPES[0])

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
            self._save_current_page_state()
            self.current_page -= 1
            self.load_page(self.current_page)

    def next_page(self):
        if self.current_page < self.total_pages - 1:
            self._save_current_page_state()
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

        # Remove small isolated connected components (text, numbers, dimension
        # annotations).  Walls form large connected structures; room labels are
        # small isolated blobs.  At 150 DPI a typical text character is a few
        # hundred px² at most, while any real wall segment is much larger.
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        img_h, img_w = thresh.shape
        # Scale threshold with image size; floor-plan text blobs are rarely > 0.004 %
        min_blob = max(200, int(img_w * img_h * 0.00004))
        cleaned = np.zeros_like(thresh)
        for lbl in range(1, n_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_blob:
                cleaned[labels == lbl] = 255

        # Dilate to seal doorway gaps and connect wall segments (original parameters)
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(cleaned, kernel, iterations=2)

    def _find_room_contours(self, walls):
        img_h, img_w = walls.shape
        # Lowered from 0.0005 → 0.0002 so small labelled rooms aren't dropped
        min_area = (img_w * img_h) * 0.0002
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

        # ---- Ghost-contour filter -----------------------------------------
        # Text remnants that survive preprocessing can still create small
        # "phantom" closed regions wholly inside a real room.  Drop any
        # candidate whose centroid sits inside a larger detected room (area
        # ratio < 0.55) — these are almost never legitimate nested spaces at
        # floor-plan scale.
        if len(room_contours) > 1:
            areas = [cv2.contourArea(c) for c in room_contours]
            keep = [True] * len(room_contours)
            for i, cnt_i in enumerate(room_contours):
                if not keep[i]:
                    continue
                M = cv2.moments(cnt_i)
                if M["m00"] == 0:
                    continue
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                for j, cnt_j in enumerate(room_contours):
                    if i == j or not keep[j]:
                        continue
                    if (cv2.pointPolygonTest(cnt_j, (float(cx), float(cy)), False) > 0
                            and areas[i] < areas[j] * 0.55):
                        keep[i] = False
                        break
            room_contours = [c for c, k in zip(room_contours, keep) if k]
            room_bboxes   = [b for b, k in zip(room_bboxes,   keep) if k]
        # -------------------------------------------------------------------

        return room_contours, room_bboxes
    
    def _simplify_contour(self, cnt, epsilon_ratio=0.005):
        """Douglas-Peucker simplification. epsilon_ratio is fraction of perimeter."""
        perimeter = cv2.arcLength(cnt, True)
        epsilon = max(1.0, perimeter * epsilon_ratio)
        simplified = cv2.approxPolyDP(cnt, epsilon, True)
        # Fall back to original if simplification collapses the polygon
        if len(simplified) < 3:
            return cnt
        return simplified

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
        self._push_history()
        self.contours, self.room_bboxes = self._find_room_contours(walls)
        self.room_data = {}
        self.selected_idx = None

        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        self._update_edit_button_states()

        count = len(self.contours)
        if count == 0:
            messagebox.showinfo("No rooms found",
                                "No rooms detected. Try Debug View to inspect the processed image.")
            self.status_label.config(text="No rooms detected.")
            return
        self.status_label.config(text=f"{count} rooms detected. Auto-labelling…")
        self.root.update()
        self.auto_label_rooms()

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
        self.canvas.delete("multi_sel")

        for idx, cnt in enumerate(self.contours):
            pts = cnt.reshape(-1, 2).tolist()
            flat = [c for pt in pts for c in pt]
            if len(flat) < 4:
                continue

            data = self.room_data.get(idx, {})
            is_labeled = data.get("room_type", ROOM_TYPES[0]) != ROOM_TYPES[0]
            color = self._room_color(idx)

            if is_labeled:
                self.canvas.create_polygon(flat, outline=color, fill=color,
                                           stipple="gray25", width=2, tags="room_shape")
            else:
                self.canvas.create_polygon(flat, outline="#9b59b6", fill="",
                                           width=2, tags="room_shape")

            # Multi-select highlight
            if idx in self.multi_select:
                self.canvas.create_polygon(flat, outline="#00c8ff", fill="",
                                           width=3, dash=(6, 3), tags="multi_sel")

            label = data.get("label") or data.get("room_type", "")
            # Only display label text on canvas if room_type has been manually set
            # (auto-labels stay in sidebar but not as overlays)
            if label and data.get("room_type", ROOM_TYPES[0]) != ROOM_TYPES[0]:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    self.canvas.create_text(cx, cy, text=label, fill="black",
                                            font=("Helvetica", 8, "bold"),
                                            tags="room_label_tag")

        if self.selected_idx is not None:
            self._draw_selection(self.selected_idx)

        # Keep vertex handles on top when in edit_vertices mode
        if self.edit_mode == "edit_vertices" and self.selected_idx is not None:
            self._draw_vertex_handles(self.selected_idx)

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

        if self.edit_mode == "draw":
            self._add_draw_point(cx, cy)
            return

        if self.edit_mode == "bridge":
            self._add_bridge_point(cx, cy)
            return

        if self.edit_mode == "edit_vertices":
            hit_v = self._find_nearest_vertex(cx, cy)
            if hit_v is not None:
                self.drag_vertex_idx = hit_v
                self.drag_last = (cx, cy)
            return

        # Normal selection (with optional Ctrl for multi-select)
        ctrl = bool(event.state & 0x4)
        pt = (float(cx), float(cy))
        hit = None
        for i, cnt in enumerate(self.contours):
            if cv2.pointPolygonTest(cnt, pt, False) >= 0:
                hit = i
                break

        if hit is not None:
            if ctrl:
                if hit in self.multi_select:
                    self.multi_select.discard(hit)
                else:
                    self.multi_select.add(hit)
            else:
                self.multi_select.clear()
            self._select_room(hit)
        else:
            if not ctrl:
                self.multi_select.clear()
            self.canvas.delete("selection")
            self.canvas.delete("multi_sel")
            self.selected_idx = None
            self._update_edit_button_states()
            self._refresh_overlays()

    def on_canvas_double_click(self, event):
        if self.edit_mode == "draw":
            self.finish_draw()

    def on_canvas_motion(self, event):
        if self.edit_mode not in ("draw", "bridge") or not (
                self.draw_points or self.bridge_start):
            return
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        self.canvas.delete("draw_cursor")
        if self.edit_mode == "draw" and self.draw_points:
            p = self.draw_points[-1]
            self.canvas.create_line(p[0], p[1], cx, cy, fill="#0078d7",
                                    dash=(4, 4), tags="draw_cursor")
        elif self.edit_mode == "bridge" and self.bridge_start:
            p = self.bridge_start
            self.canvas.create_line(p[0], p[1], cx, cy, fill="#ff8c00",
                                    dash=(6, 3), width=2, tags="draw_cursor")

    def on_canvas_b1_motion(self, event):
        if self.edit_mode != "edit_vertices" or self.drag_vertex_idx is None:
            return
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        idx = self.selected_idx
        if idx is None or idx >= len(self.contours):
            return
        self.contours[idx][self.drag_vertex_idx][0] = [int(cx), int(cy)]
        self.drag_last = (cx, cy)
        self._refresh_overlays()

    def on_canvas_release(self, event):
        if self.edit_mode == "edit_vertices" and self.drag_vertex_idx is not None:
            if self.selected_idx is not None:
                # Only push history when the mouse is released (not on every pixel drag)
                self._push_history()
                x, y, w, h = cv2.boundingRect(self.contours[self.selected_idx])
                self.room_bboxes[self.selected_idx] = (x, y, w, h)
        self.drag_vertex_idx = None
        self.drag_last = None

    def on_list_select(self, event):
        sel = self.room_listbox.curselection()
        if sel:
            self._select_room(sel[0])

    def _select_room(self, idx):
        self.selected_idx = idx
        self.room_listbox.selection_clear(0, tk.END)
        self.room_listbox.selection_set(idx)
        self.room_listbox.see(idx)
        self._refresh_overlays()
        self._populate_editor(idx)
        self._update_edit_button_states()
        if self.edit_mode == "edit_vertices":
            self._draw_vertex_handles(idx)

    def _populate_editor(self, idx):
        data = self.room_data.get(idx, {})
        self.label_var.set(data.get("label", ""))
        self.type_var.set(data.get("room_type", ROOM_TYPES[0]))
        self.area_label.config(text=self._area_text(idx))

    def apply_room_data(self):
        if self.selected_idx is None:
            return
        self._push_history()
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
        self._push_history()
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

    # ------------------------------------------------- Undo / Redo -------

    def _snapshot(self):
        """Return a deep-copyable snapshot of all mutable room state."""
        return {
            "contours":   [c.copy() for c in self.contours],
            "room_bboxes": list(self.room_bboxes),
            "room_data":  copy.deepcopy(self.room_data),
        }

    def _push_history(self):
        """Save the current state before a mutating action."""
        self._undo_stack.append(self._snapshot())
        self._redo_stack.clear()
        self._refresh_undo_buttons()

    def _restore_snapshot(self, snap):
        self.contours   = [c.copy() for c in snap["contours"]]
        self.room_bboxes = list(snap["room_bboxes"])
        self.room_data  = copy.deepcopy(snap["room_data"])
        self.selected_idx = None
        self.multi_select.clear()
        self._set_edit_mode(None)
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        self._update_edit_button_states()

    def undo(self):
        if not self._undo_stack:
            return
        self._redo_stack.append(self._snapshot())
        self._restore_snapshot(self._undo_stack.pop())
        self._refresh_undo_buttons()
        self.status_label.config(text=f"Undo — {len(self._undo_stack)} step(s) remaining.")

    def redo(self):
        if not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot())
        self._restore_snapshot(self._redo_stack.pop())
        self._refresh_undo_buttons()
        self.status_label.config(text=f"Redo — {len(self._redo_stack)} step(s) remaining.")

    def _refresh_undo_buttons(self):
        self.btn_undo.config(state=tk.NORMAL if self._undo_stack else tk.DISABLED)
        self.btn_redo.config(state=tk.NORMAL if self._redo_stack else tk.DISABLED)

    # ---------------------------------------------------- Edit helpers ----

    def _set_edit_mode(self, mode):
        self.edit_mode = mode
        self.canvas.delete("draw_preview")
        self.canvas.delete("draw_cursor")
        self.canvas.delete("vertex_handle")
        self.draw_points = []
        self.bridge_start = None
        self.drag_vertex_idx = None
        self.btn_draw.config(relief=tk.SUNKEN if mode == "draw" else tk.RAISED)
        self.btn_edit_verts.config(relief=tk.SUNKEN if mode == "edit_vertices" else tk.RAISED)
        self.btn_bridge.config(relief=tk.SUNKEN if mode == "bridge" else tk.RAISED)
        if mode == "draw":
            self.canvas.config(cursor="crosshair")
            self.status_label.config(
                text="Click to place vertices — double-click to close, Esc to cancel")
        elif mode == "edit_vertices":
            self.canvas.config(cursor="fleur")
            self.status_label.config(
                text="Drag vertices to reshape — click Edit Vertices again or Esc to exit")
            if self.selected_idx is not None:
                self._draw_vertex_handles(self.selected_idx)
        elif mode == "bridge":
            self.canvas.config(cursor="crosshair")
            self.status_label.config(
                text="Click start of bridge, then click end — bridges are used when Merge is clicked. Esc to cancel.")
        else:
            self.canvas.config(cursor="")

    def toggle_bridge_mode(self):
        if self.edit_mode == "bridge":
            self._set_edit_mode(None)
            self.status_label.config(text="Ready.")
        else:
            self._set_edit_mode("bridge")

    def _add_bridge_point(self, x, y):
        if self.bridge_start is None:
            self.bridge_start = (x, y)
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                    fill="#ff8c00", outline="white", width=1,
                                    tags="bridge_overlay")
            self.status_label.config(text="Bridge start set — now click the end point.")
        else:
            p1, p2 = self.bridge_start, (x, y)
            self.pending_bridges.append((p1, p2))
            self.bridge_start = None
            self.canvas.delete("draw_cursor")
            self._draw_bridge_overlays()
            self.btn_clear_bridges.config(state=tk.NORMAL)
            n = len(self.pending_bridges)
            self.status_label.config(
                text=f"{n} bridge(s) set. Click again to add more, or click Merge Rooms.")

    def _draw_bridge_overlays(self):
        self.canvas.delete("bridge_overlay")
        for (x1, y1), (x2, y2) in self.pending_bridges:
            self.canvas.create_line(x1, y1, x2, y2, fill="#ff8c00",
                                    width=3, dash=(8, 4), tags="bridge_overlay")
            self.canvas.create_oval(x1 - 5, y1 - 5, x1 + 5, y1 + 5,
                                    fill="#ff8c00", outline="white", tags="bridge_overlay")
            self.canvas.create_oval(x2 - 5, y2 - 5, x2 + 5, y2 + 5,
                                    fill="#ff8c00", outline="white", tags="bridge_overlay")

    def clear_bridges(self):
        self.pending_bridges = []
        self.bridge_start = None
        self.canvas.delete("bridge_overlay")
        self.canvas.delete("draw_cursor")
        self.btn_clear_bridges.config(state=tk.DISABLED)
        self.status_label.config(text="Bridges cleared.")

    def toggle_draw_mode(self):
        if self.edit_mode == "draw":
            self.cancel_draw()
        else:
            self._set_edit_mode("draw")

    def toggle_edit_vertices_mode(self):
        if self.edit_mode == "edit_vertices":
            self._set_edit_mode(None)
            self.status_label.config(text="Ready.")
        else:
            if self.selected_idx is None:
                self.status_label.config(text="Select a room first, then click Edit Vertices.")
                return
            self._set_edit_mode("edit_vertices")

    def _add_draw_point(self, x, y):
        self.draw_points.append((x, y))
        self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4,
                                fill="#0078d7", outline="white", width=1,
                                tags="draw_preview")
        if len(self.draw_points) >= 2:
            p = self.draw_points[-2]
            self.canvas.create_line(p[0], p[1], x, y,
                                    fill="#0078d7", width=2, tags="draw_preview")
        self.status_label.config(
            text=f"Drawing: {len(self.draw_points)} points — double-click to close, Esc to cancel")

    def finish_draw(self):
        self._push_history()
        pts = self.draw_points[:]
        # Double-click fires two Button-1 events; deduplicate the trailing duplicate
        while len(pts) >= 2 and pts[-1] == pts[-2]:
            pts.pop()
        if len(pts) < 3:
            self.cancel_draw()
            return
        cnt = np.array([[[int(x), int(y)]] for x, y in pts], dtype=np.int32)
        self.contours.append(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        self.room_bboxes.append((x, y, w, h))
        self.draw_points = []
        self._set_edit_mode(None)
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        new_idx = len(self.contours) - 1
        self._select_room(new_idx)
        self.status_label.config(text=f"Room added. {len(self.contours)} rooms total.")

    def cancel_draw(self):
        self.draw_points = []
        self.bridge_start = None
        self.canvas.delete("draw_preview")
        self.canvas.delete("draw_cursor")
        if self.edit_mode in ("draw", "edit_vertices", "bridge"):
            self._set_edit_mode(None)
        self.status_label.config(text="Ready.")

    def _draw_vertex_handles(self, idx):
        self.canvas.delete("vertex_handle")
        if idx is None or idx >= len(self.contours):
            return
        for x, y in self.contours[idx].reshape(-1, 2):
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                    fill="#0078d7", outline="white", width=1,
                                    tags="vertex_handle")

    def _find_nearest_vertex(self, x, y, threshold=8):
        if self.selected_idx is None:
            return None
        for i, (vx, vy) in enumerate(self.contours[self.selected_idx].reshape(-1, 2)):
            if abs(int(vx) - x) <= threshold and abs(int(vy) - y) <= threshold:
                return i
        return None

    def _update_edit_button_states(self):
        has_sel = self.selected_idx is not None
        has_any = has_sel or bool(self.multi_select)
        self.btn_delete.config(state=tk.NORMAL if has_any else tk.DISABLED)
        self.btn_merge.config(state=tk.NORMAL if len(self.multi_select) >= 2 else tk.DISABLED)
        self.btn_edit_verts.config(state=tk.NORMAL if has_sel else tk.NORMAL)  # always enabled
        self.btn_simplify.config(state=tk.NORMAL if has_sel else tk.DISABLED)
        self.btn_simplify_all.config(state=tk.NORMAL if self.contours else tk.DISABLED)

    def delete_room(self):
        self._push_history()
        targets = self.multi_select if self.multi_select else (
            {self.selected_idx} if self.selected_idx is not None else set()
        )
        if not targets:
            return
        new_contours, new_bboxes, new_data = [], [], {}
        new_i = 0
        for old_i, (cnt, bbox) in enumerate(zip(self.contours, self.room_bboxes)):
            if old_i not in targets:
                if old_i in self.room_data:
                    new_data[new_i] = self.room_data[old_i]
                new_contours.append(cnt)
                new_bboxes.append(bbox)
                new_i += 1
        self.contours = new_contours
        self.room_bboxes = new_bboxes
        self.room_data = new_data
        self.selected_idx = None
        self.multi_select.clear()
        self._set_edit_mode(None)
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        self._update_edit_button_states()
        self.status_label.config(text=f"{len(targets)} room(s) deleted. {len(self.contours)} remaining.")

    def merge_rooms(self):
        if len(self.multi_select) < 2:
            return
        self._push_history()
        indices = sorted(self.multi_select)
        # Build a union mask of all selected rooms
        if self.cv_image is not None:
            h, w = self.cv_image.shape[:2]
        else:
            all_pts = np.vstack([self.contours[i] for i in indices])
            h = int(all_pts[:, :, 1].max()) + 10
            w = int(all_pts[:, :, 0].max()) + 10
        mask = np.zeros((h, w), dtype=np.uint8)
        for i in indices:
            cv2.drawContours(mask, [self.contours[i]], -1, 255, cv2.FILLED)

        # Paint any user-drawn bridge lines onto the mask as thick strokes so
        # that gaps between disconnected rooms are explicitly filled.
        bridge_width = 14  # px — wide enough to survive the MORPH_CLOSE
        for (x1, y1), (x2, y2) in self.pending_bridges:
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, bridge_width)

        # Adaptively close gaps: compute the min distance between any two selected
        # room bounding boxes and use that as the close radius so disconnected rooms
        # that are merely separated by a wall gap still join up.
        rects = [cv2.boundingRect(self.contours[i]) for i in indices]
        min_gap = float("inf")
        for a in range(len(rects)):
            ax, ay, aw, ah = rects[a]
            for b in range(a + 1, len(rects)):
                bx, by, bw, bh = rects[b]
                gx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
                gy = max(0, max(ay, by) - min(ay + ah, by + bh))
                min_gap = min(min_gap, max(gx, gy))
        close_r = max(5, int(min_gap // 2) + 2)
        k = np.ones((close_r * 2 + 1, close_r * 2 + 1), np.uint8)
        closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        merged_cnts, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not merged_cnts:
            return

        # If the close joined everything into one contour, use that.
        # If rooms are still disconnected, fall back to the original (unfilled) mask
        # so we never lose a room — all result polygons are kept as separate entries.
        if len(merged_cnts) == 1:
            result_cnts = merged_cnts
            status_msg = "Rooms merged."
        else:
            orig_cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            result_cnts = orig_cnts if orig_cnts else merged_cnts
            status_msg = (f"Rooms are not adjacent — kept as {len(result_cnts)} "
                          f"separate room(s). Use Draw/Edit to connect them first.")

        surviving_data = self.room_data.get(indices[0], {}).copy()
        # Rebuild contour list without the original selected rooms
        idx_set = set(indices)
        new_contours, new_bboxes, new_data = [], [], {}
        new_i = 0
        for old_i, (cnt, bbox) in enumerate(zip(self.contours, self.room_bboxes)):
            if old_i not in idx_set:
                if old_i in self.room_data:
                    new_data[new_i] = self.room_data[old_i]
                new_contours.append(cnt)
                new_bboxes.append(bbox)
                new_i += 1
        # Append all result contours (1 if merged, or original N if disconnected)
        first_new_i = new_i
        for ri, rc in enumerate(result_cnts):
            new_contours.append(rc)
            new_bboxes.append(cv2.boundingRect(rc))
            if ri == 0 and surviving_data:
                new_data[new_i] = surviving_data
            new_i += 1

        self.contours = new_contours
        self.room_bboxes = new_bboxes
        self.room_data = new_data
        self.multi_select.clear()
        self.selected_idx = None
        self.clear_bridges()
        self._set_edit_mode(None)
        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        self._select_room(first_new_i)
        self.status_label.config(text=status_msg)

    def simplify_room(self):
        if self.selected_idx is None:
            return
        epsilon_ratio = self._parse_simplify_epsilon()
        if epsilon_ratio is None:
            return
        self._push_history()
        idx = self.selected_idx
        self.contours[idx] = self._simplify_contour(self.contours[idx], epsilon_ratio)
        self.room_bboxes[idx] = cv2.boundingRect(self.contours[idx])
        n = len(self.contours[idx])
        self._refresh_overlays()
        self._refresh_list()
        self.status_label.config(text=f"Room simplified to {n} vertices.")

    def simplify_all_rooms(self):
        if not self.contours:
            return
        epsilon_ratio = self._parse_simplify_epsilon()
        if epsilon_ratio is None:
            return
        self._push_history()
        for i in range(len(self.contours)):
            self.contours[i] = self._simplify_contour(self.contours[i], epsilon_ratio)
        self.room_bboxes = [cv2.boundingRect(c) for c in self.contours]
        self._refresh_overlays()
        self._refresh_list()
        self.status_label.config(text=f"All {len(self.contours)} rooms simplified.")

    def _parse_simplify_epsilon(self):
        """Parse the simplify % entry, show error and return None on bad input."""
        try:
            val = float(self.simplify_var.get())
            if not (0.0 < val <= 50.0):
                raise ValueError
            return val / 100.0
        except ValueError:
            messagebox.showerror("Invalid epsilon",
                                 "Simplify ε must be a number between 0 and 50 (percent of perimeter).")
            return None

    # ------------------------------------------------------- Auto-label --

    def auto_label_rooms(self):
        """Extract text from the PDF page and assign it as labels to rooms
        whose interior contains the text's bounding-box centre point."""
        if not self.contours or self.doc is None:
            return

        page = self.doc[self.current_page]
        # PDF points → pixels at 150 DPI  (1 pt = 1/72 in)
        scale = 150.0 / 72.0

        # "words" mode returns tuples:
        #   (x0, y0, x1, y1, "word", block_no, line_no, word_no)
        # Coordinates are in PDF user-space points (top-left origin in PyMuPDF).
        words = page.get_text("words")

        if not words:
            messagebox.showinfo("Auto-Label", "No text found on this page.")
            return

        # For each room, collect words whose centre (in pixel coords) falls inside.
        # Store as (block, line, word, text) so we can reconstruct reading order.
        room_words = {i: [] for i in range(len(self.contours))}
        for x0, y0, x1, y1, text, block_no, line_no, word_no in words:
            if len(text.strip()) < 1:
                continue
            cx_px = (x0 + x1) / 2.0 * scale
            cy_px = (y0 + y1) / 2.0 * scale
            pt = (float(cx_px), float(cy_px))
            for i, cnt in enumerate(self.contours):
                if cv2.pointPolygonTest(cnt, pt, False) >= 0:
                    room_words[i].append((block_no, line_no, word_no, text.strip()))
                    break  # assign to first matching room only

        labeled = 0
        for i, wlist in room_words.items():
            if not wlist:
                continue
            # Sort into reading order (block → line → word) then join
            wlist.sort(key=lambda w: (w[0], w[1], w[2]))
            combined = " ".join(w[3] for w in wlist)
            data = self.room_data.get(i, {}).copy()
            data["label"] = combined
            self.room_data[i] = data
            labeled += 1

        self._refresh_overlays()
        self._refresh_list()
        self._refresh_summary()
        if self.selected_idx is not None:
            self._populate_editor(self.selected_idx)
        if labeled == 0:
            self.status_label.config(
                text=f"{len(self.contours)} rooms detected. No text found inside rooms — labels skipped.")
        else:
            self.status_label.config(
                text=f"{len(self.contours)} rooms detected, {labeled} auto-labelled. Click a room to edit.")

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
