import base64
import io
import os
from datetime import datetime
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps, ImageFilter
from streamlit_cropper import st_cropper
from streamlit_drawable_canvas import st_canvas

# streamlit-drawable-canvas 0.9.3 uses streamlit.elements.image.image_to_url which was
# removed in Streamlit ≥1.31. Polyfill it with a base64 data URL so no media-manager
# API matching is required.
import streamlit.elements.image as _st_image_mod
if not hasattr(_st_image_mod, "image_to_url"):
    def _image_to_url(image, /, *_, **__):
        _buf = io.BytesIO()
        image.convert("RGB").save(_buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(_buf.getvalue()).decode()
    _st_image_mod.image_to_url = _image_to_url

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

try:
    import vtracer
    VTRACER_OK = True
except ImportError:
    VTRACER_OK = False

EXPORTS_DIR = os.path.join(os.path.dirname(__file__), "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)


def _build_filename(custom_name: str, suffix: str, ext: str) -> str:
    ts = datetime.now().strftime("%d-%m_%H_%M")
    base = custom_name.strip()
    return f"{base}_{suffix}_{ts}.{ext}" if base else f"{suffix}_{ts}.{ext}"


def save_to_exports(data: bytes, filename: str) -> str:
    path = os.path.join(EXPORTS_DIR, filename)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ── Helpers ───────────────────────────────────────────────────────────────────

def _checker(w: int, h: int, tile: int = 20) -> np.ndarray:
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    mask = ((xs // tile) + (ys // tile)) % 2 == 0
    return np.where(mask[:, :, None], [210, 210, 210, 255], [255, 255, 255, 255]).astype(np.uint8)


def composite_on_checker(img_rgba: Image.Image) -> Image.Image:
    arr = np.array(img_rgba).astype(np.float32)
    bg = _checker(img_rgba.width, img_rgba.height).astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3] * a + bg[:, :, :3] * (1.0 - a)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def apply_freeform_mask(raw_img: Image.Image, canvas_result, canvas_w: int, canvas_h: int) -> Image.Image | None:
    """Return a masked RGB image (outside selection = white), or None if no shape drawn."""
    if not canvas_result.json_data:
        return None
    objects = canvas_result.json_data.get("objects", [])
    if not objects:
        return None

    last = objects[-1]
    pts = []

    if last.get("type") == "polygon":
        # Polygon mode: fabric.Polygon stores absolute canvas coords in "points"
        for pt in last.get("points", []):
            pts.append((pt["x"], pt["y"]))
    else:
        # Freedraw mode: fabric.Path stores SVG path commands in "path"
        for cmd in last.get("path", []):
            if cmd[0] in ("M", "L"):
                pts.append((cmd[1], cmd[2]))
            elif cmd[0] == "Q":
                pts.append((cmd[3], cmd[4]))

    if len(pts) < 3:
        return None

    sx = raw_img.width / canvas_w
    sy = raw_img.height / canvas_h
    img_pts = [(int(x * sx), int(y * sy)) for x, y in pts]

    mask = Image.new("L", raw_img.size, 0)
    ImageDraw.Draw(mask).polygon(img_pts, fill=255)

    rgba = raw_img.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def freeform_canvas(raw_img: Image.Image, drawing_mode: str, key: str):
    MAX_W = 700
    scale = min(MAX_W / raw_img.width, 1.0)
    cw = int(raw_img.width * scale)
    ch = int(raw_img.height * scale)
    result = st_canvas(
        fill_color="rgba(37, 99, 235, 0.25)",
        stroke_width=2,
        stroke_color="#2563EB",
        background_image=raw_img,
        update_streamlit=True,
        height=ch,
        width=cw,
        drawing_mode=drawing_mode,
        key=key,
    )
    return result, cw, ch


# ── Image loading ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_image(file_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── B&W pipeline ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def process_bw(
    work_bytes: bytes,
    contrast: float,
    sharpen: bool,
    white_point: int,
    threshold: int,
    invert: bool,
    bg_tol: int,
) -> tuple[bytes, bytes]:
    img = Image.open(io.BytesIO(work_bytes)).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(contrast)
    if sharpen:
        img = img.filter(ImageFilter.SHARPEN)
    gray = img.convert("L")
    if white_point < 255:
        arr = np.array(gray, dtype=np.float32)
        gray = Image.fromarray(np.clip(arr * 255.0 / white_point, 0, 255).astype(np.uint8), "L")
    bw = gray.point(lambda px: 0 if px < threshold else 255)
    if invert:
        bw = ImageOps.invert(bw)

    rgba = bw.convert("RGBA")
    arr = np.array(rgba)
    arr[arr[:, :, 0] >= (255 - bg_tol)] = [255, 255, 255, 0]
    processed = Image.fromarray(arr, "RGBA")

    rgba_buf = io.BytesIO()
    processed.save(rgba_buf, format="PNG")
    bw_buf = io.BytesIO()
    bw.save(bw_buf, format="PNG")
    return rgba_buf.getvalue(), bw_buf.getvalue()


@st.cache_data(show_spinner=False)
def to_svg_bw(proc_bytes: bytes) -> str:
    bw = Image.open(io.BytesIO(proc_bytes)).convert("L")
    w, h = bw.size
    pixels = [(p, p, p, 255) for p in bw.getdata()]
    return vtracer.convert_pixels_to_svg(
        pixels, size=(w, h),
        colormode="binary", hierarchical="stacked", mode="spline",
        filter_speckle=4, corner_threshold=60, length_threshold=4.0,
        splice_threshold=45, path_precision=3,
    )


# ── Color pipeline ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def process_color(
    work_bytes: bytes,
    contrast: float,
    saturation: float,
    posterize_bits: int,
) -> bytes:
    img = Image.open(io.BytesIO(work_bytes)).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Color(img).enhance(saturation)
    if posterize_bits > 0:
        img = ImageOps.posterize(img, posterize_bits)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def to_svg_color(proc_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(proc_bytes)).convert("RGB")
    w, h = img.size
    pixels = [(r, g, b, 255) for r, g, b in img.getdata()]
    return vtracer.convert_pixels_to_svg(
        pixels, size=(w, h),
        colormode="color", hierarchical="stacked", mode="spline",
        filter_speckle=4, color_precision=6, layer_difference=16,
        corner_threshold=60, length_threshold=4.0,
        splice_threshold=45, path_precision=3,
    )


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Pic Editor for Canva",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("Picture Editor for Canva")

if not HEIC_OK:
    st.warning("pillow-heif not installed — HEIC/HEIF support disabled.")

# ── Upload ────────────────────────────────────────────────────────────────────

accepted = ["png", "jpg", "jpeg", "tif", "tiff"]
if HEIC_OK:
    accepted = ["heic", "heif"] + accepted

uploaded = st.file_uploader("Drop your image here or click to browse", type=accepted)

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

with st.spinner("Loading image…"):
    raw_bytes = load_image(uploaded.getvalue())

raw_img = Image.open(io.BytesIO(raw_bytes))
stem = uploaded.name.rsplit(".", 1)[0]

output_name = st.text_input(
    "Output file name",
    placeholder=stem,
    help="Leave blank to use the original filename. Date-time (DD-MM_HH_MM) is always appended.",
    key="output_name",
)

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_bw, tab_color, tab_crop = st.tabs(["B&W Lines", "Color Illustration", "Freeform Crop"])


# ── Tab: B&W Lines ────────────────────────────────────────────────────────────

with tab_bw:
    ctrl_col, prev_col = st.columns([1, 2])

    with ctrl_col:
        st.subheader("Settings")

        enable_crop_bw = st.checkbox("Crop first (rectangle)", key="crop_bw")
        st.divider()

        contrast_bw = st.slider("Contrast boost", 1.0, 6.0, 3.0, 0.1, key="con_bw",
                                help="Amplifies light/dark difference before thresholding")
        sharpen_bw = st.checkbox("Pre-sharpen edges", value=True, key="sh_bw")
        white_point_bw = st.slider("Shade removal", 128, 255, 220, key="wp_bw",
                                   help="Lower = more gray mid-tones crushed to white. 255 = off.")
        threshold_bw = st.slider("Threshold", 0, 255, 128, key="thr_bw",
                                 help="Pixels below this become black; above become transparent")
        invert_bw = st.checkbox("Invert (light lines on dark bg)", key="inv_bw")
        bg_tol_bw = st.slider("Background tolerance", 0, 60, 10, key="bgt_bw",
                              help="How close to white a pixel must be to become transparent")
        st.divider()

        dpi_bw = st.select_slider("PNG DPI", options=[150, 300, 600], value=300, key="dpi_bw")
        do_svg_bw = False
        if VTRACER_OK:
            do_svg_bw = st.checkbox("Also export SVG", value=True, key="svg_bw")

    with prev_col:
        work_img_bw = raw_img
        work_bytes_bw = raw_bytes

        if enable_crop_bw:
            st.caption("Drag the handles to select the area you want to keep.")
            work_img_bw = st_cropper(raw_img, realtime_update=True, box_color="#2563EB",
                                     aspect_ratio=None, key="cropper_bw")
            buf = io.BytesIO()
            work_img_bw.convert("RGB").save(buf, format="PNG")
            work_bytes_bw = buf.getvalue()

        with st.spinner("Processing…"):
            proc_bytes_bw, bw_bytes = process_bw(
                work_bytes_bw, contrast_bw, sharpen_bw, white_point_bw,
                threshold_bw, invert_bw, bg_tol_bw,
            )
        proc_img_bw = Image.open(io.BytesIO(proc_bytes_bw))

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Cropped" if enable_crop_bw else "Original")
            st.image(work_img_bw, use_container_width=True)
        with col_b:
            st.caption("Processed (transparency shown)")
            st.image(composite_on_checker(proc_img_bw), use_container_width=True)

        st.divider()

        png_buf = io.BytesIO()
        proc_img_bw.save(png_buf, format="PNG", dpi=(dpi_bw, dpi_bw))
        png_bytes_bw = png_buf.getvalue()

        if do_svg_bw:
            with st.spinner("Vectorizing…"):
                svg_bw = to_svg_bw(bw_bytes)
            svg_bytes_bw = svg_bw.encode() if isinstance(svg_bw, str) else svg_bw

        dl_cols = st.columns(2 if do_svg_bw else 1)
        with dl_cols[0]:
            st.download_button(
                f"Download PNG ({dpi_bw} DPI, transparent)",
                data=png_bytes_bw,
                file_name=_build_filename(output_name, "bw", "png"),
                mime="image/png",
                use_container_width=True,
                type="primary",
            )
            if st.button("Save PNG to project folder", key="save_png_bw", use_container_width=True):
                fname = _build_filename(output_name, "bw", "png")
                save_to_exports(png_bytes_bw, fname)
                st.success(f"Saved → exports/{fname}")
        if do_svg_bw:
            with dl_cols[1]:
                st.download_button(
                    "Download SVG",
                    data=svg_bytes_bw,
                    file_name=_build_filename(output_name, "bw", "svg"),
                    mime="image/svg+xml",
                    use_container_width=True,
                    type="primary",
                )
                if st.button("Save SVG to project folder", key="save_svg_bw", use_container_width=True):
                    fname = _build_filename(output_name, "bw", "svg")
                    save_to_exports(svg_bytes_bw, fname)
                    st.success(f"Saved → exports/{fname}")


# ── Tab: Color Illustration ───────────────────────────────────────────────────

with tab_color:
    ctrl_col, prev_col = st.columns([1, 2])

    with ctrl_col:
        st.subheader("Settings")

        enable_crop_col = st.checkbox("Crop first (rectangle)", key="crop_col")
        st.divider()

        contrast_col = st.slider("Contrast boost", 1.0, 4.0, 1.5, 0.1, key="con_col")
        saturation_col = st.slider("Saturation boost", 0.5, 4.0, 1.8, 0.1, key="sat_col",
                                   help="Makes colors more vivid")
        do_posterize = st.checkbox("Flatten colors (poster effect)", key="post_col",
                                   help="Reduces gradients to flat color areas")
        posterize_bits = 0
        if do_posterize:
            posterize_bits = st.slider("Color levels (bits)", 2, 5, 3, key="pbits_col",
                                       help="2 = 4 tones, 3 = 8, 4 = 16, 5 = 32")
        st.divider()

        dpi_col = st.select_slider("PNG DPI", options=[150, 300, 600], value=300, key="dpi_col")
        do_svg_col = False
        if VTRACER_OK:
            do_svg_col = st.checkbox("Also export SVG", value=True, key="svg_col")

    with prev_col:
        work_img_col = raw_img
        work_bytes_col = raw_bytes

        if enable_crop_col:
            st.caption("Drag the handles to select the area you want to keep.")
            work_img_col = st_cropper(raw_img, realtime_update=True, box_color="#2563EB",
                                      aspect_ratio=None, key="cropper_col")
            buf = io.BytesIO()
            work_img_col.convert("RGB").save(buf, format="PNG")
            work_bytes_col = buf.getvalue()

        with st.spinner("Processing…"):
            proc_bytes_col = process_color(work_bytes_col, contrast_col, saturation_col, posterize_bits)
        proc_img_col = Image.open(io.BytesIO(proc_bytes_col))

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Cropped" if enable_crop_col else "Original")
            st.image(work_img_col, use_container_width=True)
        with col_b:
            st.caption("Processed")
            st.image(proc_img_col, use_container_width=True)

        st.divider()

        png_buf = io.BytesIO()
        proc_img_col.save(png_buf, format="PNG", dpi=(dpi_col, dpi_col))
        png_bytes_col = png_buf.getvalue()

        if do_svg_col:
            with st.spinner("Vectorizing…"):
                svg_col = to_svg_color(proc_bytes_col)
            svg_bytes_col = svg_col.encode() if isinstance(svg_col, str) else svg_col

        dl_cols = st.columns(2 if do_svg_col else 1)
        with dl_cols[0]:
            st.download_button(
                f"Download PNG ({dpi_col} DPI)",
                data=png_bytes_col,
                file_name=_build_filename(output_name, "color", "png"),
                mime="image/png",
                use_container_width=True,
                type="primary",
            )
            if st.button("Save PNG to project folder", key="save_png_col", use_container_width=True):
                fname = _build_filename(output_name, "color", "png")
                save_to_exports(png_bytes_col, fname)
                st.success(f"Saved → exports/{fname}")
        if do_svg_col:
            with dl_cols[1]:
                st.download_button(
                    "Download SVG",
                    data=svg_bytes_col,
                    file_name=_build_filename(output_name, "color", "svg"),
                    mime="image/svg+xml",
                    use_container_width=True,
                    type="primary",
                )
                if st.button("Save SVG to project folder", key="save_svg_col", use_container_width=True):
                    fname = _build_filename(output_name, "color", "svg")
                    save_to_exports(svg_bytes_col, fname)
                    st.success(f"Saved → exports/{fname}")


# ── Tab: Freeform Crop ────────────────────────────────────────────────────────

with tab_crop:
    draw_mode = st.radio(
        "Drawing tool",
        ["Freeform polygon", "Freehand (lasso)"],
        horizontal=True,
        key="draw_mode",
    )

    if draw_mode == "Freeform polygon":
        st.caption("Click to add points. **Double-click** to close the shape.")
        mode_key = "polygon"
    else:
        st.caption("Draw freely around the area you want to keep — the shape closes automatically.")
        mode_key = "freedraw"

    canvas_result, cw, ch = freeform_canvas(raw_img, mode_key, key="crop_canvas")

    masked = apply_freeform_mask(raw_img, canvas_result, cw, ch)

    if masked is not None:
        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Original")
            st.image(raw_img, use_container_width=True)
        with col_b:
            st.caption("Cropped result (transparency shown)")
            st.image(composite_on_checker(masked), use_container_width=True)

        st.divider()
        dpi_crop = st.select_slider("PNG DPI", options=[150, 300, 600], value=300, key="dpi_crop")

        out_buf = io.BytesIO()
        masked.save(out_buf, format="PNG", dpi=(dpi_crop, dpi_crop))
        png_bytes_crop = out_buf.getvalue()

        st.download_button(
            f"Download cropped PNG ({dpi_crop} DPI)",
            data=png_bytes_crop,
            file_name=_build_filename(output_name, "cropped", "png"),
            mime="image/png",
            use_container_width=True,
            type="primary",
        )
        if st.button("Save PNG to project folder", key="save_png_crop", use_container_width=True):
            fname = _build_filename(output_name, "cropped", "png")
            save_to_exports(png_bytes_crop, fname)
            st.success(f"Saved → exports/{fname}")
    else:
        st.info("Draw a shape above to see the cropped result here.")
