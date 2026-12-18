from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_JET_LEVELS = 240
_GRAY_OFFSET = 240
_GRAY_LEVELS = 16
_PALETTE_CACHE: tuple[np.ndarray, bytes] | None = None


@dataclass(frozen=True)
class _PanelLayout:
    """单个子图热力图区域与对应 Colorbar 刻度区域的像素几何。"""

    x0: int
    y0: int
    bw: int
    bh: int
    cb_x1: float
    cb_y0: float
    cb_y1: float
    cb_label_x0: int
    cb_label_x1: int
    cb_label_y0: int
    cb_label_y1: int


def pooled_axis(values: np.ndarray, output_bins: int) -> np.ndarray:
    """生成长度为 output_bins 的显示坐标：整除时分组求均值，否则端点线性插值近似。"""
    if len(values) % output_bins != 0:
        return np.linspace(values[0], values[-1], output_bins)
    return values.reshape(output_bins, -1).mean(axis=1)


def stft_plot_axes(
    *,
    sample_rate: float,
    n_fft: int,
    hop_length: int,
    source_time_bins: int,
    output_freq_bins: int,
    output_time_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """生成池化 STFT 的 Hz 频率轴与秒时间轴。"""
    source_freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / sample_rate))
    source_times = np.arange(source_time_bins, dtype=np.float64) * hop_length / sample_rate
    return pooled_axis(source_freqs, output_freq_bins), pooled_axis(source_times, output_time_bins)


def import_pyplot(show: bool):
    """按显示需求延迟导入 pyplot；show=False 时切换无界面 Agg 后端。"""
    if not show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _uniform_axis_bounds(axis: np.ndarray) -> tuple[float, float]:
    """计算均匀中心坐标轴的外边界，使 imshow 像素中心与 pcolormesh 对齐。"""
    start = float(axis[0])
    end = float(axis[-1])
    if len(axis) <= 1:
        return start - 0.5, end + 0.5
    half_step = (end - start) / (2 * (len(axis) - 1))
    return start - half_step, end + half_step


def _get_jet_gray_palette(plt) -> tuple[np.ndarray, bytes]:
    """构建 256 色调色板：0..239 为 jet 均匀采样，240..255 为 16 级均匀灰阶。"""
    global _PALETTE_CACHE
    if _PALETTE_CACHE is None:
        cmap = plt.get_cmap("jet")
        jet_rgba = cmap(np.linspace(0.0, 1.0, _JET_LEVELS))
        jet_rgb = np.rint(np.clip(jet_rgba[:, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        gray_levels = np.rint(np.linspace(0.0, 255.0, _GRAY_LEVELS)).astype(np.uint8)
        gray_rgb = np.repeat(gray_levels[:, None], 3, axis=1)
        palette_bytes = np.vstack([jet_rgb, gray_rgb]).tobytes()
        _PALETTE_CACHE = (jet_rgb, palette_bytes)
    return _PALETTE_CACHE


def _get_dejavu_font_path() -> Path:
    """获取 Matplotlib 内置 DejaVuSans.ttf 路径。"""
    import matplotlib

    return Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


def _pil_text_anchor(ha: str, va: str) -> str:
    """将 Matplotlib 文字对齐方式映射为 PIL anchor 字符串。"""
    h_map = {"left": "l", "center": "m", "right": "r"}
    v_map = {
        "top": "a",
        "center": "m",
        "center_baseline": "m",
        "baseline": "s",
        "bottom": "d",
    }
    return h_map.get(ha, "m") + v_map.get(va, "s")


def _quantize_rgb_to_palette(rgb: np.ndarray, jet_rgb: np.ndarray) -> np.ndarray:
    """将静态底图 RGB 量化为 uint8 调色板索引：灰阶进 240..255，彩色按最近 RGB 进 0..239。"""
    h, w, _ = rgb.shape
    out = np.empty((h, w), dtype=np.uint8)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray_mask = (r == g) & (g == b)
    out[gray_mask] = (_GRAY_OFFSET + (r[gray_mask].astype(np.uint16) * 15 + 127) // 255).astype(np.uint8)

    color_mask = ~gray_mask
    if np.any(color_mask):
        # 仅 Colorbar 渐变条含彩色像素，按唯一 RGB 去重再求最近邻以缩短一次性初始化耗时。
        color_pixels = rgb[color_mask]
        unique_rgb, inverse = np.unique(color_pixels, axis=0, return_inverse=True)
        diff = unique_rgb[:, None, :].astype(np.int32) - jet_rgb[None, :, :].astype(np.int32)
        nearest_idx = np.argmin(np.sum(diff * diff, axis=2), axis=1).astype(np.uint8)
        out[color_mask] = nearest_idx[inverse.ravel()]
    return out


def _inner_axes_box(
    base_rgb: np.ndarray,
    bbox,
    img_h: int,
    img_w: int,
) -> tuple[int, int, int, int]:
    """计算子图四周边框内侧的精确热力图像素区 (x0, y0, bw, bh)，确保不覆盖黑色 spine。"""
    raw_x0 = int(np.floor(bbox.x0))
    raw_x1 = int(np.ceil(bbox.x1))
    raw_y0 = int(np.floor(img_h - bbox.y1))
    raw_y1 = int(np.ceil(img_h - bbox.y0))

    # 沿子图中心行/列在边框附近探测暗色 spine，既保护边框又避免热力图与边框间残留白缝。
    mid_y = max(0, min(img_h - 1, (raw_y0 + raw_y1) // 2))
    mid_x = max(0, min(img_w - 1, (raw_x0 + raw_x1) // 2))
    lum_row = base_rgb[mid_y, :, 0]
    lum_col = base_rgb[:, mid_x, 0]

    x0 = int(np.ceil(bbox.x0)) + 1
    for x in range(min(mid_x, raw_x0 + 4), max(0, raw_x0 - 2) - 1, -1):
        if lum_row[x] < 128:
            x0 = x + 1
            break

    x1 = int(np.floor(bbox.x1)) - 1
    for x in range(max(mid_x, raw_x1 - 4), min(img_w - 1, raw_x1 + 2) + 1):
        if lum_row[x] < 128:
            x1 = x
            break

    y0 = int(np.ceil(img_h - bbox.y1)) + 1
    for y in range(min(mid_y, raw_y0 + 4), max(0, raw_y0 - 2) - 1, -1):
        if lum_col[y] < 128:
            y0 = y + 1
            break

    y1 = int(np.floor(img_h - bbox.y0)) - 1
    for y in range(max(mid_y, raw_y1 - 4), min(img_h - 1, raw_y1 + 2) + 1):
        if lum_col[y] < 128:
            y1 = y
            break

    x0 = max(0, min(img_w - 1, x0))
    x1 = max(x0 + 1, min(img_w, x1))
    y0 = max(0, min(img_h - 1, y0))
    y1 = max(y0 + 1, min(img_h, y1))
    return x0, y0, x1 - x0, y1 - y0


def _composite_gray_strip(frame: np.ndarray, strip: Image.Image, x0: int, y0: int) -> None:
    """将白底抗锯齿灰度条量化到 240..255 并按非白掩码合成到目标帧。"""
    gray = np.asarray(strip, dtype=np.uint16)
    mask = gray < 255
    if not np.any(mask):
        return
    h, w = gray.shape
    roi = frame[y0 : y0 + h, x0 : x0 + w]
    roi[mask] = (_GRAY_OFFSET + (gray[mask] * 15 + 127) // 255).astype(np.uint8)


def _strip_neg_zero(text: str) -> str:
    """消除刻度文本中的 -0 / -0.0 负零显示。"""
    if text.startswith("-"):
        try:
            if float(text) == 0.0:
                return text[1:]
        except ValueError:
            pass
    return text


def _format_colorbar_ticks(
    ticks: list[float],
    span: float,
    font: ImageFont.FreeTypeFont,
    max_width_px: int,
) -> list[str]:
    """简洁格式化 Colorbar 刻度，消除负零与浮点噪声并控制宽度避免与轴标签重叠。"""
    if not ticks:
        return []
    # 按最小刻度间距约束舍入误差，避免大偏移、小跨度时不同刻度显示相同。
    step = min((b - a for a, b in zip(ticks, ticks[1:]) if b > a), default=span)
    tol = step * 1e-8
    cleaned = [0.0 if abs(v) <= tol else float(v) for v in ticks]

    def accurate(labels: list[str]) -> bool:
        return all(abs(float(s) - v) <= tol for s, v in zip(labels, cleaned))

    def width(labels: list[str]) -> int:
        return max(font.getbbox(s, anchor="lm")[2] for s in labels)

    fixed = None
    if max(abs(v) for v in cleaned) < 1e5 and span >= 1e-3:
        for d in range(10):
            labels = [_strip_neg_zero(f"{v:.{d}f}") for v in cleaned]
            if accurate(labels):
                if width(labels) <= max_width_px:
                    return labels
                fixed = labels
                break

    # 去除尾随零、指数正号和前导零。17 位有效数字足以回读 float64。
    for d in range(17):
        labels = []
        for v in cleaned:
            mantissa, exponent = f"{v:.{d}e}".split("e")
            if "." in mantissa:
                mantissa = mantissa.rstrip("0").rstrip(".")
            labels.append(f"{mantissa}e{int(exponent)}" if int(exponent) else mantissa)
        if accurate(labels):
            break
    # 两种格式均超宽时由绘制端扩展刻度区域，不能牺牲精度。
    return fixed if fixed and width(fixed) <= width(labels) else labels


def _map_to_jet_indices(
    data: np.ndarray,
    fixed_vmin: float | None,
    fixed_vmax: float | None,
) -> tuple[np.ndarray, float, float]:
    """将 float32 特征矩阵安全映射为 uint8 [0, 239] 调色板索引，并返回生效的 (vmin, vmax)。"""
    if data.size == 0:
        vmin = 0.0 if fixed_vmin is None else float(fixed_vmin)
        vmax = 1.0 if fixed_vmax is None else float(fixed_vmax)
        return np.empty(data.shape, dtype=np.uint8), vmin, vmax

    raw_min = float(data.min())
    raw_max = float(data.max())
    all_finite = np.isfinite(raw_min) and np.isfinite(raw_max)
    if all_finite:
        vmin = raw_min if fixed_vmin is None else float(fixed_vmin)
        vmax = raw_max if fixed_vmax is None else float(fixed_vmax)
        has_finite = True
    else:
        finite_mask = np.isfinite(data)
        has_finite = bool(np.any(finite_mask))
        if has_finite:
            finite_vals = data[finite_mask]
            vmin = float(finite_vals.min()) if fixed_vmin is None else float(fixed_vmin)
            vmax = float(finite_vals.max()) if fixed_vmax is None else float(fixed_vmax)
        else:
            vmin = 0.0 if fixed_vmin is None else float(fixed_vmin)
            vmax = 1.0 if fixed_vmax is None else float(fixed_vmax)

    if not has_finite:
        return np.zeros(data.shape, dtype=np.uint8), vmin, vmax
    span = vmax - vmin
    if not np.isfinite(span) or span <= 0.0:
        fill = _JET_LEVELS // 2 if span == 0.0 else 0
        return np.full(data.shape, fill, dtype=np.uint8), vmin, vmax

    max_idx = float(_JET_LEVELS - 1)
    scale = max_idx / span
    if np.isfinite(np.float32(scale)) and np.isfinite(np.float32(vmin)):
        scaled = (data - np.float32(vmin)) * np.float32(scale)
    else:
        scaled = (data.astype(np.float64) - vmin) * scale
    if not all_finite:
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=max_idx, neginf=0.0)
    idx = np.rint(np.clip(scaled, 0.0, max_idx)).astype(np.uint8)
    return idx, vmin, vmax


def quantize_stft_review_indices(stft: np.ndarray) -> np.ndarray:
    """将单张 2D STFT 量化为盲审单图与簇拼图共用的 uint8 调色板索引（时间向上、频率向右）。"""
    idx, _, _ = _map_to_jet_indices(np.asarray(stft.T[::-1], dtype=np.float32), -3.0, 3.0)
    return idx


class _ReusableFigurePlotter:
    """复用单个 Matplotlib Figure 批量保存 PNG 的公共生命周期基类。"""

    def __init__(self, *, dpi: int = 150) -> None:
        self._plt = import_pyplot(False)
        self._dpi = dpi
        self._created_dirs: set[Path] = set()
        self._dir_lock = threading.Lock()
        self._closed = False
        self._fig = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is already closed")

    def _ensure_parent_dir(self, save_path: str | Path) -> None:
        parent = Path(save_path).parent
        if parent in self._created_dirs:
            return
        with self._dir_lock:
            if parent not in self._created_dirs:
                parent.mkdir(parents=True, exist_ok=True)
                self._created_dirs.add(parent)

    def _save_figure(self, save_path: str | Path) -> None:
        self._ensure_parent_dir(save_path)
        # compress_level=1 为无损快速 PNG 压缩，显著降低批量写盘编码耗时。
        self._fig.savefig(save_path, dpi=self._dpi, pil_kwargs={"compress_level": 1})

    def close(self) -> None:
        """关闭复用的 Figure，释放绘图资源。"""
        if not self._closed:
            if self._fig is not None:
                self._plt.close(self._fig)
                self._fig = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class _FeatureImagePlotter(_ReusableFigurePlotter):
    """一次性生成静态底图并通过 PIL 逐帧合成 8-bit 调色板 PNG 的特征图绘图器。"""

    def __init__(
        self,
        *,
        figsize: tuple[float, float],
        extent: list[float] | None = None,
        xlabel: str,
        ylabel: str,
        colorbar_label: str,
        dpi: int = 150,
        dual: bool = False,
        transpose: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        margins: tuple[float, float, float, float] = (0.07, 0.96, 0.92, 0.12),
    ) -> None:
        super().__init__(dpi=dpi)
        self._transpose = transpose
        self._vmin = vmin
        self._vmax = vmax
        self._fixed_scale = vmin is not None and vmax is not None
        self._num_channels = 2 if dual else 1

        jet_rgb, self._palette_bytes = _get_jet_gray_palette(self._plt)

        left, right, top, bottom = margins
        rows = self._num_channels
        size = (figsize[0], figsize[1] * rows)
        fig, axes = self._plt.subplots(rows, 1, figsize=size, dpi=dpi, squeeze=False, sharex=dual)
        try:
            fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom / rows)

            # 非固定色阶使用代表性占位范围定位 Colorbar 轴标签，避免后续动态刻度与之重叠。
            if self._fixed_scale:
                init_vmin, init_vmax = float(vmin), float(vmax)
            elif vmin is not None:
                init_vmin, init_vmax = float(vmin), float(vmin) + 20.0
            elif vmax is not None:
                init_vmin, init_vmax = float(vmax) - 20.0, float(vmax)
            else:
                init_vmin, init_vmax = -10.0, 10.0

            images = []
            colorbars = []
            for channel, ax in enumerate(axes[:, 0]):
                image = ax.imshow(
                    np.zeros((2, 2), dtype=np.float32),
                    origin="lower", aspect="auto", extent=extent, cmap="jet",
                    vmin=init_vmin, vmax=init_vmax,
                )
                images.append(image)
                if dual:
                    ax.set_title(f"RF{channel}", fontsize=12)
                if channel == rows - 1:
                    ax.set_xlabel(xlabel, fontsize=10)
                ax.set_ylabel(ylabel, fontsize=10)
                colorbar = fig.colorbar(image, ax=ax, shrink=0.92, pad=0.02)
                colorbar.set_label(colorbar_label, fontsize=9)
                colorbars.append(colorbar)
            title_artist = fig.suptitle("Sample", fontsize=14) if dual else axes[0, 0].set_title("Sample", fontsize=12)

            # 第一遍 draw 获取精确像素布局、主标题锚点及 Colorbar 轴标签位置。
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            img_h, img_w = np.asarray(fig.canvas.buffer_rgba()).shape[:2]

            tx, ty = title_artist.get_transform().transform(title_artist.get_position())
            self._title_anchor_xy = (float(tx), float(img_h - ty))
            self._title_anchor = _pil_text_anchor(title_artist.get_ha(), title_artist.get_va())
            title_fontsize_pt = float(title_artist.get_fontsize())

            tick_fontsize_pt = 10.0
            if not self._fixed_scale:
                for cb in colorbars:
                    label_artist = cb.ax.yaxis.label
                    # 锁定 Colorbar 轴标签位置，避免隐藏刻度文字后第二遍 draw 时标签左移。
                    lx, ly = label_artist.get_transform().transform(label_artist.get_position())
                    ax_lx, ax_ly = cb.ax.transAxes.inverted().transform((lx, ly))
                    cb.ax.yaxis.set_label_coords(ax_lx, ax_ly, transform=cb.ax.transAxes)
                    major_ticks = cb.ax.yaxis.get_major_ticks()
                    if major_ticks:
                        tick_fontsize_pt = float(major_ticks[0].label2.get_fontsize())

            # 隐藏动态元素生成静态底图；保留 cb.ax.yaxis 及其 label 可见。
            for image in images:
                image.set_visible(False)
            title_artist.set_visible(False)
            if not self._fixed_scale:
                for cb in colorbars:
                    for tick in (*cb.ax.yaxis.get_major_ticks(), *cb.ax.yaxis.get_minor_ticks()):
                        tick.tick1line.set_visible(False)
                        tick.tick2line.set_visible(False)
                        tick.label1.set_visible(False)
                        tick.label2.set_visible(False)
                    cb.ax.tick_params(axis="y", which="both", length=0, labelleft=False, labelright=False)
                    cb.ax.yaxis.get_offset_text().set_visible(False)

            fig.canvas.draw()
            base_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

            self._panels: list[_PanelLayout] = []
            for ax, cb in zip(axes[:, 0], colorbars):
                x0, y0, bw, bh = _inner_axes_box(base_rgb, ax.bbox, img_h, img_w)
                cb_bbox = cb.ax.bbox
                label_bbox = cb.ax.yaxis.label.get_window_extent(renderer)
                self._panels.append(
                    _PanelLayout(
                        x0=x0,
                        y0=y0,
                        bw=bw,
                        bh=bh,
                        cb_x1=float(cb_bbox.x1),
                        cb_y0=float(img_h - cb_bbox.y1),
                        cb_y1=float(img_h - cb_bbox.y0),
                        cb_label_x0=int(np.floor(label_bbox.x0)),
                        cb_label_x1=min(img_w, int(np.ceil(label_bbox.x1)) + 2),
                        cb_label_y0=max(0, int(np.floor(img_h - label_bbox.y1)) - 2),
                        cb_label_y1=min(img_h, int(np.ceil(img_h - label_bbox.y0)) + 2),
                    )
                )
        finally:
            self._plt.close(fig)

        self._img_h = img_h
        self._img_w = img_w
        self._base_idx: np.ndarray | None = _quantize_rgb_to_palette(base_rgb, jet_rgb)

        self._font_path = str(_get_dejavu_font_path())
        self._title_font_px = max(1, int(round(title_fontsize_pt * dpi / 72.0)))
        self._title_font = ImageFont.truetype(self._font_path, size=self._title_font_px)
        self._thread_local = threading.local()
        if not self._fixed_scale:
            from matplotlib.ticker import MaxNLocator

            self._tick_locator = MaxNLocator(nbins="auto", steps=[1, 2, 2.5, 5, 10])
            self._tick_font_px = max(1, int(round(tick_fontsize_pt * dpi / 72.0)))
            self._tick_font = ImageFont.truetype(self._font_path, size=self._tick_font_px)
            self._tick_len_px = max(2, int(round(float(self._plt.rcParams["ytick.major.size"]) * dpi / 72.0)))
            self._tick_pad_px = max(2, int(round(float(self._plt.rcParams["ytick.major.pad"]) * dpi / 72.0)))
            self._tick_lw_px = max(1, int(float(self._plt.rcParams["ytick.major.width"]) * dpi / 72.0))
        else:
            self._tick_locator = None
            self._tick_font_px = 0
            self._tick_font = None
            self._tick_len_px = 0
            self._tick_pad_px = 0
            self._tick_lw_px = 1

    def _get_title_font(self) -> ImageFont.FreeTypeFont:
        """为多线程渲染隔离 FreeTypeFont 实例，避免底层 FT_Face 并发竞态。"""
        font = getattr(self._thread_local, "title_font", None)
        if font is None:
            font = ImageFont.truetype(self._font_path, size=self._title_font_px)
            self._thread_local.title_font = font
        return font

    def _get_tick_font(self) -> ImageFont.FreeTypeFont | None:
        if self._tick_font_px <= 0:
            return None
        font = getattr(self._thread_local, "tick_font", None)
        if font is None:
            font = ImageFont.truetype(self._font_path, size=self._tick_font_px)
            self._thread_local.tick_font = font
        return font

    def _draw_title(self, frame: np.ndarray, title: str) -> None:
        if not title:
            return
        title_font = self._get_title_font()
        ax, ay = self._title_anchor_xy
        if "\n" not in title:
            bx0, by0, bx1, by1 = title_font.getbbox(title, anchor=self._title_anchor)
            x0 = max(0, int(np.floor(ax + bx0)) - 2)
            y0 = max(0, int(np.floor(ay + by0)) - 2)
            x1 = min(self._img_w, int(np.ceil(ax + bx1)) + 2)
            y1 = min(self._img_h, int(np.ceil(ay + by1)) + 2)
            if x1 <= x0 or y1 <= y0:
                return
            strip = Image.new("L", (x1 - x0, y1 - y0), 255)
            ImageDraw.Draw(strip).text(
                (ax - x0, ay - y0), title, fill=0, font=title_font, anchor=self._title_anchor,
            )
        else:
            # 多行标题回退到 multiline_text，避免 PIL anchor 参数报错。
            probe = ImageDraw.Draw(Image.new("L", (1, 1), 255))
            bx0, by0, bx1, by1 = probe.multiline_textbbox((0, 0), title, font=title_font, align="center")
            tw, th = bx1 - bx0, by1 - by0
            tx = ax - tw / 2.0
            ty = ay if self._title_anchor[1] == "a" else ay - th
            x0 = max(0, int(np.floor(tx + bx0)) - 2)
            y0 = max(0, int(np.floor(ty + by0)) - 2)
            x1 = min(self._img_w, int(np.ceil(tx + bx1)) + 2)
            y1 = min(self._img_h, int(np.ceil(ty + by1)) + 2)
            if x1 <= x0 or y1 <= y0:
                return
            strip = Image.new("L", (x1 - x0, y1 - y0), 255)
            ImageDraw.Draw(strip).multiline_text(
                (tx - x0, ty - y0), title, fill=0, font=title_font, align="center",
            )
        _composite_gray_strip(frame, strip, x0, y0)

    def _draw_colorbar_ticks(self, frame: np.ndarray, panel: _PanelLayout, vmin: float, vmax: float) -> None:
        font = self._get_tick_font()
        if self._tick_locator is None or font is None:
            return
        if not (np.isfinite(vmin) and np.isfinite(vmax)):
            cb_vmin, cb_vmax = 0.0, 1.0
        elif vmax == vmin:
            pad = abs(vmin) * 0.1 if vmin != 0.0 else 0.1
            cb_vmin, cb_vmax = vmin - pad, vmax + pad
        elif vmax < vmin:
            cb_vmin, cb_vmax = vmax, vmin
        else:
            cb_vmin, cb_vmax = vmin, vmax

        span = cb_vmax - cb_vmin
        if span <= 0.0:
            return

        eps = span * 1e-9
        raw_ticks = self._tick_locator.tick_values(cb_vmin, cb_vmax)
        ticks = [float(t) for t in raw_ticks if cb_vmin - eps <= t <= cb_vmax + eps]
        if not ticks:
            return

        strip_x0 = max(0, int(round(panel.cb_x1)))
        # 右边界严禁越过 Colorbar 轴标签左边缘，防止擦除或覆盖轴标签。
        strip_x1 = min(self._img_w, panel.cb_label_x0 - 2)
        text_rel_x = self._tick_len_px + self._tick_pad_px
        if strip_x1 <= strip_x0 + self._tick_len_px + 2:
            return

        v_pad = self._tick_font_px + 4
        strip_y0 = max(0, int(np.floor(panel.cb_y0)) - v_pad)
        strip_y1 = min(self._img_h, int(np.ceil(panel.cb_y1)) + v_pad)
        if strip_y1 <= strip_y0:
            return

        avail_text_w = strip_x1 - (strip_x0 + text_rel_x)
        tick_labels = _format_colorbar_ticks(ticks, span, font, avail_text_w)
        max_shift = max(0, self._img_w - panel.cb_label_x1 - 2)
        while True:
            required = max(font.getbbox(s, anchor="lm")[2] for s in tick_labels)
            shift = max(0, required - avail_text_w)
            if shift <= max_shift:
                break
            if font.size <= 1:
                return
            font = font.font_variant(size=font.size - 1)

        if shift:
            # 仅平移本帧当前面板的轴标题，始终从静态底图取原始像素，避免重叠和残影。
            shift = min(max_shift, shift + self._tick_pad_px)
            y = slice(panel.cb_label_y0, panel.cb_label_y1)
            left, right = panel.cb_label_x0, panel.cb_label_x1
            frame[y, left:right] = 255
            frame[y, left + shift : right + shift] = self._base_idx[y, left:right]
            strip_x1 += shift

        strip = Image.new("L", (strip_x1 - strip_x0, strip_y1 - strip_y0), 255)
        draw = ImageDraw.Draw(strip)
        cb_h = panel.cb_y1 - panel.cb_y0
        for val, label in zip(ticks, tick_labels):
            frac = min(1.0, max(0.0, (val - cb_vmin) / span))
            rel_y = (panel.cb_y1 - frac * cb_h) - strip_y0
            tick_y = int(round(rel_y))
            draw.line([(0, tick_y), (self._tick_len_px, tick_y)], fill=0, width=self._tick_lw_px)
            draw.text((text_rel_x, rel_y), label, fill=0, font=font, anchor="lm")
        _composite_gray_strip(frame, strip, strip_x0, strip_y0)

    def save(
        self,
        sample: np.ndarray,
        save_path: str | Path,
        *,
        title: str,
    ) -> None:
        """合成特征热力图、动态刻度与标题后保存 8-bit 调色板 PNG；异常向调用方传播。"""
        self._ensure_open()

        channels = sample[None] if sample.ndim == 2 else sample
        if channels.ndim != 3 or channels.shape[0] != self._num_channels:
            raise ValueError(f"Expected {self._num_channels} feature maps, got {sample.shape}")

        frame = self._base_idx.copy()
        for panel, raw in zip(self._panels, channels):
            arr = raw.T if self._transpose else raw
            # origin="lower" 对应第 0 行在底部，垂直翻转以匹配图像自顶向下的行序。
            data = np.asarray(arr[::-1], dtype=np.float32)
            idx, vmin, vmax = _map_to_jet_indices(data, self._vmin, self._vmax)
            resized = Image.fromarray(idx, mode="L").resize(
                (panel.bw, panel.bh), Image.Resampling.BILINEAR,
            )
            frame[panel.y0 : panel.y0 + panel.bh, panel.x0 : panel.x0 + panel.bw] = np.asarray(
                resized, dtype=np.uint8,
            )
            if not self._fixed_scale:
                self._draw_colorbar_ticks(frame, panel, vmin, vmax)

        self._draw_title(frame, title)
        self._ensure_parent_dir(save_path)
        im = Image.fromarray(frame, mode="P")
        im.putpalette(self._palette_bytes)
        im.save(save_path, format="PNG", compress_level=1)

    def save_indices(
        self,
        idx: np.ndarray,
        save_path: str | Path,
        *,
        title: str,
    ) -> None:
        """直接使用预量化的 uint8 调色板索引合成单通道固定色阶审核 PNG（线程安全）。"""
        self._ensure_open()
        if self._num_channels != 1 or not self._fixed_scale:
            raise RuntimeError("save_indices only supports single-channel fixed-scale plotters")
        frame = self._base_idx.copy()
        panel = self._panels[0]
        resized = Image.fromarray(idx, mode="L").resize(
            (panel.bw, panel.bh), Image.Resampling.BILINEAR,
        )
        frame[panel.y0 : panel.y0 + panel.bh, panel.x0 : panel.x0 + panel.bw] = np.asarray(
            resized, dtype=np.uint8,
        )
        self._draw_title(frame, title)
        self._ensure_parent_dir(save_path)
        im = Image.fromarray(frame, mode="P")
        im.putpalette(self._palette_bytes)
        im.save(save_path, format="PNG", compress_level=1)

    def close(self) -> None:
        """释放静态底图缓存并标记绘图器关闭。"""
        self._base_idx = None
        super().close()


class StftReviewPlotter(_FeatureImagePlotter):
    """复用单个画布批量保存仅含审核编号的盲审 STFT PNG（固定 [-3, 3] z-score 色阶）。"""

    def __init__(self, *, dpi: int = 120, dual: bool = False) -> None:
        super().__init__(
            figsize=(10, 5), dual=dual,
            xlabel="Frequency bin",
            ylabel="Time bin",
            colorbar_label="Normalized power (z-score)",
            dpi=dpi,
            transpose=True,
            vmin=-3.0,
            vmax=3.0,
            margins=(0.08, 0.95, 0.92, 0.12),
        )


@dataclass(frozen=True)
class _SheetPanel:
    """热力图内框、包含刻度及轴标签的擦除范围和标题锚点。"""

    x0: int
    y0: int
    bw: int
    bh: int
    erase_box: tuple[int, int, int, int]
    title_xy: tuple[float, float]


class ClusterReviewSheetPlotter(_ReusableFigurePlotter):
    """按真实 STFT 尺寸复用静态底图，生成 3×4 簇审核拼图。"""

    ROLES = ("center", "boundary", "random")
    COLS = 4

    def __init__(self, *, dpi: int = 120) -> None:
        super().__init__(dpi=dpi)
        self._jet_rgb, self._palette_bytes = _get_jet_gray_palette(self._plt)
        self._font_path = str(_get_dejavu_font_path())
        self._title_font_px = max(1, round(9 * dpi / 72))
        self._suptitle_font_px = max(1, round(12 * dpi / 72))
        self._title_font = ImageFont.truetype(self._font_path, self._title_font_px)
        self._suptitle_font = ImageFont.truetype(self._font_path, self._suptitle_font_px)
        self._thread_local = threading.local()
        self._shapes: tuple[tuple[int, int], ...] = ()
        self._base_idx: np.ndarray | None = None
        self._panels: list[_SheetPanel] = []

    def _get_fonts(self) -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
        fonts = getattr(self._thread_local, "fonts", None)
        if fonts is None:
            fonts = (
                ImageFont.truetype(self._font_path, self._title_font_px),
                ImageFont.truetype(self._font_path, self._suptitle_font_px),
            )
            self._thread_local.fonts = fonts
        return fonts

    def _build_layout(self, shapes: tuple[tuple[int, int], ...]) -> None:
        fig, axes = self._plt.subplots(
            len(self.ROLES), self.COLS, figsize=(16, 9), dpi=self._dpi, constrained_layout=True,
        )
        try:
            images = []
            for i, (ax, (freq, time)) in enumerate(zip(axes.flat, shapes)):
                row, col = divmod(i, self.COLS)
                # 占位图只控制坐标范围，保留原 imshow 的半 bin 边界。
                images.append(ax.imshow(
                    np.zeros((2, 2)), extent=(-0.5, freq - 0.5, -0.5, time - 0.5),
                    origin="lower", aspect="auto", cmap="jet", vmin=-3.0, vmax=3.0,
                ))
                ax.set_title("Sample | role | d=0.000", fontsize=9)
                if col == 0:
                    ax.set_ylabel(f"{self.ROLES[row]}\nTime bin", fontsize=9)
                else:
                    ax.tick_params(labelleft=False)
                if row == len(self.ROLES) - 1:
                    ax.set_xlabel("Frequency bin", fontsize=9)
                else:
                    ax.tick_params(labelbottom=False)
            fig.colorbar(images[-1], ax=axes, shrink=0.85, pad=0.01, label="Normalized power (z-score)")
            suptitle = fig.suptitle("cluster_id=0", fontsize=12)
            fig.canvas.draw()
            width, height = fig.canvas.get_width_height()

            def anchor_xy(artist):
                x, y = artist.get_transform().transform(artist.get_position())
                return float(x), float(height - y)

            self._suptitle_xy = anchor_xy(suptitle)
            title_xy = [anchor_xy(ax.title) for ax in axes.flat]
            # 先冻结布局，避免隐藏标题后第二遍渲染改变子图位置。
            fig.set_layout_engine("none")
            suptitle.set_visible(False)
            for ax, image in zip(axes.flat, images):
                ax.title.set_visible(False)
                image.set_visible(False)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            panels = []
            for ax, xy in zip(axes.flat, title_xy):
                box = ax.get_tightbbox(renderer)
                pad = max(2, round(self._dpi / 60))
                erase_box = (
                    max(0, int(np.floor(box.x0)) - pad),
                    max(0, int(np.floor(height - box.y1)) - pad),
                    min(width, int(np.ceil(box.x1)) + pad),
                    min(height, int(np.ceil(height - box.y0)) + pad),
                )
                panels.append(_SheetPanel(*_inner_axes_box(rgb, ax.bbox, height, width), erase_box, xy))
            self._base_idx = _quantize_rgb_to_palette(rgb, self._jet_rgb)
            self._panels = panels
            self._shapes = shapes
        finally:
            self._plt.close(fig)

    @staticmethod
    def _draw_text(
        frame: np.ndarray,
        text: str,
        position: tuple[float, float],
        font: ImageFont.FreeTypeFont,
        anchor: str,
    ) -> None:
        x, y = position
        left, top, right, bottom = font.getbbox(text, anchor=anchor)
        x0, y0 = max(0, round(x + left) - 2), max(0, round(y + top) - 2)
        x1 = min(frame.shape[1], round(x + right) + 2)
        y1 = min(frame.shape[0], round(y + bottom) + 2)
        strip = Image.new("L", (x1 - x0, y1 - y0), 255)
        ImageDraw.Draw(strip).text((x - x0, y - y0), text, fill=0, font=font, anchor=anchor)
        _composite_gray_strip(frame, strip, x0, y0)

    def _resolve_shapes(self, slot_shapes: Sequence[tuple[int, int] | None]) -> tuple[tuple[int, int], ...] | None:
        first_shape = next((shape for shape in slot_shapes if shape is not None), None)
        if first_shape is None:
            return None
        return tuple(shape if shape is not None else first_shape for shape in slot_shapes)

    def needs_layout_rebuild(self, slot_shapes: Sequence[tuple[int, int] | None]) -> bool:
        """判断当前槽位尺寸是否需要重建静态底图（多线程调度前用于在主线程排空在途任务）。"""
        shapes = self._resolve_shapes(slot_shapes)
        if shapes is not None:
            return shapes != self._shapes
        return self._base_idx is None

    def ensure_layout(self, slot_shapes: Sequence[tuple[int, int] | None]) -> bool:
        """在主线程确保静态底图已就绪，返回是否有非空样本。"""
        self._ensure_open()
        shapes = self._resolve_shapes(slot_shapes)
        if shapes is not None:
            if shapes != self._shapes:
                self._build_layout(shapes)
            return True
        if self._base_idx is None:
            self._build_layout(((1, 1),) * len(slot_shapes))
        return False

    def _render_slots(
        self,
        cluster_id: int,
        cluster_size: int,
        cluster_distances: np.ndarray,
        slots: Sequence[tuple[np.ndarray, str, float] | None],
        has_samples: bool,
        output_path: str | Path,
        *,
        prequantized: bool,
    ) -> None:
        title_font, suptitle_font = self._get_fonts()
        frame = self._base_idx.copy()
        if not has_samples:
            frame.fill(255)
        for i, (panel, item) in enumerate(zip(self._panels, slots)):
            if item is None:
                left, top, right, bottom = panel.erase_box
                frame[top:bottom, left:right] = 255
                continue

            arr, display_id, distance = item
            # 频率向右、时间向上，缩放时使用 L 模式以便对索引做双线性插值。
            idx = arr if prequantized else quantize_stft_review_indices(arr)
            resized = Image.fromarray(idx, mode="L").resize((panel.bw, panel.bh), Image.Resampling.BILINEAR)
            x, y = panel.x0, panel.y0
            frame[y:y + panel.bh, x:x + panel.bw] = np.asarray(resized)
            title = f"{display_id} | {self.ROLES[i // self.COLS]} | d={distance:.3f}"
            self._draw_text(frame, title, panel.title_xy, title_font, "ms")

        p50, p90 = np.percentile(cluster_distances, [50, 90])
        title = (
            f"cluster_id={cluster_id} | size={cluster_size} | "
            f"dist p50={p50:.3f}, p90={p90:.3f}, max={float(np.max(cluster_distances)):.3f}"
        )
        self._draw_text(frame, title, self._suptitle_xy, suptitle_font, "ma")
        self._ensure_parent_dir(output_path)
        image = Image.fromarray(frame, mode="P")
        image.putpalette(self._palette_bytes)
        # compress_level=2 为无损压缩，像素与等级 6 完全一致且编码速度显著更快。
        image.save(output_path, format="PNG", compress_level=2)

    def save(
        self,
        cluster_id: int,
        cluster_size: int,
        cluster_distances: np.ndarray,
        role_samples: Mapping[str, Sequence[tuple[np.ndarray, str, float]]],
        output_path: str | Path,
    ) -> None:
        """按角色取前四个样本，整簇距离用于总标题统计。"""
        self._ensure_open()
        slots: list[tuple[np.ndarray, str, float] | None] = []
        for role in self.ROLES:
            items = role_samples.get(role, ())[:self.COLS]
            slots.extend(items)
            slots.extend([None] * (self.COLS - len(items)))

        has_samples = self.ensure_layout([None if item is None else item[0].shape for item in slots])
        self._render_slots(
            cluster_id, cluster_size, cluster_distances, slots, has_samples, output_path, prequantized=False,
        )

    def save_prequantized(
        self,
        cluster_id: int,
        cluster_size: int,
        cluster_distances: np.ndarray,
        slots: Sequence[tuple[np.ndarray, str, float] | None],
        has_samples: bool,
        output_path: str | Path,
    ) -> None:
        """使用已在主线程备好布局与预量化 uint8 索引的槽位保存拼图（线程安全）。"""
        self._ensure_open()
        self._render_slots(
            cluster_id, cluster_size, cluster_distances, slots, has_samples, output_path, prequantized=True,
        )

    def close(self) -> None:
        self._base_idx = None
        self._panels.clear()
        self._shapes = ()
        super().close()


class StftSamplePlotter(_FeatureImagePlotter):
    """复用单个画布批量保存 z-score STFT 频谱图（输入 Hz/s 网格与 (C, H, W) 样本）。"""

    def __init__(self, freqs: np.ndarray, times: np.ndarray, *, dual: bool = False, dpi: int = 150) -> None:
        x0, x1 = _uniform_axis_bounds(freqs / 1e6)
        y0, y1 = _uniform_axis_bounds(times * 1e3)
        super().__init__(
            figsize=(14, 5), extent=[x0, x1, y0, y1], xlabel="Frequency (MHz)",
            ylabel="Time (ms)", colorbar_label="Normalized Power (z-score)",
            dpi=dpi, dual=dual, transpose=True, margins=(0.06, 0.96, 0.92, 0.12),
        )


class ScfSamplePlotter(_FeatureImagePlotter):
    """复用单个画布批量保存归一化 SCF/FAM 特征图。"""

    def __init__(self, f_axis: np.ndarray, alpha_axis: np.ndarray, *, dual: bool = False, dpi: int = 150) -> None:
        x0, x1 = _uniform_axis_bounds(f_axis)
        y0, y1 = _uniform_axis_bounds(alpha_axis)
        super().__init__(
            figsize=(12, 5), extent=[x0, x1, y0, y1], xlabel="f (cycles/sample)",
            ylabel="alpha (cycles/sample)", colorbar_label="normalized |SCF|",
            dpi=dpi, dual=dual, transpose=False,
        )


class FftSpectrumPlotter(_ReusableFigurePlotter):
    """复用单个画布批量保存基带物理频率（MHz）单通道或双通道对比 FFT 频谱图。"""

    def __init__(self, *, sample_rate: float = 100e6, dual: bool = False, dpi: int = 150) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        super().__init__(dpi=dpi)
        self._dual = dual
        rows = 2 if dual else 1
        half_bw_mhz = (sample_rate / 2.0) / 1e6
        self._fig, axes = self._plt.subplots(rows, 1, figsize=(14, 5 * rows), squeeze=False, sharex=dual)
        self._axes = list(axes[:, 0])
        self._fig.subplots_adjust(left=0.07, right=0.98, top=0.92 if dual else 0.91, bottom=0.12 / rows)
        self._lines = []
        for channel, ax in enumerate(self._axes):
            (line,) = ax.plot([], [], linewidth=0.6, color="#9400d3")
            self._lines.append(line)
            if dual:
                ax.set_title(f"RF{channel}", fontsize=12)
            if channel == rows - 1:
                ax.set_xlabel("Frequency (MHz)", fontsize=10)
            ax.set_ylabel("Magnitude (dB)", fontsize=10)
            ax.set_xlim(-half_bw_mhz, half_bw_mhz)
            ax.grid(alpha=0.3)
        self._title = self._fig.suptitle("", fontsize=14) if dual else self._axes[0].set_title("", fontsize=12)

    @property
    def dual(self) -> bool:
        return self._dual

    def save(self, freqs_mhz: np.ndarray, mag_db, save_path: str | Path, *, title: str) -> None:
        """更新频率/幅度曲线与标题后保存 PNG；dual=True 时 mag_db 需提供 RF0/RF1 两路曲线。"""
        self._ensure_open()
        if self._dual:
            if len(mag_db) != 2:
                raise ValueError(f"Expected 2 magnitude arrays in dual mode, got {len(mag_db)}")
            mags = (mag_db[0], mag_db[1])
        else:
            mags = (mag_db,)
        for ax, line, mag in zip(self._axes, self._lines, mags):
            line.set_data(freqs_mhz, mag)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)
        self._title.set_text(title)
        self._save_figure(save_path)
