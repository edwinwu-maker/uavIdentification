from pathlib import Path

import numpy as np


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


class _ReusableFigurePlotter:
    """复用单个 Matplotlib Figure 批量保存 PNG 的公共生命周期基类。"""

    def __init__(self, *, dpi: int = 150) -> None:
        self._plt = import_pyplot(False)
        self._dpi = dpi
        self._created_dirs: set[Path] = set()
        self._closed = False
        self._fig = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is already closed")

    def _save_figure(self, save_path: str | Path) -> None:
        parent = Path(save_path).parent
        if parent not in self._created_dirs:
            parent.mkdir(parents=True, exist_ok=True)
            self._created_dirs.add(parent)
        # compress_level=1 为无损快速 PNG 压缩，显著降低批量写盘编码耗时。
        self._fig.savefig(save_path, dpi=self._dpi, pil_kwargs={"compress_level": 1})

    def close(self) -> None:
        """关闭复用的 Figure，释放绘图资源。"""
        if not self._closed:
            if self._fig is not None:
                self._plt.close(self._fig)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class _FeatureImagePlotter(_ReusableFigurePlotter):
    """复用单个画布批量保存单通道特征或双通道对比图，避免重复建图与双重布局渲染。"""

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
        self._fixed_scale = vmin is not None or vmax is not None

        left, right, top, bottom = margins
        # 用固定边距替代 constrained_layout 与 bbox_inches="tight"，避免每帧双重布局渲染。
        rows = 2 if dual else 1
        size = (figsize[0], figsize[1] * rows)
        self._fig, axes = self._plt.subplots(rows, 1, figsize=size, squeeze=False, sharex=dual)
        self._fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom / rows)
        self._images = []
        for channel, ax in enumerate(axes[:, 0]):
            image = ax.imshow(
                np.zeros((2, 2), dtype=np.float32),
                origin="lower", aspect="auto", extent=extent, cmap="jet", vmin=vmin, vmax=vmax,
            )
            self._images.append(image)
            if dual:
                ax.set_title(f"RF{channel}", fontsize=12)
            if channel == rows - 1:
                ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            colorbar = self._fig.colorbar(image, ax=ax, shrink=0.92, pad=0.02)
            colorbar.set_label(colorbar_label, fontsize=9)
        self._title = self._fig.suptitle("", fontsize=14) if dual else axes[0, 0].set_title("", fontsize=12)

    def save(
        self,
        sample: np.ndarray,
        save_path: str | Path,
        *,
        title: str,
    ) -> None:
        """更新数据、色阶与标题后保存 PNG；异常向调用方传播。"""
        self._ensure_open()

        channels = sample[None] if sample.ndim == 2 else sample
        if channels.ndim != 3 or channels.shape[0] != len(self._images):
            raise ValueError(f"Expected {len(self._images)} feature maps, got {sample.shape}")
        for image, raw in zip(self._images, channels):
            image.set_data(raw.T if self._transpose else raw)
            if not self._fixed_scale:
                # 每路单独更新色阶，避免另一通道或上一帧的范围掩盖细节。
                image.autoscale()
        self._title.set_text(title)
        self._save_figure(save_path)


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
    """复用单个画布批量保存基带物理频率（MHz）FFT 频谱图。"""

    def __init__(self, *, sample_rate: float = 100e6, dpi: int = 150) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        super().__init__(dpi=dpi)
        half_bw_mhz = (sample_rate / 2.0) / 1e6
        self._fig, self._ax = self._plt.subplots(1, 1, figsize=(14, 5))
        self._fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.12)
        (self._line,) = self._ax.plot([], [], linewidth=0.6, color="#9400d3")
        self._title = self._ax.set_title("", fontsize=12)
        self._ax.set_xlabel("Frequency (MHz)", fontsize=10)
        self._ax.set_ylabel("Magnitude (dB)", fontsize=10)
        self._ax.set_xlim(-half_bw_mhz, half_bw_mhz)
        self._ax.grid(alpha=0.3)

    def save(self, freqs_mhz: np.ndarray, mag_db: np.ndarray, save_path: str | Path, *, title: str) -> None:
        """更新频率/幅度曲线与标题后保存 PNG。"""
        self._ensure_open()
        self._line.set_data(freqs_mhz, mag_db)
        self._ax.relim()
        self._ax.autoscale_view(scalex=False, scaley=True)
        self._title.set_text(title)
        self._save_figure(save_path)
