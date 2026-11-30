"""Chạy: python bai_xu_ly_anh.py [anh.jpg]
Cài thư viện: python -m pip install numpy scipy pillow matplotlib
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def demo_image():
    """Tạo ảnh màu tối có nhiều cạnh ngang, dọc và xiên."""
    image = Image.new("RGB", (360, 256), (22, 33, 48))
    draw = ImageDraw.Draw(image)
    draw.ellipse((250, 21, 302, 73), fill=(124, 103, 67))
    draw.polygon([(0, 190), (113, 51), (221, 191), (294, 97),
                  (359, 179), (359, 255), (0, 255)], fill=(35, 66, 56))
    for x, height in [(15, 86), (75, 114), (142, 71), (216, 93), (285, 63)]:
        top = 241 - height
        draw.rectangle((x, top, x + 45, 242), fill=(63, 48, 46))
        for y in range(top + 9, 230, 15):
            for offset in (8, 26):
                draw.rectangle((x + offset, y, x + offset + 7, y + 6),
                               fill=(106, 84, 51))
    rgb = np.array(image)
    rng = np.random.default_rng(42)
    rows = rng.integers(0, rgb.shape[0], 400)
    cols = rng.integers(0, rgb.shape[1], 400)
    rgb[rows, cols] = rng.choice([0, 255], size=(400, 1))
    return Image.fromarray(rgb)


def equalize_channel(channel):
    counts = np.bincount(channel.ravel(), minlength=256)
    cdf = counts.cumsum()
    cdf_min = cdf[counts > 0][0]
    if cdf_min == channel.size:
        return channel.copy()
    lookup = np.rint(255 * (cdf - cdf_min) / (channel.size - cdf_min))
    return lookup.clip(0, 255).astype(np.uint8)[channel]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--output", default="ket_qua_xu_ly_anh.png")
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ kết quả")
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    else:
        image = demo_image()
    gray = np.asarray(image.convert("L"))

    # 1. DFT hai chiều, đưa DC về giữa và đổi biên độ sang thang log.
    transform = np.fft.fft2(gray)
    shifted = np.fft.fftshift(transform)
    spectrum = 20 * np.log10(1 + np.abs(shifted))

    # 2. Lọc trung vị 3×3 rồi tính gradient Sobel trên ảnh đã lọc.
    filtered = ndimage.median_filter(gray, size=3)
    filtered_float = filtered.astype(np.float64)
    gx = ndimage.sobel(filtered_float, axis=1)
    gy = ndimage.sobel(filtered_float, axis=0)
    edges = np.hypot(gx, gy)

    # 3. Cân bằng riêng kênh Y trong không gian YCbCr.
    y, cb, cr = image.convert("YCbCr").split()
    y_before = np.asarray(y)
    y_after = equalize_channel(y_before)
    equalized = Image.merge("YCbCr", (Image.fromarray(y_after), cb, cr))
    equalized = equalized.convert("RGB")

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    vmax = max(1, np.abs(gx).max(), np.abs(gy).max())
    panels = [
        (gray, "Ảnh xám", {"cmap": "gray", "vmin": 0, "vmax": 255}),
        (spectrum, "Phổ biên độ DFT", {"cmap": "gray"}),
        (filtered, "Lọc trung vị 3×3", {"cmap": "gray", "vmin": 0, "vmax": 255}),
        (gx, "Sobel Gx", {"cmap": "gray", "vmin": -vmax, "vmax": vmax}),
        (gy, "Sobel Gy", {"cmap": "gray", "vmin": -vmax, "vmax": vmax}),
        (edges, "Độ lớn gradient", {"cmap": "gray"}),
        (image, "Ảnh màu gốc", {}),
        (equalized, "Ảnh sau cân bằng Y", {}),
    ]
    for axis, (data, title, options) in zip(axes.flat, panels):
        axis.imshow(data, **options)
        axis.set_title(title)
        axis.axis("off")

    histogram = axes[2, 2]
    for values, label in [(y_before, "Trước"), (y_after, "Sau")]:
        histogram.plot(np.bincount(values.ravel(), minlength=256), label=label)
    histogram.set(title="Histogram kênh Y", xlabel="Mức sáng",
                  ylabel="Số pixel", xlim=(0, 255))
    histogram.legend()
    fig.savefig(args.output, dpi=150)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
