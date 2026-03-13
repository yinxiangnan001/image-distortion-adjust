"""
每个函数接受图像和力度参数，返回变换后的图像
"""
import cv2
import numpy as np


def horizontal_distortion(image: np.ndarray, strength: float) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    xx_distorted = xx * (1 + strength * yy**2)
    map_x = ((xx_distorted + 1) * (w - 1) / 2).astype(np.float32)
    map_y = ((yy + 1) * (h - 1) / 2).astype(np.float32)
    return cv2.remap(image, map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def vertical_distortion(image: np.ndarray, strength: float) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    yy_distorted = yy * (1 + strength * xx**2)
    map_x = ((xx + 1) * (w - 1) / 2).astype(np.float32)
    map_y = ((yy_distorted + 1) * (h - 1) / 2).astype(np.float32)
    return cv2.remap(image, map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def center_distortion(image: np.ndarray, strength: float) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    r = np.sqrt(xx**2 + yy**2)
    r_distorted = r * (1 + strength * r**2)
    theta = np.arctan2(yy, xx)
    xx_distorted = r_distorted * np.cos(theta)
    yy_distorted = r_distorted * np.sin(theta)
    map_x = ((xx_distorted + 1) * (w - 1) / 2).astype(np.float32)
    map_y = ((yy_distorted + 1) * (h - 1) / 2).astype(np.float32)
    return cv2.remap(image, map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def stereographic_correction(image: np.ndarray, fov_deg: float) -> np.ndarray:
    """
    Stereographic 投影矫正
    fov_deg: 相机视场角（度），70 表示不矫正，越大矫正越强
    """
    if fov_deg <= 70:
        return image

    h, w = image.shape[:2]
    fov = np.radians(fov_deg)
    d = np.sqrt(h * h + w * w)
    f = d / (2 * np.tan(fov / 2))
    r0 = d / (2 * np.tan(0.5 * np.arctan(d / (2 * f))))

    x = (np.arange(0, w, 1) - w / 2).astype(np.float32)
    y = (np.arange(0, h, 1) - h / 2).astype(np.float32)
    x, y = np.meshgrid(x, y)

    rp = np.sqrt(x**2 + y**2)
    ru = r0 * np.tan(0.5 * np.arctan(rp / f))
    ru = np.maximum(ru, 1e-8)

    map_x = (x / ru * rp + w / 2).astype(np.float32)
    map_y = (y / ru * rp + h / 2).astype(np.float32)

    return cv2.remap(image, map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def perspective_horizontal(image: np.ndarray, strength: float) -> np.ndarray:
    """
    左右透视变换
    strength < 0: 放大左侧
    strength > 0: 放大右侧
    通过扩展要放大的一侧来实现，避免边缘压缩
    """
    h, w = image.shape[:2]
    offset = abs(strength) * h * 0.3

    # 在要放大的一侧向外扩展，然后 crop 回原尺寸
    # src: 原图四角  dst: 目标四角
    # 左上[0,0] 右上[w,0] 左下[0,h] 右下[w,h]
    if strength < 0:  # 放大左侧：左侧角点向外扩
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dst = np.float32([[0, -offset], [w, 0], [0, h + offset], [w, h]])
    else:  # 放大右侧：右侧角点向外扩
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dst = np.float32([[0, 0], [w, -offset], [0, h], [w, h + offset]])

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT)


def perspective_vertical(image: np.ndarray, strength: float) -> np.ndarray:
    """
    上下透视变换
    strength < 0: 放大上侧
    strength > 0: 放大下侧
    通过扩展要放大的一侧来实现，避免边缘压缩
    """
    h, w = image.shape[:2]
    offset = abs(strength) * w * 0.3

    if strength < 0:  # 放大上侧：上侧角点向外扩
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dst = np.float32([[-offset, 0], [w + offset, 0], [0, h], [w, h]])
    else:  # 放大下侧：下侧角点向外扩
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dst = np.float32([[0, 0], [w, 0], [-offset, h], [w + offset, h]])

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT)


class DistortionGrid:
    """预缓存网格坐标，五种变换合并"""

    def __init__(self, h, w):
        self.h = h
        self.w = w
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        self.xx, self.yy = np.meshgrid(x, y)
        self.r = np.sqrt(self.xx**2 + self.yy**2)
        self.theta = np.arctan2(self.yy, self.xx)
        self.cos_theta = np.cos(self.theta)
        self.sin_theta = np.sin(self.theta)

    def apply(self, image, h_strength, v_strength, c_strength,
              persp_h_strength=0, persp_v_strength=0, fov_deg=70):
        # 先做 stereographic 矫正（基于物理模型）
        if fov_deg > 70:
            image = stereographic_correction(image, fov_deg)

        # 再做透视变换
        if persp_h_strength != 0:
            image = perspective_horizontal(image, persp_h_strength)
        if persp_v_strength != 0:
            image = perspective_vertical(image, persp_v_strength)

        # 再做畸变（局部非线性变换）
        xx = self.xx.copy()
        yy = self.yy.copy()

        # 横向畸变
        if h_strength != 0:
            xx = xx * (1 + h_strength * yy**2)

        # 纵向畸变
        if v_strength != 0:
            yy = yy * (1 + v_strength * xx**2)

        # 中心畸变
        if c_strength != 0:
            r = np.sqrt(xx**2 + yy**2)
            scale = 1 + c_strength * r**2
            xx = xx * scale
            yy = yy * scale

        map_x = ((xx + 1) * (self.w - 1) / 2).astype(np.float32)
        map_y = ((yy + 1) * (self.h - 1) / 2).astype(np.float32)
        return cv2.remap(image, map_x, map_y,
                         interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)


if __name__ == "__main__":
    # 测试代码
    import sys

    if len(sys.argv) < 2:
        print("Usage: python distortion_effects.py <image_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    image = cv2.imread(input_path)

    if image is None:
        print(f"Error: Cannot read image {input_path}")
        sys.exit(1)

    # 测试三种效果
    strengths = [-0.5, 0.5]

    for strength in strengths:
        # 横向畸变
        h_dist = horizontal_distortion(image, strength)
        cv2.imwrite(f"horizontal_{strength:+.1f}.jpg", h_dist)

        # 纵向畸变
        v_dist = vertical_distortion(image, strength)
        cv2.imwrite(f"vertical_{strength:+.1f}.jpg", v_dist)

        # 中心畸变
        c_dist = center_distortion(image, strength)
        cv2.imwrite(f"center_{strength:+.1f}.jpg", c_dist)

    print("Test images generated successfully!")
