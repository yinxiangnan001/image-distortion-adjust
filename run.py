"""
畸变调整工具
"""
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from distortion_effects import DistortionGrid

PREVIEW_MAX_SIDE = 1200


def main():
    if len(sys.argv) < 2:
        print("Usage: python run.py <image_path>")
        sys.exit(1)

    original_path = sys.argv[1]
    image = cv2.imread(original_path)
    if image is None:
        print(f"Error: Cannot read image {original_path}")
        sys.exit(1)

    # BGR -> RGB for matplotlib
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 缩放大图以保证流畅
    h, w = image.shape[:2]
    if max(h, w) > PREVIEW_MAX_SIDE:
        scale = PREVIEW_MAX_SIDE / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)

    grid = DistortionGrid(*image.shape[:2])

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.subplots_adjust(left=0.1, bottom=0.38)

    img_display = ax.imshow(image)
    ax.axis('off')

    # 创建滑块
    ax_fov = plt.axes([0.15, 0.30, 0.7, 0.02])
    ax_h = plt.axes([0.15, 0.26, 0.7, 0.02])
    ax_v = plt.axes([0.15, 0.22, 0.7, 0.02])
    ax_c = plt.axes([0.15, 0.18, 0.7, 0.02])
    ax_ph = plt.axes([0.15, 0.14, 0.7, 0.02])
    ax_pv = plt.axes([0.15, 0.10, 0.7, 0.02])

    slider_fov = Slider(ax_fov, 'FOV°', 70, 150, valinit=70, valstep=1)
    slider_h = Slider(ax_h, 'Distort H', -1.0, 1.0, valinit=0, valstep=0.01)
    slider_v = Slider(ax_v, 'Distort V', -1.0, 1.0, valinit=0, valstep=0.01)
    slider_c = Slider(ax_c, 'Distort C', -1.0, 1.0, valinit=0, valstep=0.01)
    slider_ph = Slider(ax_ph, 'Persp H', -1.0, 1.0, valinit=0, valstep=0.01)
    slider_pv = Slider(ax_pv, 'Persp V', -1.0, 1.0, valinit=0, valstep=0.01)

    def update(_):
        fov = slider_fov.val
        h_s = slider_h.val
        v_s = slider_v.val
        c_s = slider_c.val
        ph_s = slider_ph.val
        pv_s = slider_pv.val

        if fov == 70 and h_s == 0 and v_s == 0 and c_s == 0 and ph_s == 0 and pv_s == 0:
            img_display.set_data(image)
        else:
            result = grid.apply(image, h_s, v_s, c_s, ph_s, pv_s, fov)
            img_display.set_data(result)
        fig.canvas.draw_idle()

    slider_fov.on_changed(update)
    slider_h.on_changed(update)
    slider_v.on_changed(update)
    slider_c.on_changed(update)
    slider_ph.on_changed(update)
    slider_pv.on_changed(update)

    # 恢复按钮
    ax_reset = plt.axes([0.15, 0.04, 0.15, 0.04])
    btn_reset = Button(ax_reset, 'Reset')

    def reset(_):
        slider_fov.reset()
        slider_h.reset()
        slider_v.reset()
        slider_c.reset()
        slider_ph.reset()
        slider_pv.reset()

    btn_reset.on_clicked(reset)

    # 保存按钮
    ax_save = plt.axes([0.35, 0.04, 0.15, 0.04])
    btn_save = Button(ax_save, 'Save')

    def save(_):
        fov = slider_fov.val
        h_s = slider_h.val
        v_s = slider_v.val
        c_s = slider_c.val
        ph_s = slider_ph.val
        pv_s = slider_pv.val

        # 用原图全分辨率保存
        full_img = cv2.imread(original_path)
        full_img = cv2.cvtColor(full_img, cv2.COLOR_BGR2RGB)
        full_grid = DistortionGrid(*full_img.shape[:2])
        result = full_grid.apply(full_img, h_s, v_s, c_s, ph_s, pv_s, fov)
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        cv2.imwrite("distorted_output.jpg", result_bgr)
        print("Saved to distorted_output.jpg")

    btn_save.on_clicked(save)

    plt.show()


if __name__ == "__main__":
    main()
