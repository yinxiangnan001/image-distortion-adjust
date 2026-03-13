# image-distortion-adjust

一个基于 Python + OpenCV + Matplotlib 的交互式图像畸变调整工具。  
可以实时拖动滑块，预览并调整图像的横向/纵向/中心畸变、透视变换和 FOV 矫正效果，并导出最终结果。

## 效果

![Demo](./demo.gif)

## 功能特性

- 实时预览 6 个参数调节效果
- 支持以下调整项：
	- `FOV°`（立体投影矫正强度）
	- `Distort H`（横向畸变）
	- `Distort V`（纵向畸变）
	- `Distort C`（中心畸变）
	- `Persp H`（左右透视）
	- `Persp V`（上下透视）
- 一键 `Reset` 恢复默认参数
- 一键 `Save` 按原图分辨率导出结果（`distorted_output.jpg`）

## 环境要求

- Python 3.8+
- 依赖库：
	- `opencv-python`
	- `numpy`
	- `matplotlib`

## 安装依赖

在项目根目录执行：

```bash
pip install opencv-python numpy matplotlib
```

## 使用方法

```bash
python run.py <image_path>
```

示例：

```bash
python run.py inputs/01.jpg
```

运行后会弹出交互窗口：

- 拖动滑块实时查看效果
- 点击 `Reset` 重置参数
- 点击 `Save` 保存结果到项目根目录的 `distorted_output.jpg`

## 项目结构

```text
image-distortion-adjust/
├── run.py                   # 交互式调参入口
├── distortion_effects.py    # 畸变与透视算法实现
├── inputs/                  # 示例输入图片/视频
└── README.md
```

## 说明

- 预览时会对超大图进行缩放以保证交互流畅。
- 保存时会重新读取原图并按原始分辨率输出，不受预览缩放影响。
- 当前版本默认输出文件名固定为 `distorted_output.jpg`。
