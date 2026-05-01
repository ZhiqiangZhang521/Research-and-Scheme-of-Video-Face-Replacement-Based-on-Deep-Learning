# 基于深度学习的视频人脸替换方法研究与实现

本仓库只上传实验代码和运行说明，不上传课程论文、图片、视频结果和大模型文件。模型文件需要按下面链接自行下载后放到项目根目录。

## 需要下载的模型

1. `buffalo_l.zip`

用于人脸检测、关键点定位和身份特征提取。

下载地址：

https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

备用镜像：

https://sourceforge.net/projects/insightface.mirror/files/v0.7/buffalo_l.zip/download

2. `inswapper_128.onnx`

用于真正执行人脸替换。

下载地址：

https://sourceforge.net/projects/insightface.mirror/files/v0.7/inswapper_128.onnx/download

备用地址：

https://huggingface.co/ApacheOne/insightface/blob/main/insightface/inswapper_128.onnx

下载完成后，项目根目录应包含：

```text
buffalo_l.zip
inswapper_128.onnx
```

## 目录准备

把目标人脸图片放到：

```text
4_实验结果展示/目标人脸/target_face.jpg
```

把原始视频放到：

```text
4_实验结果展示/原视频/person_A_original.mp4
```

输出视频会生成到：

```text
4_实验结果展示/换脸结果视频/swapped_result.mp4
```

## 安装依赖

进入 `2_实验代码` 目录：

```powershell
cd "D:\大二下学期\加密\2410450008-张志强-图像加密课程论文\2_实验代码"
```

CPU 版本依赖：

```powershell
python -m pip install opencv-python numpy insightface onnx onnxruntime matplotlib scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple
```

GPU 版本依赖：

```powershell
python -m pip install opencv-python numpy insightface onnx onnxruntime-gpu matplotlib scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple
```

如使用 GPU，还需要本机已安装 NVIDIA Driver、CUDA Toolkit 和 cuDNN，并在运行前确认：

```powershell
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

输出中包含 `CUDAExecutionProvider` 即表示 GPU Provider 可用。

## 先跑短测试

CPU 测试 30 帧：

```powershell
python face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_test_30.mp4" --swapper-model "..\inswapper_128.onnx" --max-frames 30
```

GPU 测试 30 帧：

```powershell
python face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_gpu_test_30.mp4" --swapper-model "..\inswapper_128.onnx" --max-frames 30 --use-gpu
```

如果看到 `swapped` 大于 0，说明已经真正执行换脸。

## 跑完整换脸

CPU 完整运行：

```powershell
python face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --swapper-model "..\inswapper_128.onnx"
```

GPU 完整运行：

```powershell
python face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --swapper-model "..\inswapper_128.onnx" --use-gpu
```

## 生成评价指标

```powershell
python evaluate_swap_metrics.py --original "..\4_实验结果展示\原视频\person_A_original.mp4" --swapped "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --output-json "..\4_实验结果展示\换脸结果视频\metrics_summary.json"
```

## 生成可视化分析图

```powershell
python generate_visual_analysis.py --original "..\4_实验结果展示\原视频\person_A_original.mp4" --swapped "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --metrics-json "..\4_实验结果展示\换脸结果视频\metrics_summary.json" --output-dir "..\4_实验结果展示\换脸结果视频\可视化分析"
```

## 常见问题

如果只看到绿色检测框，没有换脸，通常是没有传入 `--swapper-model`。

如果 `swapped` 一直是 0，通常是没有检测到视频中的人脸，或模型没有正确加载。

如果 GPU 报 `LoadLibrary failed with error 126`，通常是 CUDA/cuDNN 的 DLL 没有加入系统 `PATH`。
