视频人脸替换项目傻瓜式运行教程
================================

一、项目说明
------------

本项目用于完成“基于深度学习的视频人脸替换方法研究与实现”课程实验。

核心目标：
1. 读取一张目标人脸图片。
2. 读取一段原始视频。
3. 使用 InsightFace 检测视频中的人脸。
4. 使用 inswapper_128.onnx 将目标人脸身份替换到视频人物脸上。
5. 输出换脸后的视频、评价指标和可视化分析图。

本项目不重新训练模型，而是使用预训练模型完成推理。


二、目录结构
------------

项目根目录应包含以下关键文件和目录：

1_数据集/
  测试视频/
  训练数据集/

2_实验代码/
  face_swap_demo.py
  evaluate_swap_metrics.py
  generate_visual_analysis.py

3_实验报告论文/
  基于深度学习的人脸替换研究分析.docx
  基于深度学习的人脸替换研究分析.pdf

4_实验结果展示/
  目标人脸/
    target_face.jpg
  原视频/
    person_A_original.mp4
  换脸结果视频/

项目根目录/
  buffalo_l.zip
  inswapper_128.onnx


三、资料准备
------------

运行前必须准备好以下文件：

1. 目标人脸图片

放到：

4_实验结果展示/目标人脸/target_face.jpg

要求：
- 图片中应有清晰正脸。
- 最好无遮挡、无过度模糊。
- 文件名建议固定为 target_face.jpg。

2. 原始视频

放到：

4_实验结果展示/原视频/person_A_original.mp4

要求：
- 视频中应有可检测到的人脸。
- 正脸或轻微侧脸效果最好。
- 人脸太小、遮挡严重、运动过快会影响换脸效果。

3. 人脸检测与识别模型包

放到项目根目录：

buffalo_l.zip

作用：
- 用于人脸检测。
- 用于关键点定位。
- 用于身份特征提取。

4. 人脸替换模型

放到项目根目录：

inswapper_128.onnx

作用：
- 真正执行人脸替换。
- 如果没有这个文件，只能检测人脸，不能真正换脸。


四、Python 环境准备
------------------

本项目当前使用的 Python 解释器为：

D:/pythonProject1/.venv/opencv/Scripts/python.exe

如果使用自己的虚拟环境，请把下面命令里的解释器路径换成自己的。

建议安装依赖：

D:/pythonProject1/.venv/opencv/Scripts/python.exe -m pip install opencv-python numpy insightface onnx onnxruntime-gpu matplotlib scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple

如果不使用 GPU，也可以安装 CPU 版：

D:/pythonProject1/.venv/opencv/Scripts/python.exe -m pip install opencv-python numpy insightface onnx onnxruntime matplotlib scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple


五、GPU 环境说明
----------------

如果只想快速跑出结果，可以先用 CPU，不需要配置 GPU。

如果希望使用 GPU，需要满足：

1. 有 NVIDIA 显卡。
2. 安装 NVIDIA 驱动。
3. 安装 CUDA Toolkit。
4. 安装 cuDNN。
5. 安装 onnxruntime-gpu。

本机已验证过的配置：

GPU：NVIDIA GeForce RTX 4050 Laptop GPU
CUDA Toolkit：12.2
cuDNN：9.21
ONNX Runtime GPU：1.19.2

每次新开 PowerShell 后，如果 cuDNN 没有永久加入系统 Path，需要先执行：

$env:Path = "C:\Program Files\NVIDIA\CUDNN\v9.21\bin\12.9\x64;" + $env:Path

检查 GPU Provider：

D:/pythonProject1/.venv/opencv/Scripts/python.exe -c "import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())"

如果输出中包含 CUDAExecutionProvider，说明 GPU 环境可用。


六、第一步：进入代码目录
----------------------

打开 PowerShell，进入实验代码目录：

cd "D:\大二下学期\加密\2410450008-张志强-图像加密课程论文\2_实验代码"


七、第二步：先跑 30 帧测试
-------------------------

建议先跑短测试，确认模型和素材都正常，不要一上来跑完整视频。

CPU 测试命令：

D:/pythonProject1/.venv/opencv/Scripts/python.exe face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_test_30.mp4" --swapper-model "..\inswapper_128.onnx" --max-frames 30

GPU 测试命令：

D:/pythonProject1/.venv/opencv/Scripts/python.exe face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_gpu_test_30.mp4" --swapper-model "..\inswapper_128.onnx" --max-frames 30 --use-gpu

看到类似输出就说明成功：

processed 20/1726 frames, swapped 20 frames
Finished face swap.

其中：
- processed 表示已经处理的帧数。
- swapped 表示真正成功换脸的帧数。
- swapped 大于 0 才说明真正执行了换脸。


八、第三步：跑完整换脸视频
------------------------

确认 30 帧测试没问题后，运行完整版。

CPU 完整运行：

D:/pythonProject1/.venv/opencv/Scripts/python.exe face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --swapper-model "..\inswapper_128.onnx"

GPU 完整运行：

D:/pythonProject1/.venv/opencv/Scripts/python.exe face_swap_demo.py --source-face "..\4_实验结果展示\目标人脸\target_face.jpg" --target-video "..\4_实验结果展示\原视频\person_A_original.mp4" --output "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --swapper-model "..\inswapper_128.onnx" --use-gpu

最终输出文件：

4_实验结果展示/换脸结果视频/swapped_result.mp4


九、第四步：生成评价指标
----------------------

换脸视频生成后，运行评价脚本：

D:/pythonProject1/.venv/opencv/Scripts/python.exe evaluate_swap_metrics.py --original "..\4_实验结果展示\原视频\person_A_original.mp4" --swapped "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --output-json "..\4_实验结果展示\换脸结果视频\metrics_summary.json"

输出文件：

4_实验结果展示/换脸结果视频/metrics_summary.json

该文件中包含：
- 原视频与换脸视频的整体差异指标。
- 人脸区域差异指标。
- 人脸检测率。
- 时序稳定性指标。
- 可用于论文结果分析的数据。


十、第五步：生成可视化分析图
--------------------------

评价指标生成后，再运行可视化脚本：

D:/pythonProject1/.venv/opencv/Scripts/python.exe generate_visual_analysis.py --original "..\4_实验结果展示\原视频\person_A_original.mp4" --swapped "..\4_实验结果展示\换脸结果视频\swapped_result.mp4" --metrics-json "..\4_实验结果展示\换脸结果视频\metrics_summary.json" --output-dir "..\4_实验结果展示\换脸结果视频\可视化分析"

输出目录：

4_实验结果展示/换脸结果视频/可视化分析/

会生成：
- metrics_dashboard.png
- metrics_timeline.png
- keyframes_comparison.png

这些图片可以直接放进论文的“实验结果与分析”部分。


十一、完整运行顺序总结
--------------------

别人拿到项目后，按下面顺序跑即可：

1. 放好 target_face.jpg。
2. 放好 person_A_original.mp4。
3. 放好 buffalo_l.zip。
4. 放好 inswapper_128.onnx。
5. 安装 Python 依赖。
6. 进入 2_实验代码 目录。
7. 跑 30 帧测试。
8. 跑完整换脸。
9. 跑 evaluate_swap_metrics.py。
10. 跑 generate_visual_analysis.py。
11. 将 swapped_result.mp4、metrics_summary.json 和可视化图片写入论文。


十二、常见问题
--------------

1. 只看到绿色框，没有换脸

原因：
- 没有传 --swapper-model。
- 或者只跑了检测预览。

解决：

运行命令时必须加：

--swapper-model "..\inswapper_128.onnx"

2. swapped 一直是 0

原因：
- 没有检测到目标视频中的人脸。
- 视频人脸太小、太模糊、遮挡严重。
- 没有真正加载换脸模型。

解决：
- 换更清晰的视频。
- 确认命令里有 --swapper-model。
- 先跑 30 帧测试观察输出。

3. cannot read source face image

原因：
- 图片路径不对。
- 图片损坏。
- Windows 中文路径下 cv2.imread 读取失败。

说明：
- 当前 face_swap_demo.py 已经使用 np.fromfile + cv2.imdecode 兼容中文路径。
- 如果仍报错，检查 target_face.jpg 是否真实存在。

4. target video not found

原因：
- 默认寻找 source_video.mp4，但实际视频名是 person_A_original.mp4。

说明：
- 当前脚本已经支持在原视频目录中自动寻找唯一视频文件。
- 也可以手动指定：

--target-video "..\4_实验结果展示\原视频\person_A_original.mp4"

5. GPU 报 LoadLibrary failed with error 126

原因：
- onnxruntime-gpu 找不到 CUDA 或 cuDNN 相关 DLL。

解决：
- 检查 CUDA 是否安装：

nvcc --version

- 检查 cuDNN 是否安装：

dir "C:\Program Files\NVIDIA\CUDNN\v9.21\bin\12.9\x64\cudnn*.dll"

- 临时加入 cuDNN 到 PATH：

$env:Path = "C:\Program Files\NVIDIA\CUDNN\v9.21\bin\12.9\x64;" + $env:Path

6. GPU 不生效

检查：

D:/pythonProject1/.venv/opencv/Scripts/python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"

如果没有 CUDAExecutionProvider，说明 GPU 环境还没配好。

如果有 CUDAExecutionProvider，运行命令时还要加：

--use-gpu


十三、最终需要提交或展示的文件
----------------------------

建议最终提交或展示：

1. 2_实验代码/face_swap_demo.py
2. 2_实验代码/evaluate_swap_metrics.py
3. 2_实验代码/generate_visual_analysis.py
4. 4_实验结果展示/目标人脸/target_face.jpg
5. 4_实验结果展示/原视频/person_A_original.mp4
6. 4_实验结果展示/换脸结果视频/swapped_result.mp4
7. 4_实验结果展示/换脸结果视频/metrics_summary.json
8. 4_实验结果展示/换脸结果视频/可视化分析/*.png
9. 3_实验报告论文/基于深度学习的人脸替换研究分析.docx
10. 3_实验报告论文/基于深度学习的人脸替换研究分析.pdf

注意：
- buffalo_l.zip 和 inswapper_128.onnx 文件较大，是否提交要看课程要求。
- 如果不提交模型文件，README 中要说明模型文件需要自行下载并放到项目根目录。
