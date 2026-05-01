视频人脸替换实验代码说明

一、实验目标
本实验实现基于 InsightFace 的视频人脸替换流程：给定一张目标人脸图片和一段原视频，检测视频中的目标人脸，并将其替换为目标身份。

二、目录约定
- 4_实验结果展示/目标人脸/target_face.jpg：要替换成的人脸图片。
- 4_实验结果展示/原视频/source_video.mp4：待处理的原始视频。
- 4_实验结果展示/换脸结果视频/swapped_result.mp4：输出结果视频。
- 2_实验代码/face_swap_demo.py：主实验脚本。

三、安装依赖
建议先创建虚拟环境，再安装依赖：

python -m pip install -r requirements.txt

四、准备模型
InsightFace 的人脸检测模型 buffalo_l 会在首次运行时自动下载到本机缓存。

真正执行换脸还需要准备 inswapper_128.onnx，并在运行时通过 --swapper-model 指定路径。该模型文件通常需要自行从课程允许的渠道或 InsightFace 相关资源中准备。

五、运行方式
先运行检测预览，确认视频和人脸素材可以被正常识别：

python face_swap_demo.py --max-frames 100

如果已经准备好换脸模型：

python face_swap_demo.py --swapper-model "D:/models/inswapper_128.onnx"

也可以指定自己的素材路径：

python face_swap_demo.py --source-face "../4_实验结果展示/目标人脸/target_face.jpg" --target-video "../4_实验结果展示/原视频/source_video.mp4" --output "../4_实验结果展示/换脸结果视频/swapped_result.mp4" --swapper-model "D:/models/inswapper_128.onnx"

六、论文可写的实验流程
1. 输入目标人脸图像和待处理视频。
2. 使用 InsightFace 检测源图像和视频帧中的人脸。
3. 提取源人脸身份特征。
4. 对视频帧中的目标人脸区域进行身份替换。
5. 将处理后的帧重新编码为输出视频。
6. 从视觉效果、身份相似度、清晰度、遮挡和光照适应性等角度分析结果。
