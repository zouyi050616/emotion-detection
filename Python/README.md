# 人脸表情识别代码说明

本文件夹存放《机器视觉》大作业的代码部分。

## 技术路线

本项目采用“自行训练模型”的加分路线：

- 使用 OpenCV 完成图像读取、人脸检测、摄像头采集、识别结果绘制和图片保存。
- 使用 PyTorch 搭建并训练 CNN 表情分类模型。
- 所有代码文件都放在 `Python` 文件夹中。
- 所有运行输出都保存到 `Outputs` 文件夹中。

指导书中的 dlib 方案主要是“68 点人脸关键点 + 规则判断”的方法，本项目不依赖 dlib。这里使用 CNN 从有标签的人脸表情数据中学习分类特征，更适合体现“自行训练模型”。

## 环境使用

使用已经配置好的 conda 环境：

```bash
conda activate opencv_env
```

如需查看依赖，可参考：

```bash
Python/requirements.txt
```

## 训练数据格式

推荐的数据集目录格式如下：

```text
Outputs/dataset/fer2013_imagefolder/
  train/
    angry/*.png
    happy/*.png
    sad/*.png
    surprise/*.png
    neutral/*.png
    ...
  val/
    angry/*.png
    happy/*.png
    ...
  test/
    angry/*.png
    happy/*.png
    ...
```

如果使用 FER2013 的 CSV 文件，可以先转换成图片文件夹格式：

```bash
conda run -n opencv_env python Python/prepare_fer2013_csv.py --csv /path/to/fer2013.csv
```

转换后的数据默认保存到：

```text
Outputs/dataset/fer2013_imagefolder
```

## 训练模型

运行：

```bash
conda run -n opencv_env python Python/train_emotion_cnn.py --epochs 25 --batch-size 64
```

训练完成后会生成：

```text
Outputs/models/emotion_cnn.pth
Outputs/training_reports/training_report.json
Outputs/training_reports/training_history.png
```

其中：

- `emotion_cnn.pth` 是训练好的表情识别模型。
- `training_report.json` 记录训练参数、类别、准确率等结果。
- `training_history.png` 是训练损失和准确率曲线图。

## 下载公开测试图片

运行：

```bash
conda run -n opencv_env python Python/download_test_images.py
```

测试图片默认保存到：

```text
Outputs/test_images
```

其中包含单人脸图片和多人脸图片，后续可以用于报告中的识别效果展示。

## 对图片进行表情识别

训练好模型后运行：

```bash
conda run -n opencv_env python Python/predict_image.py --input Outputs/test_images
```

识别后的图片和结果信息默认保存到：

```text
Outputs/predictions
```

输出内容包括：

- 带有人脸框和表情标签的结果图。
- `prediction_results.json`，记录每张图检测到的人脸位置、预测表情和置信度。

## 摄像头采集图片

运行：

```bash
conda run -n opencv_env python Python/capture_camera.py
```

打开摄像头后：

- 按 `s` 保存当前画面。
- 按 `q` 退出程序。

采集到的图片默认保存到：

```text
Outputs/captured_images
```

## 建议运行顺序

1. 准备或下载 FER2013 数据集。
2. 如果是 CSV 格式，先运行 `prepare_fer2013_csv.py` 转换数据。
3. 运行 `train_emotion_cnn.py` 训练模型。
4. 运行 `download_test_images.py` 下载公开测试图。
5. 运行 `predict_image.py` 生成识别结果图。
6. 如需体现 OpenCV 摄像头采集，再运行 `capture_camera.py` 保存自采集图片。

## 注意事项

- 训练前必须先准备好训练数据，否则无法生成模型。
- `predict_image.py` 需要在训练完成并生成 `Outputs/models/emotion_cnn.pth` 后运行。
- 多人脸测试图已经放在 `Outputs/test_images`，可用于满足“其中一组照片中的人脸不少于 3 个”的作业要求。
- 最终写报告时，可以把训练曲线、测试原图、识别结果图和关键代码说明加入报告正文。
