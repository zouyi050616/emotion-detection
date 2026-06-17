# 人脸表情识别代码说明

本文件夹存放《机器视觉》大作业的代码部分。当前实现路线为高准确率优先：

```text
OpenCV YuNet 人脸检测
+ RAF-DB 表情数据集
+ ConvNeXt-Small ImageNet 预训练模型微调
+ OpenCV 摄像头实时表情识别
```

所有代码文件放在 `Python` 文件夹中，所有运行输出保存到 `Outputs` 文件夹中。

## 技术路线

本项目采用“自行训练模型”的加分路线：

- 使用 OpenCV YuNet 完成人脸检测。
- 使用 RAF-DB 作为优先训练数据集。
- 使用 PyTorch 加载 ImageNet 预训练的 ConvNeXt-Small，并在 RAF-DB 上微调。
- 训练时同时记录 accuracy、macro-F1 和 balanced accuracy，默认按 macro-F1 保存最佳模型。
- 支持静态图片中的多人脸表情识别。
- 支持摄像头视频流中的实时多人脸表情识别。
- 使用连续帧概率平滑，减少实时识别时表情标签跳动。

指导书中的 dlib 方案是“68 点人脸关键点 + 几何规则判断”，实现简单，但准确率上限较低。本项目不依赖 dlib，而是采用深度学习表情分类模型，更适合体现“自行训练模型”。

## 环境

使用已有 conda 环境：

```bash
conda activate opencv_env
```

依赖文件：

```text
Python/requirements.txt
```

## 常用启动命令速查

下面这些命令都在项目根目录 `/Users/zou/Documents/python/face` 下运行。

### 1. ConvNeXt-Small 推荐训练

推荐先训练更强的 ConvNeXt-Small，并按 `val_macro_f1` 保存最佳模型：

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py \
  --architecture convnext_small \
  --epochs-head 5 \
  --epochs-finetune 30 \
  --batch-size 16 \
  --lr-finetune 5e-6 \
  --save-metric val_macro_f1 \
  --mixup-alpha 0.1 \
  --cutmix-alpha 0.2 \
  --mix-prob 0.35
```

输出模型默认保存为：

```text
Outputs/models/convnext_small_rafdb_macro_f1.pth
```

训练完成后，`predict_image.py` 和 `realtime_camera.py` 的 ConvNeXt 默认权重也指向这个模型。旧的 Tiny 模型仍可通过 `--model Outputs/models/convnext_tiny_rafdb.pth` 手动指定。

### 2. ConvNeXt-Small 图片识别

训练完成后，使用新模型识别图片。静态图片建议打开 TTA：

```bash
conda run -n opencv_env python Python/predict_image.py \
  --classifier convnext \
  --input Outputs/test_images/合照 \
  --model Outputs/models/convnext_small_rafdb_macro_f1.pth \
  --out-dir Outputs/predictions/ConvNeXt-Small_photos_yunet_tta_thr0.60 \
  --score-threshold 0.60 \
  --face-margin 0.08 \
  --tta \
  --confidence-threshold 0.55 \
  --fallback-label neutral
```

说明：

- 默认 `--classifier convnext`，所以这一项也可以省略。
- YuNet 负责人脸检测。
- ConvNeXt-Small 负责表情分类。
- `--tta` 会对原图和水平翻转图做概率平均，适合静态图片，实时摄像头不建议默认开启。
- 低置信度结果可显示为 `neutral`，减少合照中不确定表情被误显示为 `angry`、`disgust`。


### 3. 摄像头实时识别

实时视频建议指定 ConvNeXt-Small 模型，并启用连续帧平滑和低置信度回退：

```bash
conda run -n opencv_env python Python/realtime_camera.py \
  --model Outputs/models/convnext_small_rafdb_macro_f1.pth \
  --confidence-threshold 0.40 \
  --smooth-window 5 \
  --face-margin 0.0
```

如果想用 CNN 做实时摄像头识别，可运行：

```bash
conda run -n opencv_env python Python/realtime_camera.py \
  --classifier cnn \
  --score-threshold 0.60 \
  --face-margin 0.08
```
修改置信度
```bash
conda run -n opencv_env python Python/realtime_camera.py --confidence-threshold 0.40 --smooth-window 5 --face-margin 0.0   
```
                            


如果摄像头不是默认编号：

```bash
conda run -n opencv_env python Python/realtime_camera.py --camera-index 1
```

### 4. 单纯摄像头采集

只采集图片、不做表情识别：

```bash
conda run -n opencv_env python Python/capture_camera.py
```

## 主要文件

```text
Python/
  config.py                  全局路径、标签、默认模型配置
  yunet_detector.py           OpenCV YuNet 人脸检测封装，自动下载 YuNet ONNX
  prepare_rafdb.py            整理 RAF-DB 数据集
  train_convnext_rafdb.py     微调 ConvNeXt-Tiny / ConvNeXt-Small 表情识别模型
  emotion_predictor.py        加载 ConvNeXt 或 CNN 并预测单张人脸表情
  predict_image.py            图片/文件夹多人脸表情识别
  realtime_camera.py          摄像头实时多人脸表情识别
  capture_camera.py           单纯摄像头采集图片
  download_test_images.py     下载公开测试图片
  prepare_fer2013_csv.py      FER2013 备用转换脚本
```

## 表情类别

模型输出 7 类表情：

```text
angry      愤怒
disgust    厌恶
fear       恐惧
happy      高兴
sad        悲伤
surprise   惊讶
neutral    自然
```

识别画面中默认显示英文标签，因为 OpenCV 的 `putText` 对中文支持不好。

## 第一步：准备 RAF-DB 数据集

优先使用 RAF-DB。RAF-DB 原始目录通常包含：

```text
basic/
  EmoLabel/list_patition_label.txt
  Image/original/
  Image/aligned/
```

整理数据：

```bash
conda run -n opencv_env python Python/prepare_rafdb.py --raf-root /path/to/RAF-DB
```

默认输出到：

```text
Outputs/dataset/rafdb/
  train/
    angry/
    disgust/
    fear/
    happy/
    sad/
    surprise/
    neutral/
  val/
    ...
  test/
    ...
```

脚本默认优先使用 `Image/aligned` 中的对齐人脸图。如果需要复制图片而不是创建软链接，可加：

```bash
conda run -n opencv_env python Python/prepare_rafdb.py --raf-root /path/to/RAF-DB --copy
```

## 第二步：训练 ConvNeXt-Small 表情识别模型

推荐训练：

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py --architecture convnext_small --epochs-head 5 --epochs-finetune 30 --batch-size 16 --lr-finetune 5e-6 --save-metric val_macro_f1 --mixup-alpha 0.1 --cutmix-alpha 0.2 --mix-prob 0.35
```

训练策略：

1. 加载 ImageNet 预训练的 ConvNeXt-Small。
2. 替换最后分类层为 7 类表情。
3. 第一阶段冻结主干，只训练分类头。
4. 第二阶段解冻全模型，用小学习率微调。
5. 使用随机裁剪、水平翻转、亮度/对比度扰动、轻微旋转、随机擦除等数据增强。
6. 可选使用轻量 MixUp / CutMix，提升模型泛化能力。
7. 默认按 `val_macro_f1` 保存最佳模型，避免模型只偏向 `happy`、`neutral` 等大类别。

推荐训练输出：

```text
Outputs/models/convnext_small_rafdb_macro_f1.pth
Outputs/training_reports/convnext_small_macro_f1_training_report.json
Outputs/training_reports/convnext_small_macro_f1_training_history.png
```

其中：

- `convnext_small_rafdb_macro_f1.pth` 是推荐用于图片识别和实时识别的模型。
- `convnext_small_macro_f1_training_report.json` 保存准确率、macro-F1、balanced accuracy、分类报告和混淆矩阵。
- `convnext_small_macro_f1_training_history.png` 保存训练/验证损失、准确率和验证指标曲线。

如果机器显存或内存压力较大，可以退回 ConvNeXt-Tiny：

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py --architecture convnext_tiny --epochs-head 5 --epochs-finetune 25 --batch-size 32 --model-out Outputs/models/convnext_tiny_rafdb.pth --report-prefix convnext_tiny
```

不建议继续优先使用 `WeightedRandomSampler + Focal Loss` 作为主路线，因为当前 optimized 报告里它没有明显提升整体准确率和 macro-F1。

## 第三步：下载公开测试图片

运行：

```bash
conda run -n opencv_env python Python/download_test_images.py
```

默认输出到：

```text
Outputs/test_images
```

其中包含单人脸图片和多人脸图片，可用于报告中的识别效果展示。

## 第四步：图片表情识别

训练好模型后运行。推荐指定 ConvNeXt-Small 模型，并对静态图片启用 TTA：

```bash
conda run -n opencv_env python Python/predict_image.py --input Outputs/test_images --model Outputs/models/convnext_small_rafdb_macro_f1.pth --tta
```

识别流程：

1. 使用 OpenCV YuNet 检测图片中的所有人脸。
2. 对每个人脸框四周扩边裁剪。
3. 将人脸输入 ConvNeXt-Small 表情分类模型。
4. 在原图上绘制人脸框、表情类别和置信度。

`predict_image.py` 支持两种分类器：

```text
--classifier convnext   默认使用 ConvNeXt 类模型，可通过 --model 指定权重
--classifier cnn        使用 Outputs/models/emotion_cnn.pth
```

推荐使用方式：

- 使用 `--classifier convnext`。

默认输出到：

```text
Outputs/predictions
```

输出内容：

- 带有人脸框和表情标签的结果图。
- `prediction_results.json`，记录每张图中每张脸的位置、检测置信度、表情类别和分类置信度。

如果 YuNet 检测过严或过松，可以调节：

```bash
conda run -n opencv_env python Python/predict_image.py --input Outputs/test_images --score-threshold 0.65
```

`--score-threshold` 越高，误检越少，但漏检可能增加。

## 第五步：摄像头实时表情识别

运行：

```bash
conda run -n opencv_env python Python/realtime_camera.py
```
修改置信度，窗口平滑参数
```bash
conda run -n opencv_env python Python/realtime_camera.py --confidence-threshold 0.40 --smooth-window 5 --face-margin 0.0
```


实时流程：

1. OpenCV 打开摄像头。
2. 每帧使用 YuNet 检测人脸。
3. 每张脸裁剪后输入表情分类模型，推荐使用 ConvNeXt-Small，也可以通过 `--classifier cnn` 切换为 CNN。
4. 对最近若干帧的分类概率做平均平滑，减少标签跳动。
5. 实时显示人脸框、表情类别和置信度。

按键：

- 按 `s` 保存当前识别画面。
- 按 `q` 退出程序。

默认保存到：

```text
Outputs/realtime_captures
```

如果摄像头不是默认编号，可指定：

```bash
conda run -n opencv_env python Python/realtime_camera.py --camera-index 1
```

如果实时画面中人脸较小、光照复杂，可以尝试 CNN 版本：

```bash
conda run -n opencv_env python Python/realtime_camera.py \
  --classifier cnn \
  --score-threshold 0.60 \
  --face-margin 0.08
```

## 单纯摄像头采集

如果只需要用 OpenCV 采集原始图片，可运行：

```bash
conda run -n opencv_env python Python/capture_camera.py
```

按 `s` 保存，按 `q` 退出。图片保存到：

```text
Outputs/captured_images
```

## 建议运行顺序

1. 下载或准备 RAF-DB 数据集。
2. 运行 `prepare_rafdb.py` 整理数据。
3. 运行 `train_convnext_rafdb.py` 微调 ConvNeXt-Small。
4. 运行 `download_test_images.py` 下载公开测试图。
5. 运行 `predict_image.py` 生成图片识别结果。
6. 运行 `realtime_camera.py` 测试实时摄像头表情识别。
7. 测试满意后，再开始写报告和整理打包结构。

## 注意事项

- `predict_image.py` 和 `realtime_camera.py` 推荐先训练出 `Outputs/models/convnext_small_rafdb_macro_f1.pth`，再通过 `--model` 指定该权重。
- 首次使用 YuNet 时，`yunet_detector.py` 会自动下载 `face_detection_yunet_2023mar.onnx` 到 `Outputs/yunet`。
- 如果 RAF-DB 暂时无法获取，可以保留 FER2013/FERPlus 作为备选，但最终高准确率路线优先 RAF-DB。
