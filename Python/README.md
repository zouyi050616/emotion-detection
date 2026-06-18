# 人脸表情识别代码说明

本文件夹存放《机器视觉》大作业的代码部分。当前实现路线为高准确率优先：

```text
OpenCV YuNet 人脸检测
+ RAF-DB 表情数据集
+ ConvNeXt-Small ImageNet 预训练模型微调
+ OpenCV 摄像头实时表情识别
```

所有代码文件放在 `Python` 文件夹中，所有运行输出保存到 `Outputs` 文件夹中。

当前默认推理模型为：

```text
Outputs/models/convnext_small_val_acc_wsqrt_light.pth
```

## 技术路线

本项目采用“自行训练模型”的加分路线：

- 使用 OpenCV YuNet 完成人脸检测。
- 使用 RAF-DB 作为优先训练数据集。
- 使用 PyTorch 加载 ImageNet 预训练的 ConvNeXt-Small，并在 RAF-DB 上微调。
- 训练时同时记录 accuracy、macro-F1 和 balanced accuracy。
- 当前优化重点是通过可控对照实验提升总体正确率，不再默认叠加 MixUp/CutMix/Focal Loss。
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

### 1. 推荐训练对照实验

不要一次叠加太多技巧。建议先跑三个对照实验，比较 `test accuracy`、`macro-F1` 和混淆矩阵。

实验 A：复现 Tiny 基线

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py \
  --architecture convnext_tiny \
  --epochs-head 5 \
  --epochs-finetune 25 \
  --batch-size 32 \
  --save-metric val_acc \
  --model-out Outputs/models/convnext_tiny_recheck.pth \
  --report-prefix convnext_tiny_recheck
```

实验 B：ConvNeXt-Small + 轻量增强 + 不使用类别权重

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py \
  --architecture convnext_small \
  --epochs-head 5 \
  --epochs-finetune 30 \
  --batch-size 16 \
  --lr-finetune 5e-6 \
  --save-metric val_acc \
  --augment-strength light \
  --no-class-weights \
  --model-out Outputs/models/convnext_small_val_acc_noweight_light.pth \
  --report-prefix convnext_small_val_acc_noweight_light
```

实验 C：ConvNeXt-Small + 轻量增强 + 平方根类别权重（最终使用）

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py \
  --architecture convnext_small \
  --epochs-head 5 \
  --epochs-finetune 30 \
  --batch-size 16 \
  --lr-finetune 5e-6 \
  --save-metric val_acc \
  --augment-strength light \
  --class-weight-power 0.5 \
  --model-out Outputs/models/convnext_small_val_acc_wsqrt_light.pth \
  --report-prefix convnext_small_val_acc_wsqrt_light
```

说明：

- 当前不建议默认使用 `MixUp/CutMix/Focal Loss/WeightedRandomSampler`，因为上一轮实验显示它们会让模型过度预测 `disgust`，总体正确率下降。
- `--class-weight-power 1.0` 是完整反频率权重，容易过度放大小类别。
- `--class-weight-power 0.5` 是平方根反频率权重，是更温和的折中。
- `--class-weight-power 0.0` 等价于类别权重全为 1。
- `--augment-strength light` 会保留轻微裁剪、翻转、旋转和亮度扰动，但去掉随机擦除等较强增强。

### 2. ConvNeXt-Small 图片识别

训练完成后，图片识别默认加载表现最好的 ConvNeXt-Small 模型。静态图片可以打开 TTA。

合照测试：

```bash
conda run -n opencv_env python Python/predict_image.py \
  --input Outputs/test_images/合照 \
  --out-dir Outputs/predictions/ConvNeXt-Small_photos_yunet_tta_thr0.60 \
  --score-threshold 0.60 \
  --face-margin 0.08 \
  --tta \
  --confidence-threshold 0.55 \
  --fallback-label neutral
```

RAF-DB 单人脸测试图：

```bash
conda run -n opencv_env python Python/predict_image.py \
  --input Outputs/test_images/convnext_tiny_rafdb_clear_success_images \
  --out-dir Outputs/predictions/ConvNeXt-Small_rafdb_clear_success_images_yunet_tta_thr0.60 \
  --score-threshold 0.60 \
  --face-margin 0.08 \
  --tta \
  --confidence-threshold 0.55 \
  --fallback-label neutral
```

说明：

- 默认 `--classifier convnext`，并默认加载 `Outputs/models/convnext_small_val_acc_wsqrt_light.pth`。
- YuNet 负责人脸检测。
- ConvNeXt-Small 负责表情分类。
- `--tta` 会对原图和水平翻转图做概率平均，适合静态图片，实时摄像头不建议默认开启。
- 低置信度结果可显示为 `neutral`，减少合照中不确定表情被误显示为 `angry`、`disgust`。


### 3. 摄像头实时识别

实时视频默认加载 ConvNeXt-Small 推荐模型，并启用连续帧平滑和低置信度回退：

```bash
conda run -n opencv_env python Python/realtime_camera.py \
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

推荐先跑实验 B 或实验 C，不要默认启用 MixUp/CutMix：

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py --architecture convnext_small --epochs-head 5 --epochs-finetune 30 --batch-size 16 --lr-finetune 5e-6 --save-metric val_acc --augment-strength light --class-weight-power 0.5 --model-out Outputs/models/convnext_small_val_acc_wsqrt_light.pth --report-prefix convnext_small_val_acc_wsqrt_light
```

训练策略：

1. 加载 ImageNet 预训练的 ConvNeXt-Small。
2. 替换最后分类层为 7 类表情。
3. 第一阶段冻结主干，只训练分类头。
4. 第二阶段解冻全模型，用小学习率微调。
5. 使用轻量随机裁剪、水平翻转、亮度/对比度扰动和轻微旋转等数据增强。
6. 可用 `--class-weight-power` 控制类别权重强度，避免过度放大 `fear/disgust`。
7. 默认按 `val_acc` 保存最佳模型，优先提高总体正确率。
8. 如果要照顾小类别，再单独跑 `--save-metric val_macro_f1` 作为对照，不要直接替代 accuracy 版本。

推荐训练输出：

```text
Outputs/models/convnext_small_val_acc_wsqrt_light.pth
Outputs/training_reports/convnext_small_val_acc_wsqrt_light_training_report.json
Outputs/training_reports/convnext_small_val_acc_wsqrt_light_training_history.png
```

其中：

- `convnext_small_val_acc_wsqrt_light.pth` 是推荐先测试的高总体正确率模型。
- `convnext_small_val_acc_wsqrt_light_training_report.json` 保存准确率、macro-F1、balanced accuracy、分类报告和混淆矩阵。
- `convnext_small_val_acc_wsqrt_light_training_history.png` 保存训练/验证损失、准确率和验证指标曲线。

如果机器显存或内存压力较大，可以退回 ConvNeXt-Tiny：

```bash
conda run -n opencv_env python Python/train_convnext_rafdb.py --architecture convnext_tiny --epochs-head 5 --epochs-finetune 25 --batch-size 32 --model-out Outputs/models/convnext_tiny_rafdb.pth --report-prefix convnext_tiny
```

不建议继续优先使用 `WeightedRandomSampler + Focal Loss + MixUp/CutMix` 作为主路线，因为当前实验里它们没有提升整体准确率，反而增加了 `disgust` 误判。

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

训练好模型后运行。默认使用实验中表现最好的 ConvNeXt-Small 模型，并对静态图片启用 TTA。

合照测试：

```bash
conda run -n opencv_env python Python/predict_image.py \
  --input Outputs/test_images/合照 \
  --out-dir Outputs/predictions/ConvNeXt-Small_photos_yunet_tta_thr0.60 \
  --score-threshold 0.60 \
  --face-margin 0.08 \
  --tta \
  --confidence-threshold 0.55 \
  --fallback-label neutral
```

RAF-DB 单人脸测试图：

```bash
conda run -n opencv_env python Python/predict_image.py \
  --input Outputs/test_images/convnext_tiny_rafdb_clear_success_images \
  --out-dir Outputs/predictions/ConvNeXt-Small_rafdb_clear_success_images_yunet_tta_thr0.60 \
  --score-threshold 0.60 \
  --face-margin 0.08 \
  --tta \
  --confidence-threshold 0.55 \
  --fallback-label neutral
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

- 直接运行 `predict_image.py`，默认就是 `--classifier convnext` 和推荐的 ConvNeXt-Small 权重。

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
3. 每张脸裁剪后输入表情分类模型，默认使用 ConvNeXt-Small，也可以通过 `--classifier cnn` 切换为 CNN。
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

- `predict_image.py` 和 `realtime_camera.py` 默认加载 `Outputs/models/convnext_small_val_acc_wsqrt_light.pth`；只有做对比实验时才需要通过 `--model` 指定其他权重。
- 首次使用 YuNet 时，`yunet_detector.py` 会自动下载 `face_detection_yunet_2023mar.onnx` 到 `Outputs/yunet`。
- 如果 RAF-DB 暂时无法获取，可以保留 FER2013/FERPlus 作为备选，但最终高准确率路线优先 RAF-DB。
