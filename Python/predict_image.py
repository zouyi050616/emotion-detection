import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2

from config import DEFAULT_MODEL_PATH, IMAGE_EXTENSIONS, MODEL_DIR, PREDICTION_DIR, ensure_output_dirs
from emotion_predictor import CnnEmotionPredictor, EmotionPredictor
from yunet_detector import YuNetFaceDetector, aligned_square_crop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect faces with YuNet and predict facial expressions.")
    parser.add_argument("--input", required=True, type=Path, help="Image file or directory.")  # 指定待识别的单张图片或图片文件夹。
    parser.add_argument("--classifier", choices=("convnext", "cnn"), default="convnext")  # 选择表情分类模型，默认使用 ConvNeXt。
    parser.add_argument("--model", type=Path, default=None)  # 指定自定义模型权重路径，不指定时使用默认模型。
    parser.add_argument("--out-dir", type=Path, default=PREDICTION_DIR)  # 设置标注后图片和结果文件的输出目录。
    parser.add_argument("--score-threshold", type=float, default=0.75)  # 设置 YuNet 人脸检测的最低置信度。
    parser.add_argument("--nms-threshold", type=float, default=0.3)  # 设置非极大值抑制阈值，用于去除重复人脸框。
    parser.add_argument("--face-margin", type=float, default=0.20)  # 裁剪人脸时额外保留周围区域，避免表情信息被截断。
    parser.add_argument("--confidence-threshold", type=float, default=0.0)  # 表情置信度低于该值时显示备用标签。
    parser.add_argument("--fallback-label", default="neutral")  # 低置信度时显示的默认表情标签。
    parser.add_argument("--tta", action="store_true", help="Use horizontal-flip test-time augmentation for ConvNeXt.")
    parser.add_argument(
        "--min-input-side",
        type=int,
        default=0,
        help="Skip images whose shorter side is smaller than this many pixels.",
    )  # 可跳过分辨率过低的图片，避免小图识别效果不稳定。
    return parser.parse_args()


def build_predictor(args: argparse.Namespace):
    if args.classifier == "cnn":
        return CnnEmotionPredictor(args.model or MODEL_DIR / "emotion_cnn.pth")  # 加载传统 CNN 表情识别模型。
    return EmotionPredictor(args.model or DEFAULT_MODEL_PATH)  # 默认加载配置中的 ConvNeXt 表情识别模型。


def image_paths(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]  # 如果输入是单张图片，则直接返回该图片路径。
    return sorted(
        path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )  # 如果输入是文件夹，则递归收集所有支持格式的图片。


def is_large_enough(image_path: Path, min_input_side: int) -> bool:
    if min_input_side <= 0:
        return True  # 未设置最小尺寸限制时，所有图片都参与识别。

    image = cv2.imread(str(image_path))  # 读取图片以获取其宽高。
    if image is None:
        return True  # 图片读取失败时不在此处跳过，后续识别阶段会给出明确错误。

    height, width = image.shape[:2]  # 取得图片高度和宽度。
    return min(height, width) >= min_input_side  # 判断图片短边是否达到最小尺寸要求。


def annotate_image(
    image_path: Path,
    predictor: EmotionPredictor,
    detector: YuNetFaceDetector,
    args: argparse.Namespace,
) -> Dict:
    image = cv2.imread(str(image_path))  # 使用 OpenCV 读取待识别图片。
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image_height, image_width = image.shape[:2]  # 保存图片尺寸，用于后续调整文字显示位置。
    faces = detector.detect(image)  # 使用 YuNet 在静态图片中检测所有人脸。
    detections = []

    for face_index, face in enumerate(faces):
        face_crop = aligned_square_crop(image, face, margin=args.face_margin)  # 根据人脸框裁剪正方形人脸区域。
        if face_crop.size == 0:
            continue

        if args.tta and hasattr(predictor, "predict_bgr_tta"):
            label, confidence, probabilities = predictor.predict_bgr_tta(face_crop)  # 使用原图和水平翻转图的平均概率预测表情。
        else:
            label, confidence, probabilities = predictor.predict_bgr(face_crop)  # 将人脸区域输入模型，预测表情类别和概率。
        raw_label = label  # 保存模型原始预测标签。
        low_confidence = args.confidence_threshold > 0 and confidence < args.confidence_threshold  # 判断表情预测是否低于置信度阈值。
        display_label = args.fallback_label if low_confidence else raw_label  # 低置信度时显示 neutral，降低误判影响。

        color = (0, 180, 255) if low_confidence else (40, 190, 40)  # 低置信度用黄色，高置信度用绿色显示。
        cv2.rectangle(image, (face.x, face.y), (face.x + face.w, face.y + face.h), color, 2)  # 在原图上绘制人脸检测框。
        text = f"{display_label} {confidence:.2f}"  # 组合显示文本：表情标签 + 置信度。
        font_scale = 0.75  # 设置文字初始大小。
        thickness = 2  # 设置文字初始粗细。
        max_text_width = max(40, image_width - face.x - 2)  # 计算从人脸框左侧到图片右边界的最大可用宽度。
        while font_scale > 0.4:
            text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]
            if text_width <= max_text_width:
                break
            font_scale -= 0.05  # 如果文字超出图片边界，就逐步缩小字体。
        if font_scale < 0.55:
            thickness = 1  # 字体较小时降低线条粗细，使显示更清晰。
        text_y = face.y - 8 if face.y >= 32 else min(image_height - 8, face.y + 24)  # 根据人脸位置决定文字显示在人脸框上方或下方。
        cv2.putText(image, text, (face.x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)  # 在图片上写入识别结果。

        detections.append(
            {
                "face_index": face_index,  # 当前人脸在图片中的序号。
                "box_xywh": [face.x, face.y, face.w, face.h],  # 人脸框位置，格式为 x、y、宽、高。
                "face_score": face.score,  # YuNet 人脸检测置信度。
                "label": display_label,  # 最终显示在图片上的表情标签。
                "raw_label": raw_label,  # 模型原始预测表情标签。
                "confidence": confidence,  # 模型对该表情类别的置信度。
                "low_confidence": low_confidence,  # 是否触发低置信度回退。
                "probabilities": dict(zip(predictor.class_names, probabilities)),  # 保存 7 类表情各自的预测概率。
            }
        )  # 将当前人脸的检测和识别结果加入结果列表。

    output_path = args.out_dir / f"{image_path.stem}_pred{image_path.suffix}"  # 生成带识别标注图片的输出路径。
    cv2.imwrite(str(output_path), image)  # 保存画好人脸框和表情标签的图片。
    return {"input": str(image_path), "output": str(output_path), "detections": detections}  # 返回该图片的完整识别结果。


def main() -> None:
    args = parse_args()  # 读取命令行参数。
    ensure_output_dirs()  # 确保项目输出目录存在。
    args.out_dir.mkdir(parents=True, exist_ok=True)  # 若预测输出目录不存在，则自动创建。

    predictor = build_predictor(args)  # 初始化表情分类器，用于把人脸图像判断为 7 类表情之一。
    detector = YuNetFaceDetector(score_threshold=args.score_threshold, nms_threshold=args.nms_threshold)  # 初始化 YuNet 人脸检测器。

    results = []
    paths = image_paths(args.input)  # 获取所有待识别图片路径。
    skipped_small = []
    if args.min_input_side > 0:
        kept_paths = []
        for path in paths:
            if is_large_enough(path, args.min_input_side):
                kept_paths.append(path)  # 保留尺寸符合要求的图片。
            else:
                skipped_small.append(path)  # 记录因尺寸过小而跳过的图片。
        paths = kept_paths  # 用筛选后的图片列表替换原列表。

    for path in paths:
        result = annotate_image(path, predictor, detector, args)  # 对单张图片执行人脸检测、表情识别和结果标注。
        results.append(result)  # 保存该图片的识别结果。
        print(f"{path.name}: {len(result['detections'])} face(s) -> {result['output']}")

    if skipped_small:
        print(f"Skipped {len(skipped_small)} image(s) with shorter side < {args.min_input_side}px.")

    result_path = args.out_dir / "prediction_results.json"  # 设置 JSON 结果文件路径。
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")  # 将全部图片的识别结果保存为 JSON 文件。
    print(f"Prediction metadata saved to {result_path}")


if __name__ == "__main__":
    main()  # 程序入口：直接运行该文件时启动静态图片人脸表情识别。
