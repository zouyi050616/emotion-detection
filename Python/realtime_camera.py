import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, List

import cv2
import numpy as np

from config import DEFAULT_MODEL_PATH, MODEL_DIR, REALTIME_CAPTURE_DIR, ensure_output_dirs
from emotion_predictor import CnnEmotionPredictor, EmotionPredictor
from yunet_detector import YuNetFaceDetector, aligned_square_crop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time facial-expression recognition from camera video.")
    parser.add_argument("--camera-index", type=int, default=0)  # 设置摄像头编号，0 表示默认摄像头。
    parser.add_argument("--classifier", choices=("convnext", "cnn"), default="convnext")  # 选择表情分类模型。
    parser.add_argument("--model", type=Path, default=None)  # 指定自定义模型权重路径，不指定时使用默认模型。
    parser.add_argument("--out-dir", type=Path, default=REALTIME_CAPTURE_DIR)  # 设置按 s 键保存截图的目录。
    parser.add_argument("--score-threshold", type=float, default=0.75)  # 设置 YuNet 人脸检测的最低置信度。
    parser.add_argument("--nms-threshold", type=float, default=0.3)  # 设置非极大值抑制阈值，用于去除重复人脸框。
    parser.add_argument("--face-margin", type=float, default=0.20)  # 裁剪人脸时额外保留周围区域，避免表情信息被截断。
    parser.add_argument("--smooth-window", type=int, default=8)  # 设置连续多少帧用于概率平滑。
    parser.add_argument("--confidence-threshold", type=float, default=0.55)  # 表情置信度低于该值时使用备用标签。
    parser.add_argument("--fallback-label", default="neutral")  # 低置信度时显示的默认表情标签。
    return parser.parse_args()


def build_predictor(args: argparse.Namespace):
    if args.classifier == "cnn":
        return CnnEmotionPredictor(args.model or MODEL_DIR / "emotion_cnn.pth")  # 加载传统 CNN 表情识别模型。
    return EmotionPredictor(args.model or DEFAULT_MODEL_PATH)  # 默认加载配置中的 ConvNeXt 表情识别模型。


def smooth_probs(history: Deque[np.ndarray], probs: List[float]) -> np.ndarray:
    history.append(np.array(probs, dtype=np.float32))  # 将当前帧的 7 类表情概率加入历史队列。
    return np.mean(np.stack(list(history), axis=0), axis=0)  # 对最近多帧概率求平均，减少识别结果跳动。


def main() -> None:
    args = parse_args()  # 读取命令行参数。
    ensure_output_dirs()  # 确保项目输出目录存在。
    args.out_dir.mkdir(parents=True, exist_ok=True)  # 若截图保存目录不存在，则自动创建。

    predictor = build_predictor(args)  # 初始化表情分类器，用于把人脸图像判断为 7 类表情之一。
    detector = YuNetFaceDetector(score_threshold=args.score_threshold, nms_threshold=args.nms_threshold)  # 初始化 YuNet 人脸检测器。
    histories: List[Deque[np.ndarray]] = [deque(maxlen=args.smooth_window) for _ in range(20)]  # 为最多 20 张人脸分别保存历史预测概率。

    cap = cv2.VideoCapture(args.camera_index)  # 打开指定编号的摄像头。
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    print("Real-time recognition is running. Press 's' to save a frame, 'q' to quit.")
    while True:
        ok, frame = cap.read()  # 从摄像头读取一帧图像。
        if not ok:
            print("Could not read frame.")
            break

        faces = detector.detect(frame)  # 在当前帧中检测所有人脸位置。
        for face_index, face in enumerate(faces[: len(histories)]):
            face_crop = aligned_square_crop(frame, face, margin=args.face_margin)  # 按人脸框裁剪出正方形人脸区域。
            if face_crop.size == 0:
                continue

            _, _, probs = predictor.predict_bgr(face_crop)  # 将人脸区域输入模型，得到各表情类别的预测概率。
            avg_probs = smooth_probs(histories[face_index], probs)  # 对当前人脸的连续多帧预测概率进行平滑。
            smooth_index = int(avg_probs.argmax())  # 取平均概率最大的类别作为最终表情类别。
            raw_label = predictor.class_names[smooth_index]  # 根据类别编号取得表情名称。
            smooth_confidence = float(avg_probs[smooth_index])  # 取得最终表情类别对应的置信度。
            low_confidence = smooth_confidence < args.confidence_threshold  # 判断模型是否对当前表情不够确定。
            smooth_label = args.fallback_label if low_confidence else raw_label  # 低置信度时显示 neutral，降低误判影响。

            color = (0, 180, 255) if low_confidence else (40, 190, 40)  # 低置信度用黄色，高置信度用绿色显示。
            cv2.rectangle(frame, (face.x, face.y), (face.x + face.w, face.y + face.h), color, 2)  # 在画面中绘制人脸检测框。
            text = f"{smooth_label} {smooth_confidence:.2f}"  # 组合显示文本：表情标签 + 置信度。
            cv2.putText(frame, text, (face.x, max(24, face.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)  # 在人脸框上方显示识别结果。
            cv2.putText(
                frame,
                f"face {face.score:.2f}",
                (face.x, face.y + face.h + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
            )  # 在人脸框下方显示人脸检测置信度。

        cv2.imshow(f"YuNet + {args.classifier} real-time expression recognition", frame)  # 显示带识别结果的视频画面。
        key = cv2.waitKey(1) & 0xFF  # 等待键盘输入，1 毫秒刷新一次画面。
        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 生成当前时间戳，避免保存文件重名。
            output_path = args.out_dir / f"realtime_{timestamp}.jpg"  # 拼接截图保存路径。
            cv2.imwrite(str(output_path), frame)  # 将当前识别画面保存为图片。
            print(f"Saved {output_path}")
        elif key == ord("q"):
            break  # 按 q 键退出实时识别循环。

    cap.release()  # 释放摄像头资源。
    cv2.destroyAllWindows()  # 关闭 OpenCV 创建的所有窗口。


if __name__ == "__main__":
    main()  # 程序入口：直接运行该文件时启动实时人脸表情识别。
