# tracker_demo.py

import cv2
import torch
from ultralytics import YOLO
from collections import defaultdict
import numpy as np

# 导入 DeepSORT 相关模块
# 确保 deep_sort_pytorch 文件夹在你的项目路径中
from deep_sort_pytorch.utils.parser import get_config
from deep_sort_pytorch.deep_sort import DeepSort

# --- 全局变量和配置 ---

# 视频输入和输出路径
VIDEO_PATH = 'input/test_video.mp4'
OUTPUT_PATH = 'output/output_video.avi'

# YOLOv8 模型路径
YOLO_MODEL_PATH = 'yolov8/yolov8s.pt'

# DeepSORT 配置文件和权重路径
DEEPSORT_CONFIG_PATH = 'deep_sort_pytorch/configs/deep_sort.yaml'

# 初始化轨迹数据结构
# defaultdict 会在访问一个不存在的键时，自动创建一个空列表
# 结构: {track_id: [(x1, y1), (x2, y2), ...]}
trajectory = defaultdict(list)

# --- 模型初始化 ---

# 检查是否有可用的 GPU，否则使用 CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"正在使用设备: {device}")

# 1. 初始化 YOLOv8 模型
try:
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_model.to(device)
    print("YOLOv8 模型加载成功。")
except Exception as e:
    print(f"错误: YOLOv8 模型加载失败: {e}")
    exit()

# 2. 初始化 DeepSORT 模型
try:
    cfg = get_config()
    cfg.merge_from_file(DEEPSORT_CONFIG_PATH)

    deepsort = DeepSort(
        cfg.DEEPSORT.REID_CKPT,
        max_dist=cfg.DEEPSORT.MAX_DIST,
        min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
        nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
        max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
        max_age=cfg.DEEPSORT.MAX_AGE,
        n_init=cfg.DEEPSORT.N_INIT,
        nn_budget=cfg.DEEPSORT.NN_BUDGET,
        use_cuda=True if device.type == 'cuda' else False
    )
    print("DeepSORT 模型加载成功。")
except Exception as e:
    print(f"错误: DeepSORT 模型加载失败: {e}")
    print("请确保 'deep_sort_pytorch' 文件夹与此脚本位于同一目录，")
    print("并且 ReID 权重 'ckpt.t7' 位于 'deep_sort_pytorch/deep_sort/deep/checkpoint/' 路径下。")
    exit()

# --- 视频处理 ---

# 打开视频文件
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"错误: 无法打开视频文件 {VIDEO_PATH}")
    exit()

# 获取视频的帧率、宽度和高度，用于设置视频输出
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# 设置视频写入器
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out_writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

print("开始处理视频...")
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("视频处理完成。")
        break

    frame_count += 1
    print(f"处理第 {frame_count} 帧...")

    # --- 目标检测 (YOLOv8) ---

    # 使用 YOLOv8 进行目标检测
    # 我们只关心常见的类别，如人(0), 汽车(2), 卡车(7)等。你可以根据需要调整 classes
    results = yolo_model(frame, classes=[0, 2, 7], verbose=False)

    #print(f"--- Frame {frame_count} ---")
    #print(f"DEBUG: YOLO检测到 {len(results[0].boxes)} 个原始目标。")

    # 从结果中提取边界框、置信度和类别
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())

            # 将边界框格式从 (x1, y1, x2, y2) 转换为 (x, y, w, h)
            # 这是 DeepSORT 需要的格式
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1

            detections.append(([x_center, y_center, width, height], conf, cls))

    #print(f"DEBUG: 准备传递给 DeepSORT 的目标有 {len(detections)} 个。")
    # --- 目标追踪 (DeepSORT) ---

    if len(detections) > 0:
        # 准备 DeepSORT 需要的数据格式
        bbox_xywh = np.array([det[0] for det in detections])
        confidences = np.array([det[1] for det in detections])
        classes = np.array([det[2] for det in detections])

        # 将检测结果传递给 DeepSORT 进行更新
        # outputs 的格式为: [x1, y1, x2, y2, track_id, class_id]
        outputs = deepsort.update(bbox_xywh, confidences, classes, frame)
    else:
        # 如果没有检测到任何物体，也需要调用deepsort.increment_ages()来更新追踪器的内部状态
        deepsort.increment_ages()
        outputs = []

    # --- 轨迹提取、位置预测与可视化 ---

    tracked_objects = outputs[0]
    #print(f"DEBUG: DeepSORT 返回了 {len(tracked_objects)} 个已追踪的目标。")
    #print(f"DEBUG: DeepSORT 的输出内容是: {tracked_objects}")

    if len(tracked_objects) > 0:
        for output in tracked_objects:
            x1, y1, x2, y2, class_id, track_id = output

            #print(f"{track_id},{class_id}\n")

            # 1. 绘制目标的边界框和ID
            color = (0, 255, 0)  # 绿色
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"ID: {track_id}", (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # 2. 轨迹提取与绘制
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # 将当前中心点添加到该ID的轨迹列表中
            trajectory[track_id].append((center_x, center_y))

            # 绘制该ID的所有历史轨迹点
            # 我们只保留最近的 N 个点以保持画面整洁
            max_trajectory_points = 30
            if len(trajectory[track_id]) > max_trajectory_points:
                trajectory[track_id] = trajectory[track_id][-max_trajectory_points:]

            points = np.array(trajectory[track_id], np.int32)
            points = points.reshape((-1, 1, 2))
            cv2.polylines(frame, [points], isClosed=False, color=(255, 0, 0), thickness=2)

            # 3. 位置预测与可视化 (使用 DeepSORT 内置的卡尔曼滤波器)
            # 从 DeepSORT 的 tracker 中获取对应 track_id 的卡尔曼滤波器状态
            for track in deepsort.tracker.tracks:
                #print(f"DEBUG: 正在比较 -> 外层ID: {track_id}({type(track_id)}), 内层ID: {track.track_id}({type(track.track_id)})")
                # 我们只对已确认的、且当前帧可见的、稳定的 track 进行预测
                if track.track_id == track_id:
                    #print(f"DEBUG: ID匹配成功! track_id = {track_id}")
                    if not track.is_confirmed() or track.time_since_update > 1:
                        break

                    # predict() 方法会返回卡尔曼滤波器预测的下一个状态 [cx, cy, a, h, vx, vy, va, vh]
                    # 其中 (cx, cy) 是中心点, a是宽高比, h是高度, vx, vy是速度
                    predicted_state = track.mean

                    # 预测下一帧的位置 (当前位置 + 当前速度)
                    # 这是一个简化的线性预测
                    predicted_x = int(predicted_state[0] + predicted_state[4])
                    predicted_y = int(predicted_state[1] + predicted_state[5])

                    # 绘制预测点
                    cv2.circle(frame, (predicted_x, predicted_y), 5, (0, 0, 255), -1)  # 红色圆点
                    cv2.putText(frame, "pred", (predicted_x + 5, predicted_y + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

                    # 你也可以画一条从当前点到预测点的线
                    cv2.line(frame, (center_x, center_y), (predicted_x, predicted_y), (0, 255, 255), 2)  # 黄色线

                    break  # 找到对应的 track 后就跳出循环

    # 显示结果帧
    cv2.imshow('YOLOv8 + DeepSORT Tracking', frame)

    # 将处理后的帧写入输出视频
    out_writer.write(frame)

    # 按 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 释放资源 ---
cap.release()
out_writer.release()
cv2.destroyAllWindows()
print(f"处理完成，输出视频已保存到: {OUTPUT_PATH}")