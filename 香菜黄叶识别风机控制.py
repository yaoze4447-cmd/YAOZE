from ultralytics import YOLO
import cv2
import argparse
import serial
import time

def main():
    parser = argparse.ArgumentParser(description='香菜黄叶识别与风机控制')
    parser.add_argument('--model', type=str, default=r"runs/detect/coriander_yellow_leaf_train/coriander_yellow_leaf_detection/weights/best.pt", help='模型路径')
    parser.add_argument('--source', type=str, default='0', help='视频文件路径或摄像头ID')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--port', type=str, default='COM3', help='Arduino串口端口')
    parser.add_argument('--baudrate', type=int, default=9600, help='串口波特率')
    args = parser.parse_args()

    # 加载模型
    model = YOLO(args.model)

    # 打开串口
    try:
        ser = serial.Serial(args.port, args.baudrate, timeout=1)
        time.sleep(2)  # 等待串口初始化
        print(f"成功连接到Arduino: {args.port}")
    except Exception as e:
        print(f"无法连接到Arduino: {e}")
        ser = None

    # 打开摄像头
    if args.source.isdigit():
        source = int(args.source)
        print(f"正在打开摄像头 {source}...")
    else:
        source = args.source
        print(f"正在打开视频文件: {source}")

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"错误：无法打开视频源 {args.source}")
        return

    print("开始实时识别香菜黄叶...")
    print("按 'q' 键退出")

    fan_status = False  # 风机状态

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频播放完毕或无法读取帧")
            break

        # 预测
        results = model.predict(source=frame, conf=args.conf, save=False)

        yellow_leaf_detected = False

        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = round(box.conf[0].item(), 2)

                    # 假设类别0是香菜黄叶
                    if cls_id == 0:
                        yellow_leaf_detected = True
                        print(f"发现香菜黄叶 | 置信度: {conf * 100:.1f}%")

        # 控制风机
        if yellow_leaf_detected and not fan_status:
            print("开启风机...")
            if ser:
                ser.write(b'1')  # 发送开启指令
            fan_status = True
        elif not yellow_leaf_detected and fan_status:
            print("关闭风机...")
            if ser:
                ser.write(b'0')  # 发送关闭指令
            fan_status = False

        # 绘制结果
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f'风机状态: {'开启' if fan_status else '关闭'}', 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('香菜黄叶识别与风机控制', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 清理
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.write(b'0')  # 确保关闭风机
        ser.close()
    print("识别结束")

if __name__ == '__main__':
    main()