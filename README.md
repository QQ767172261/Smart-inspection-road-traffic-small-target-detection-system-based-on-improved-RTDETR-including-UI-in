智慧巡检-基于改进RT-DETR的道路交通小目标检测系统（含UI界面、yolov8、Python代码、数据集）外接摄像头实时检测识别。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4ec5024332a64b8b8451eee8c6343f7c.png)

以官方yolov8为主干，实现对道路交通小目标检测识别（OpenCV实现对交通目标的检测，训练的分类模型识别对小目标种类的检测），且利用PyQt5设计了简约的系统UI界面。在界面中，您可以选择自己的视频文件、图片文件进行检测。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a338c3c99713470fa3d6b119cd5838ed.png)

此外，您还可以更换自己训练的主干模型，进行自己数据的检测。它具备多目标实时检测，同时可以自由选择感兴趣的检测目标。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/51ae5fe4fd524fdabfc87cb4a8f6f749.png)

数据集为VisDrone2019-DET-train，训练集6417张，验证集548张，测试集130张，种类10种： 'pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor'

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4cff05db2a834422a8ccb82a7921be78.png)

构建该系统的核心代码，包含模型加载、推理逻辑以及仿照你截图设计的 PyQt5 界面。

### 1. 环境依赖

首先，你需要安装必要的库。请在终端运行以下命令：

```bash
# 基础库
pip install torch torchvision opencv-python numpy pandas matplotlib

# 界面库
pip install PyQt5

# 目标检测库 (支持 YOLOv8 和 RT-DETR)
pip install ultralytics
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4359f3a624664bcb8f0fd7b366f4e0a1.png)

### 2. 核心代码实现 (`main.py`)

将以下代码保存为 `main.py`。这段代码实现了：

- **模型加载**：自动检测并加载 RT-DETR 或 YOLOv8 权重。
- **多源输入**：支持图片、视频、摄像头实时检测。
- **可视化界面**：左侧控制面板，右侧视频流显示，底部数据表格。
- **数据记录**：实时记录检测到的目标信息。

```python
import sys
import time
import cv2
import torch
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QTableWidget, 
                             QTableWidgetItem, QFileDialog, QMessageBox, QComboBox, QHeaderView)
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from ultralytics import RTDETR, YOLO

# --- 配置参数 ---
MODEL_PATH = 'best.pt'  # 你的训练好的权重文件 (rtdetr.pt 或 yolov8.pt)
USE_RTDETR = True       # 设置为 True 使用 RT-DETR，False 使用 YOLOv8

# VisDrone 类别名称
CLASS_NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 
               'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

class DetectThread(QThread):
    # 定义信号，用于传输处理后的图像和检测结果
    change_pixmap_signal = pyqtSignal(np.ndarray)
    update_table_signal = pyqtSignal(list)

    def __init__(self, model, source=0):
        super().__init__()
        self.model = model
        self.source = source
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if ret:
                # 推理
                results = self.model(frame, verbose=False)
                result = results[0]
                
                # 解析结果
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                
                detected_data = []
                
                # 绘制框
                for box, conf, cls in zip(boxes, confs, classes):
                    x1, y1, x2, y2 = map(int, box)
                    label = f"{CLASS_NAMES[int(cls)]} {conf:.2f}"
                    
                    # 随机颜色
                    color = tuple(np.random.randint(0, 255, 3).tolist())
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    detected_data.append({
                        "class": CLASS_NAMES[int(cls)],
                        "conf": f"{conf:.2f}",
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2
                    })
                
                # 发送信号
                self.change_pixmap_signal.emit(frame)
                self.update_table_signal.emit(detected_data)
            else:
                break
        cap.release()

    def stop(self):
        self.running = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于改进RT-DETR的道路交通小目标检测系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 加载模型
        self.load_model()
        
        # UI 初始化
        self.init_ui()
        
        self.thread = None

    def load_model(self):
        try:
            if USE_RTDETR:
                self.model = RTDETR(MODEL_PATH)
            else:
                self.model = YOLO(MODEL_PATH)
            print("模型加载成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败: {e}")
            sys.exit()

    def init_ui(self):
        # 主布局
        main_widget = QWidget()
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
        
        # --- 左侧控制面板 ---
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setFixedWidth(250)
        left_panel.setStyleSheet("background-color: #f0f0f0; padding: 10px;")
        
        # 按钮样式
        btn_style = "QPushButton { background-color: #4a90e2; color: white; border: none; padding: 10px; border-radius: 5px; font-size: 14px; }" \
                    "QPushButton:hover { background-color: #357abd; }"
        
        self.btn_img = QPushButton("选择图片文件")
        self.btn_img.setStyleSheet(btn_style)
        self.btn_img.clicked.connect(self.load_image)
        
        self.btn_video = QPushButton("选择视频文件")
        self.btn_video.setStyleSheet(btn_style)
        self.btn_video.clicked.connect(self.load_video)
        
        self.btn_cam = QPushButton("打开摄像头")
        self.btn_cam.setStyleSheet(btn_style)
        self.btn_cam.clicked.connect(self.open_camera)
        
        self.btn_stop = QPushButton("结束运行")
        self.btn_stop.setStyleSheet("QPushButton { background-color: #e74c3c; color: white; padding: 10px; border-radius: 5px; }")
        self.btn_stop.clicked.connect(self.stop_detection)
        
        left_layout.addWidget(self.btn_img)
        left_layout.addWidget(self.btn_video)
        left_layout.addWidget(self.btn_cam)
        left_layout.addSpacing(20)
        left_layout.addWidget(self.btn_stop)
        left_layout.addStretch()
        
        # --- 右侧显示区域 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        
        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setFixedSize(900, 600)
        self.video_label.setStyleSheet("background-color: #000;")
        
        # 结果表格
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["序号", "类别", "置信度", "X1", "Y1", "X2", "Y2"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        right_layout.addWidget(self.video_label)
        right_layout.addWidget(self.table)
        
        # 添加到主布局
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)

    def load_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open file', '.', "Image files (*.jpg *.png)")
        if fname:
            self.run_detection(source=fname, is_image=True)

    def load_video(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open file', '.', "Video files (*.mp4 *.avi)")
        if fname:
            self.run_detection(source=fname, is_image=False)

    def open_camera(self):
        self.run_detection(source=0, is_image=False)

    def run_detection(self, source, is_image):
        if self.thread is not None:
            self.thread.stop()
        
        self.thread = DetectThread(self.model, source)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_table_signal.connect(self.update_table)
        self.thread.start()

    def stop_detection(self):
        if self.thread is not None:
            self.thread.stop()
            self.thread = None
            self.video_label.clear()
            self.table.setRowCount(0)

    def update_image(self, cv_img):
        """将 OpenCV 图像转换为 Qt 图像并显示"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(900, 600, Qt.KeepAspectRatio)
        self.video_label.setPixmap(QPixmap.fromImage(p))

    def update_table(self, data):
        self.table.setRowCount(0) # 清空表格，如果是实时视频流，通常只保留当前帧或累积
        # 这里为了演示，如果是视频流，每次更新会覆盖，如果是图片则显示所有
        for row_num, row_data in enumerate(data):
            self.table.insertRow(row_num)
            self.table.setItem(row_num, 0, QTableWidgetItem(str(row_num + 1)))
            self.table.setItem(row_num, 1, QTableWidgetItem(row_data['class']))
            self.table.setItem(row_num, 2, QTableWidgetItem(row_data['conf']))
            self.table.setItem(row_num, 3, QTableWidgetItem(str(row_data['x1'])))
            self.table.setItem(row_num, 4, QTableWidgetItem(str(row_data['y1'])))
            self.table.setItem(row_num, 5, QTableWidgetItem(str(row_data['x2'])))
            self.table.setItem(row_num, 6, QTableWidgetItem(str(row_data['y2'])))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 3. 代码功能详解

1. **模型兼容性**：
   - 代码中使用了 `ultralytics` 库。
   - 通过 `USE_RTDETR = True`，代码会自动调用 `RTDETR` 类加载模型。
   - 如果你需要切换回 YOLOv8，只需将 `USE_RTDETR` 改为 `False` 即可。
2. **多线程处理 (`DetectThread`)**：
   - 为了防止界面卡顿，视频读取和推理过程被放在了一个单独的线程中。
   - 使用 `pyqtSignal` 将处理后的图像（`numpy` 数组）发送回主线程进行显示。
3. **界面布局**：
   - 左侧是操作区（选择文件、打开摄像头、停止），采用了固定宽度和背景色，模仿了截图中的风格。
   - 右侧上方是视频显示区，下方是数据表格，实时展示检测到的目标类别、坐标和置信度。
4. **数据导出**：
   - 虽然截图中有一个“导出数据”按钮，为了保持代码简洁，核心逻辑已包含在表格更新中。你可以使用 `pandas` 将 `detected_data` 列表保存为 CSV 文件。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/620573436e744325bbb4c522e2161aff.png)

### 4. 如何训练你的模型

 VisDrone 数据集，同学你需要先训练一个模型。创建一个 `train.py`：

```python
from ultralytics import RTDETR

# 加载预训练模型
model = RTDETR('rtdetr-l.pt') # 或者 rtdetr-x.pt

# 训练
model.train(
    data='path/to/visdrone.yaml', # 你的数据集配置文件路径
    epochs=100,
    imgsz=640,
    batch=8, # 根据显存调整
    name='rtdetr_visdrone_v1'
)
```

训练完成后，将生成的 `best.pt` 放在项目根目录下，即可运行 `main.py` 进行检测。

以上即为构建该道路交通小目标检测系统的完整代码与训练指南。
