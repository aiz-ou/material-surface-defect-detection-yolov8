import random
import tempfile
import sys
import time
import os
from cProfile import label
import pandas as pd
import glob
import math
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
from QtFusion.path import abs_path
from QtFusion.utils import drawRectBox

from log import ResultLogger, LogTable
from model import Web_Detector
from chinese_name_list import Label_list
from ui_style import def_css_hitml
from utils import save_uploaded_file, concat_results, load_default_image, get_camera_names
import tempfile
from PIL import ImageFont, ImageDraw, Image
from datetime import datetime

def draw_with_chinese(image, text, position, font_size=20, color=(255, 0, 0)):
    """
    在OpenCV图像上绘制中文文字
    """
    # 将图像从 OpenCV 格式（BGR）转换为 PIL 格式（RGB）
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)
    # 使用指定的字体
    font = ImageFont.truetype("simsun.ttc", font_size, encoding="unic")
    draw.text(position, text, font=font, fill=color)
    # 将图像从 PIL 格式（RGB）转换回 OpenCV 格式（BGR）
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

def adjust_parameter(image_size, base_size=1000):
    # 计算自适应参数，基于图片的最大尺寸
    max_size = max(image_size)
    return max_size / base_size

def draw_detections(image, info, alpha=0.2):
    name = info.get('class_name', 'Unknown')
    bbox = info.get('bbox', [0, 0, 0, 0])
    conf = info.get('score', 0.0)
    cls_id = info.get('class_id', 0)
    mask = info.get('mask', None)

    adjust_param = adjust_parameter(image.shape[:2])
    aim_frame_area = 0  # 获取自适应参数

    if mask is None:
        # 当 mask 为 None，计算 bbox 的矩形框面积
        x1, y1, x2, y2 = bbox
        aim_frame_area = (x2 - x1) * (y2 - y1)

        # 绘制矩形框
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 0, 255), thickness=int(3*adjust_param))

        # 绘制标签和面积
        label_area = f"{name} {int(aim_frame_area)}"
        image = draw_with_chinese(image, label_area, (x1, y1 - int(30 * adjust_param)), font_size=int(35*adjust_param))

    else:
        # 当 mask 不为 None，计算点集围成的多边形面积
        mask_points = np.concatenate(mask) if mask is not None else np.array([])
        if len(mask_points) > 0:  # 假设 mask 是一个列表，内含一个 numpy 数组
            aim_frame_area = calculate_polygon_area(mask_points)
            try:
            # 绘制mask的轮廓
                cv2.drawContours(image, [mask_points.astype(np.int32)], -1, (0, 0, 255), thickness=int(3*adjust_param))

            # 绘制标签和面积
                label_area = f"{name}  {int(aim_frame_area)}"
                x, y = np.min(mask_points, axis=0).astype(int)
                image = draw_with_chinese(image, label_area, (x, y - int(30 * adjust_param)), font_size=int(35*adjust_param))
            except Exception as e:
                print(f"绘制 mask 时出错: {e}")

    return image,aim_frame_area

def calculate_polygon_area(points):
    """
    计算多边形的面积，输入应为一个 Nx2 的numpy数组，表示多边形的顶点坐标
    """
    if len(points) < 3:  # 多边形至少需要3个顶点
        return 0

    try:
        # 计算像素面积
        pixel_area = cv2.contourArea(points.astype(np.float32))

        # 假设标定参数（实际应用中应从标定数据获取）
        pixel_to_mm = 0.1  # 1像素 = 0.1mm
        actual_area = pixel_area * (pixel_to_mm ** 2)

        return actual_area
    except Exception as e:
        print(f"计算多边形面积时出错: {e}")
        return 0

def format_time(seconds):
    # 计算小时、分钟和秒
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    # 格式化为字符串
    return "{:02}:{:02}:{:02}".format(int(hrs), int(mins), int(secs))



def save_chinese_image(file_path, image_array):
    """
    保存带有中文路径的图片文件

    参数：
    file_path (str): 图片的保存路径，应包含中文字符, 例如 '示例路径/含有中文的文件名.png'
    image_array (numpy.ndarray): 要保存的 OpenCV 图像（即 numpy 数组）
    """
    try:
        # 将 OpenCV 图片转换为 Pillow Image 对象
        image = Image.fromarray(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))

        # 使用 Pillow 保存图片文件
        image.save(file_path)

        print(f"成功保存图像到: {file_path}")
    except Exception as e:
        print(f"保存图像失败: {str(e)}")

class Detection_UI:
    """
    检测系统类。

    Attributes:
        model_type (str): 模型类型。
        conf_threshold (float): 置信度阈值。
        iou_threshold (float): IOU阈值。
        selected_camera (str): 选定的摄像头。
        file_type (str): 文件类型。
        uploaded_file (FileUploader): 上传的文件。
        detection_result (str): 检测结果。
        detection_location (str): 检测位置。
        detection_confidence (str): 检测置信度。
        detection_time (str): 检测用时。
    """

    def __init__(self):
        """
        初始化行人跌倒检测系统的参数。
        """
        # 初始化类别标签列表和为每个类别随机分配颜色
        self.cls_name = Label_list
        self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in
                       range(len(self.cls_name))]

        # 设置页面标题
        self.title = "材料表面力学缺陷视觉检测系统"
        self.setup_page()  # 初始化页面布局
        def_css_hitml()  # 应用 CSS 样式

        # 初始化检测相关的配置参数
        self.model_type = None
        self.conf_threshold = 0.15  # 默认置信度阈值
        self.iou_threshold = 0.5  # 默认IOU阈值

        # 初始化相机和文件相关的变量
        self.selected_camera = None
        self.file_type = None
        self.uploaded_file = None
        self.uploaded_video = None
        self.custom_model_file = None  # 自定义的模型文件

        # 初始化检测结果相关的变量
        self.detection_result = None
        self.detection_location = None
        self.detection_confidence = None
        self.detection_time = None

        # 初始化UI显示相关的变量
        self.display_mode = None  # 设置显示模式
        self.close_flag = None  # 控制图像显示结束的标志
        self.close_placeholder = None  # 关闭按钮区域
        self.image_placeholder = None  # 用于显示图像的区域
        self.image_placeholder_res = None  # 图像显示区域
        self.table_placeholder = None  # 表格显示区域
        self.log_table_placeholder = None  # 完整结果表格显示区域
        self.selectbox_placeholder = None  # 下拉框显示区域
        self.selectbox_target = None  # 下拉框选中项
        self.progress_bar = None  # 用于显示的进度条

        # 初始化FPS和视频时间指针
        self.FPS = 30
        self.timenow = 0

        # 初始化日志数据保存路径
        self.saved_log_data = abs_path("tempDir/log_table_data.csv", path_type="current")

        # 如果在 session state 中不存在logTable，创建一个新的LogTable实例
        if 'logTable' not in st.session_state:
            st.session_state['logTable'] = LogTable(self.saved_log_data)

        # 获取或更新可用摄像头列表
        if 'available_cameras' not in st.session_state:
            st.session_state['available_cameras'] = get_camera_names()
        self.available_cameras = st.session_state['available_cameras']

        # 初始化或获取识别结果的表格
        self.logTable = st.session_state['logTable']

        # 加载或创建模型实例
        if 'model' not in st.session_state:
            st.session_state['model'] = Web_Detector()  # 创建Detector模型实例

        self.model = st.session_state['model']
        # 加载训练的模型权重
        self.model.load_model(model_path=abs_path("./runs/detect/yolov8/weights/best.pt", path_type="current"))
        # 为模型中的类别重新分配颜色
        self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in
                       range(len(self.model.names))]
        self.setup_sidebar()  # 初始化侧边栏布局

    def setup_page(self):
        # 设置页面布局
        # st.set_page_config(
        #     page_title=self.title,
        #     page_icon="REC",
        #     initial_sidebar_state="expanded"
        # )

        # 居中显示标题
        st.markdown(
            f'<h1 style="text-align: center;">{self.title}</h1>',
            unsafe_allow_html=True
        )

    def setup_sidebar(self):
        """
        设置 Streamlit 侧边栏。

        在侧边栏中配置模型设置、摄像头选择以及识别项目设置等选项。
        """
        # 在侧边栏顶部增加页面切换（检测 / 训练结果）
        st.sidebar.header("页面导航")
        self.page = st.sidebar.radio("选择页面", ["检测", "训练结果"], index=0)

        # 设置侧边栏的模型设置部分
        st.sidebar.header("任务设置")
        # 选择模型类型的下拉菜单
        self.model_type = st.sidebar.selectbox("选择任务类型", ["默认任务"])
        if self.model_type == "默认任务":
            self.model.load_model(model_path=abs_path("weights/yolov8n.pt", path_type="current"))
        elif self.model_type == "任务1":
            self.model.load_model(model_path=abs_path("weights/yolov8n.pt", path_type="current"))
        elif self.model_type == "任务2":
            self.model.load_model(model_path=abs_path("weights/yolov8n.pt", path_type="current"))

        # 选择模型文件类型，可以是默认的或者自定义的
        model_file_option = st.sidebar.radio("模型设置", ["默认", "自定义权重文件"])
        if model_file_option == "自定义权重文件":
            # 如果选择自定义模型文件，则提供文件上传器
            model_file = st.sidebar.file_uploader("选择.pt文件", type="pt")

            # 如果上传了模型文件，则保存并加载该模型
            if model_file is not None:
                self.custom_model_file = save_uploaded_file(model_file)
                self.model.load_model(model_path=self.custom_model_file)
                self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in
                               range(len(self.model.names))]
        elif model_file_option == "默认":
            # self.model.load_model(model_path=abs_path("weights/metal-yolov8n.pt", path_type="current"))
            # 为模型中的类别重新分配颜色
            self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in
                           range(len(self.model.names))]

        # 置信度阈值的滑动条
        self.conf_threshold = float(st.sidebar.slider("置信度设定", min_value=0.0, max_value=1.0, value=0.15))
        # IOU阈值的滑动条
        self.iou_threshold = float(st.sidebar.slider("IOU设定", min_value=0.0, max_value=1.0, value=0.25))

        # 设置侧边栏的摄像头配置部分
        st.sidebar.header("摄像头检测")

        # 选择摄像头的下拉菜单
        #self.selected_camera = st.sidebar.selectbox("选择摄像头", self.available_cameras)

        # 获取可用摄像头列表
        if 'available_cameras' not in st.session_state:
            st.session_state['available_cameras'] = get_camera_names()
        available_cameras = st.session_state['available_cameras']

        # 显示摄像头列表
        if available_cameras:
            selected_camera = st.sidebar.selectbox("选择摄像头", available_cameras)

            # 保存选择的摄像头
            self.selected_camera = selected_camera

            # 只有当选择了摄像头后才显示分辨率和帧率设置
            if selected_camera != "摄像头检测关闭":
                # 添加摄像头分辨率设置
                resolution = st.sidebar.selectbox("分辨率", ["640x480", "1280x720", "1920x1080"], index=1)
                width, height = map(int, resolution.split('x'))

                # 添加摄像头帧率设置
                fps = st.sidebar.slider("帧率", min_value=5, max_value=30, value=15)

                # 保存设置
                self.camera_resolution = (width, height)
                self.camera_fps = fps
        else:
            st.sidebar.warning("未找到可用摄像头")
            self.selected_camera = "摄像头检测关闭"

        # 设置侧边栏的识别项目设置部分
        st.sidebar.header("文件识别设置")
        # 选择文件类型的下拉菜单
        self.file_type = st.sidebar.selectbox("选择文件类型", ["图片文件", "视频文件"])
        # 根据所选的文件类型，提供对应的文件上传器
        if self.file_type == "图片文件":
            self.uploaded_file = st.sidebar.file_uploader("上传图片", type=["jpg", "png", "jpeg"])
        elif self.file_type == "视频文件":
            self.uploaded_video = st.sidebar.file_uploader("上传视频文件", type=["mp4"])

        # 提供相关提示信息，根据所选摄像头和文件类型的不同情况
        if self.selected_camera == "摄像头检测关闭":
            if self.file_type == "图片文件":
                st.sidebar.write("选择图片后自动进行图片检测！")
            if self.file_type == "视频文件":
                st.sidebar.write("请选择视频后自动进行视频检测！")
        else:
            st.sidebar.write("请点击'开始检测'按钮，启动摄像头检测！")

            # 新增力学参数设置部分
        st.sidebar.header("力学参数设置")

        # 材料选择
        self.selected_material = st.sidebar.selectbox(
            "选择材料类型",
            ["钢 Q235", "钢 45#", "铝合金 6061", "自定义材料"]
        )

        # 安全系数设置
        self.safety_factor = st.sidebar.slider(
            "安全系数", min_value=1.0, max_value=5.0, value=2.0, step=0.1
        )

        # 风险阈值设置
        st.sidebar.subheader("风险阈值设置")
        self.low_risk_threshold = st.sidebar.number_input("低风险阈值", value=1.0)
        self.medium_risk_threshold = st.sidebar.number_input("中风险阈值", value=3.0)
        self.high_risk_threshold = st.sidebar.number_input("高风险阈值", value=5.0)

        self.area_to_stress_scale = st.sidebar.slider(
            "面积->应力 缩放系数",
            min_value=0.01,
            max_value=5.00,
            value=1.0,  # ← 关键：从 0.01 改为 1.0 或更高
            step=0.01,
            format="%.2f"
        )
        self.pixel_to_mm = st.sidebar.number_input("像素->毫米 (pixel_to_mm)", value=getattr(self, "pixel_to_mm", 0.1))

    def show_results_page(self):
        """
        显示训练结果页面（稳定版 + 红点选择）
        支持多模型展示、图片放大、结果下载，并修复侧边栏选项点消失问题。
        """

        st.markdown("""
        <style>
        div[role="radiogroup"] input:checked + div:first-child {
            background-color: #e53935 !important;
            border-color: #e53935 !important;
        }
        div[role="radiogroup"] > label:hover > div:first-child {
            border-color: #f44336 !important;
        }
        </style>
        """, unsafe_allow_html=True)

        st.markdown("<h2 style='text-align:center;'>训练结果与指标可视化（多模型支持）</h2>", unsafe_allow_html=True)
        st.write("选择左侧模型（或 All）查看对应训练结果。点击缩略图可放大查看并下载单张图片。")

        # ======== 自动发现训练结果目录 ========
        base_runs = abs_path("runs/detect", path_type="current")
        if not os.path.exists(base_runs):
            st.warning(f"未找到训练结果根目录：{base_runs}")
            return

        run_dirs = [d for d in glob.glob(os.path.join(base_runs, "*")) if os.path.isdir(d)]
        if not run_dirs:
            st.info("未发现任何训练结果文件夹。")
            return

        run_dirs = sorted(run_dirs, key=lambda x: os.path.getmtime(x), reverse=True)

        display_names = []
        for d in run_dirs:
            t = time.localtime(os.path.getmtime(d))
            display_names.append(f"{os.path.basename(d)} ({time.strftime('%Y-%m-%d %H:%M', t)})")
        display_names = ["All models"] + display_names

        # ======== 稳定状态记忆机制 ========
        if "selected_model" not in st.session_state:
            st.session_state["selected_model"] = "All models"

        # 使用 radio 而不是 selectbox，让点始终存在且样式可控
        chosen = st.sidebar.radio(
            "选择训练结果",
            display_names,
            index=display_names.index(st.session_state["selected_model"])
            if st.session_state["selected_model"] in display_names
            else 0,
            key="sidebar_run_radio"
        )

        st.session_state["selected_model"] = chosen

        # ======== 侧边栏附加信息 ========
        st.sidebar.markdown("训练目录总览：")
        with st.sidebar.expander("发现的训练目录（最近 10 个）", expanded=False):
            for d in run_dirs[:10]:
                t = time.localtime(os.path.getmtime(d))
                st.write(f"- {os.path.basename(d)} — {time.strftime('%Y-%m-%d %H:%M', t)}")

        st.markdown("---")

        # ======== 确定展示目标 ========
        if chosen == "All models":
            selected_dirs = run_dirs
        else:
            idx = display_names.index(chosen) - 1
            selected_dirs = [run_dirs[idx]]

        left_col, right_col = st.columns([1.2, 2.8])

        # ======== 左侧模型小卡展示 ========
        with left_col:
            st.markdown("#### 模型列表")
            max_display = min(len(selected_dirs), 8)
            for i, d in enumerate(selected_dirs[:max_display]):
                name = os.path.basename(d)
                thumb = None
                for cand in ["results.png", "train_batch0.jpg", "train_batch1.jpg", "train_batch2.jpg"]:
                    cand_path = os.path.join(d, cand)
                    if os.path.exists(cand_path):
                        thumb = cand_path
                        break
                cols_small = st.columns([1, 3])
                with cols_small[0]:
                    if thumb:
                        st.image(thumb, width=80)
                    else:
                        st.write("⏺️")
                with cols_small[1]:
                    st.markdown(f"**{name}**")
                    t = time.localtime(os.path.getmtime(d))
                    st.write(time.strftime("%Y-%m-%d %H:%M", t))
                    if st.button("查看此模型", key=f"view_model_{i}"):
                        st.session_state["_selected_result_dir"] = d

            if len(selected_dirs) > max_display:
                if st.checkbox("显示全部模型", value=False):
                    for d in selected_dirs[max_display:]:
                        st.write(f"- {os.path.basename(d)}")

        # ======== 右侧主要内容 ========
        sel_dir = st.session_state.get("_selected_result_dir", selected_dirs[0] if selected_dirs else None)
        if sel_dir is None:
            st.info("未选择任何训练目录。")
            return

        st.markdown(f"### 当前查看： `{os.path.basename(sel_dir)}`  （路径：{sel_dir}）")

        results_csv = os.path.join(sel_dir, "results.csv")
        args_yaml = os.path.join(sel_dir, "args.yaml")
        weights_dir = os.path.join(sel_dir, "weights")
        img_files = sorted([f for f in os.listdir(sel_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])

        # ======== 指标卡片展示 ========
        metrics = {"mAP@0.5": None, "mAP@[.5:.95]": None, "Precision": None, "Recall": None, "F1": None}
        if os.path.exists(results_csv):
            try:
                df_res = pd.read_csv(results_csv)
                if not df_res.empty:
                    last = df_res.iloc[-1]
                    metrics["Precision"] = float(last.get('precision', last.get('P', None)))
                    metrics["Recall"] = float(last.get('recall', last.get('R', None)))
                    metrics["mAP@0.5"] = float(last.get('mAP50', last.get('map50', None)))
                    metrics["mAP@[.5:.95]"] = float(last.get('mAP', last.get('map', None)))
                    metrics["F1"] = float(last.get('F1', None))
            except Exception as e:
                print("解析 results.csv 出错:", e)

        cols = right_col.columns(4)
        card_items = [
            ("mAP@0.5", metrics.get("mAP@0.5")),
            ("mAP@[.5:.95]", metrics.get("mAP@[.5:.95]")),
            ("Precision", metrics.get("Precision")),
            ("Recall", metrics.get("Recall")),
        ]
        for i, (title, val) in enumerate(card_items):
            if val is None:
                cols[i].metric(title, "N/A")
            else:
                try:
                    cols[i].metric(title, f"{float(val):.3f}")
                except:
                    cols[i].metric(title, str(val))

        # ======== 展开文件信息 ========
        with right_col.expander("文件与权重（展开查看）", expanded=False):
            if os.path.exists(args_yaml):
                try:
                    with open(args_yaml, 'r', encoding='utf-8') as f:
                        args_text = f.read()
                    st.code(args_text, language='yaml')
                except:
                    st.write("读取 args.yaml 失败。")
            else:
                st.write("未找到 args.yaml")

            if os.path.exists(weights_dir):
                st.write("权重文件夹：")
                wfiles = os.listdir(weights_dir)
                for wf in wfiles:
                    st.write(f"- {wf}")
            else:
                st.write("无 weights 子文件夹。")

            if os.path.exists(results_csv):
                with open(results_csv, "rb") as f:
                    st.download_button("下载 results.csv", data=f, file_name=f"{os.path.basename(sel_dir)}_results.csv")

        st.markdown("---")

        # ======== 图片网格展示 ========
        st.markdown("#### 训练图像预览（点击可放大）")
        if not img_files:
            right_col.info("未发现图片文件。")
        else:
            thumbs_per_row = 3
            rows = math.ceil(len(img_files) / thumbs_per_row)
            base_key = f"thumbs_{os.path.basename(sel_dir)}"
            idx = 0
            for r in range(rows):
                cols_row = right_col.columns(thumbs_per_row)
                for c in cols_row:
                    if idx >= len(img_files):
                        continue
                    fname = img_files[idx]
                    fpath = os.path.join(sel_dir, fname)
                    try:
                        c.image(fpath, width=220, caption=fname)
                    except:
                        c.write(fname)
                    if c.button("🔍 放大 / 下载", key=f"{base_key}_{idx}"):
                        with st.expander(f"查看：{fname}", expanded=True):
                            st.image(fpath, use_container_width=True)
                            with open(fpath, "rb") as f:
                                st.download_button("下载此图片", data=f, file_name=fname)
                    idx += 1

        st.markdown("---")
        st.write("提示：点击侧边栏可切换不同模型，红点将指示当前选择；选中状态在刷新后仍会保持。")

    def load_model_file(self):
        if self.custom_model_file:
            self.model.load_model(self.custom_model_file)
        else:
            pass  # 载入

    def process_camera_or_file(self):
        """
        处理摄像头或文件输入。

        根据用户选择的输入源（摄像头、图片文件或视频文件），处理并显示检测结果。
        """
        # 如果选择了摄像头输入
        if self.selected_camera != "摄像头检测关闭":
            self.logTable.clear_frames()  # 清除之前的帧记录
            # 创建一个结束按钮
            self.close_flag = self.close_placeholder.button(label="停止")

            # 使用 OpenCV 捕获摄像头画面
            if str(self.selected_camera) == '0':
                camera_id = 0
            else:
                camera_id = self.selected_camera

            cap = cv2.VideoCapture(camera_id)

            self.uploaded_video = None

            fps = cap.get(cv2.CAP_PROP_FPS)

            self.FPS = fps

            # 设置总帧数为1000
            total_frames = 1000
            current_frame = 0
            self.progress_bar.progress(0)  # 初始化进度条

            try:
                if len(self.selected_camera) < 8:
                    camera_id = int(self.selected_camera)
                else:
                    camera_id = self.selected_camera

                cap = cv2.VideoCapture(camera_id)

                # 获取和帧率
                fps = cap.get(cv2.CAP_PROP_FPS)
                self.FPS = fps

                # 创建进度条
                self.progress_bar.progress(0)

                # 创建保存文件的信息
                camera_savepath = './tempDir/camera'
                if not os.path.exists(camera_savepath):
                    os.makedirs(camera_savepath)
                # ret, frame = cap.read()
                # height, width, layers = frame.shape
                # size = (width, height)
                #
                # file_name = abs_path('tempDir/camera.avi', path_type="current")
                # out = cv2.VideoWriter(file_name, cv2.VideoWriter_fourcc(*'DIVX'), fps, size)

                while cap.isOpened() and not self.close_flag:
                    ret, frame = cap.read()
                    if ret:
                        # 调节摄像头的分辨率
                        # 设置新的尺寸
                        new_width = 1080
                        new_height = int(new_width * (9 / 16))
                        # 调整图像尺寸
                        frame = cv2.resize(frame, (new_width, new_height))


                        framecopy = frame.copy()
                        image, detInfo, _ = self.frame_process(frame, 'camera')

                        # 保存目标结果图片
                        if detInfo:
                            file_name = abs_path(camera_savepath + '/' + str(current_frame + 1) + '.jpg', path_type="current")
                            save_chinese_image(file_name, image)
                        #
                        # # 保存目标结果视频
                        # out.write(image)

                        # 设置新的尺寸
                        new_width = 1080
                        new_height = int(new_width * (9 / 16))
                        # 调整图像尺寸
                        resized_image = cv2.resize(image, (new_width, new_height))
                        resized_frame = cv2.resize(framecopy, (new_width, new_height))
                        if self.display_mode == "叠加显示":
                            self.image_placeholder.image(resized_image, channels="BGR", caption="视频画面")
                        else:
                            self.image_placeholder.image(resized_frame, channels="BGR", caption="原始画面")
                            self.image_placeholder_res.image(resized_image, channels="BGR", caption="识别画面")

                        self.logTable.add_frames(image, detInfo, cv2.resize(frame, (640, 640)))

                        # 更新进度条
                        progress_percentage = int((current_frame / total_frames) * 100)
                        self.progress_bar.progress(progress_percentage)
                        current_frame = (current_frame + 1) % total_frames  # 重置进度条
                    else:
                        break
                if self.close_flag:
                    self.logTable.save_to_csv()
                    self.logTable.update_table(self.log_table_placeholder)
                    cap.release()
                    # out.release()

                self.logTable.save_to_csv()
                self.logTable.update_table(self.log_table_placeholder)
                cap.release()
                # out.release()


            finally:

                if self.uploaded_video is None:
                    name_in = None
                else:
                    name_in = self.uploaded_video.name

                res = self.logTable.save_frames_file(fps=self.FPS, video_name=name_in)
                st.write("识别结果文件已经保存：" + self.saved_log_data)
                if res:
                    st.write(f"结果的目标文件已经保存：{res}")


        else:
            # 如果上传了图片文件
            if self.uploaded_file is not None:
                self.logTable.clear_frames()
                self.progress_bar.progress(0)
                # 显示上传的图片
                source_img = self.uploaded_file.read()
                file_bytes = np.asarray(bytearray(source_img), dtype=np.uint8)
                image_ini = cv2.imdecode(file_bytes, 1)
                framecopy = image_ini.copy()
                # 处理并获取检测结果
                image, detInfo, select_info = self.frame_process(image_ini, self.uploaded_file.name)
                save_chinese_image('./tempDir/' + self.uploaded_file.name, image)

                # 先把结果添加到 logTable（保存到 session_state）
                self.logTable.add_frames(image, detInfo, cv2.resize(image_ini, (640, 640)))

                # 然后保存并刷新下方“全部结果”表格占位符
                self.logTable.save_to_csv()
                self.logTable.update_table(self.log_table_placeholder)  # 更新所有结果记录的表格

                # 立刻更新顶部预览表（显示第一条检测，包含应力/风险/力学字段）
                try:
                    if detInfo and isinstance(detInfo, list) and len(detInfo) > 0:
                        preview = detInfo[
                            0]  # 我们的 detInfo 结构： [name, bbox, area, stress, risk, mechanics, time, cls_id]
                        preview_row = {
                            "识别结果": preview[0] if len(preview) > 0 else "None",
                            "位置": str(preview[1]) if len(preview) > 1 else "[0,0,0,0]",
                            "面积": int(preview[2]) if len(preview) > 2 else 0,
                            "应力集中系数": f"{float(preview[3]):.2f}" if len(preview) > 3 else "0.00",
                            "风险等级": preview[4] if len(preview) > 4 else "无",
                            "力学风险值": preview[5] if len(preview) > 5 else "无",
                            "时间": preview[6] if len(preview) > 6 else "0.00s"
                        }
                        self.table_placeholder.table([preview_row])
                    else:
                        self.show_empty_table()
                except Exception as e:
                    print("更新顶部预览表出错:", e)
                    self.show_empty_table()

                # 显示图像并完成进度
                new_width = 1080
                new_height = int(new_width * (9 / 16))
                resized_image = cv2.resize(image, (new_width, new_height))
                resized_frame = cv2.resize(framecopy, (new_width, new_height))
                if self.display_mode == "叠加显示":
                    self.image_placeholder.image(resized_image, channels="BGR", caption="图片显示")
                else:
                    self.image_placeholder.image(resized_frame, channels="BGR", caption="原始画面")
                    self.image_placeholder_res.image(resized_image, channels="BGR", caption="识别画面")

                self.progress_bar.progress(100)


            # 如果上传了视频文件
            elif self.uploaded_video is not None:
                # 处理上传的视频
                self.logTable.clear_frames()
                self.close_flag = self.close_placeholder.button(label="停止")

                video_file = self.uploaded_video
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                try:
                    tfile.write(video_file.read())
                    tfile.flush()

                    tfile.seek(0)  # 确保文件指针回到文件开头

                    cap = cv2.VideoCapture(tfile.name)

                    # 获取视频总帧数和帧率
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    self.FPS = fps
                    # 计算视频总长度（秒）
                    total_length = total_frames / fps if fps > 0 else 0
                    print('视频时长：' + str(total_length)[:4] + 's')
                    # 创建进度条
                    self.progress_bar.progress(0)

                    current_frame = 0

                    # 创建保存文件的信息
                    video_savepath = './tempDir/' + self.uploaded_video.name
                    if not os.path.exists(video_savepath):
                        os.makedirs(video_savepath)
                    # ret, frame = cap.read()
                    # height, width, layers = frame.shape
                    # size = (width, height)
                    # file_name = abs_path('tempDir/' + self.uploaded_video.name + '.avi', path_type="current")
                    # out = cv2.VideoWriter(file_name, cv2.VideoWriter_fourcc(*'DIVX'), fps, size)

                    while cap.isOpened() and not self.close_flag:
                        ret, frame = cap.read()
                        if ret:
                            framecopy = frame.copy()
                            # 计算当前帧对应的时间（秒）
                            current_time = current_frame / fps
                            if current_time < total_length:
                                current_frame += 1
                                current_time_str = format_time(current_time)
                                image, detInfo, _ = self.frame_process(frame, self.uploaded_video.name,video_time=current_time_str)
                                # 保存目标结果图片
                                if detInfo:
                                    # 将字符串转换为 datetime 对象
                                    time_obj = datetime.strptime(current_time_str, "%H:%M:%S")

                                    # 将 datetime 对象格式化为所需的字符串格式
                                    formatted_time = time_obj.strftime("%H_%M_%S")
                                    file_name = abs_path(video_savepath + '/' + formatted_time  + '_' + str(current_frame) + '.jpg',
                                                         path_type="current")
                                    save_chinese_image(file_name, image)

                                # # 保存目标结果视频
                                # out.write(image)

                                # 设置新的尺寸
                                new_width = 1080
                                new_height = int(new_width * (9 / 16))
                                # 调整图像尺寸
                                resized_image = cv2.resize(image, (new_width, new_height))
                                resized_frame = cv2.resize(framecopy, (new_width, new_height))
                                if self.display_mode == "叠加显示":
                                    self.image_placeholder.image(resized_image, channels="BGR", caption="视频画面")
                                else:
                                    self.image_placeholder.image(resized_frame, channels="BGR", caption="原始画面")
                                    self.image_placeholder_res.image(resized_image, channels="BGR", caption="识别画面")

                                self.logTable.add_frames(image, detInfo, cv2.resize(frame, (640, 640)))

                                # 更新进度条
                                if total_length > 0:
                                    progress_percentage = int(((current_frame + 1) / total_frames) * 100)
                                    try:
                                        self.progress_bar.progress(progress_percentage)
                                    except:
                                        pass

                                current_frame += 1
                        else:
                            break
                    if self.close_flag:
                        self.logTable.save_to_csv()
                        self.logTable.update_table(self.log_table_placeholder)
                        cap.release()
                        # out.release()

                    self.logTable.save_to_csv()
                    self.logTable.update_table(self.log_table_placeholder)
                    cap.release()
                    # out.release()

                finally:

                    if self.uploaded_video is None:
                        name_in = None
                    else:
                        name_in = self.uploaded_video.name

                    res = self.logTable.save_frames_file(fps=self.FPS, video_name=name_in)
                    st.write("识别结果文件已经保存：" + self.saved_log_data)
                    if res:
                        st.write(f"结果的目标文件已经保存：{res}")

                    tfile.close()
                    # 如果不需要再保留临时文件，可以在处理完后删除
                    print(tfile.name + ' 临时文件可以删除')
                    # os.remove(tfile.name)

            else:
                st.warning("请选择摄像头或上传文件。")

    def toggle_comboBox(self, frame_id, cls_id=None, bbox=None, pstress=None, prisk=None, pmech=None):
        """
        处理并显示指定帧的检测结果。

        Args:
            frame_id (int): 指定要显示检测结果的帧ID。

        根据用户选择的帧ID，显示该帧的检测结果和图像。
        """
        # 确保已经保存了检测结果
        if len(self.logTable.saved_results) > 0:
            frame = self.logTable.saved_images_ini[-1]  # 获取最近一帧的图像
            image = frame  # 将其设为当前图像

            # 遍历所有保存的检测结果
            for i, detInfo in enumerate(self.logTable.saved_results):
                if frame_id != -1:
                    # 如果指定了帧ID，只处理该帧的结果
                    if frame_id != i:
                        continue

                if len(detInfo) > 0:
                    # 顶部预览表：如果 detInfo 是列表，使用第一个检测结果作为预览
                    try:
                        if detInfo and isinstance(detInfo, list) and len(detInfo) > 0:
                            preview = detInfo[0]
                            pname = preview[0] if len(preview) > 0 else "None"
                            pbbox = preview[1] if len(preview) > 1 else [0, 0, 0, 0]
                            parea = preview[2] if len(preview) > 2 else 0
                            pstress = preview[3] if len(preview) > 3 else 0.0
                            prisk = preview[4] if len(preview) > 4 else "无"
                            pmech = preview[5] if len(preview) > 5 else "无"
                            ptime = preview[6] if len(preview) > 6 else "0.00s"

                            # 把 bbox 规范为可序列化的格式（list 或 字符串）
                            try:
                                import numpy as _np
                                if isinstance(pbbox, _np.ndarray):
                                    pbbox_to_show = pbbox.tolist()
                                elif isinstance(pbbox, tuple):
                                    pbbox_to_show = list(pbbox)
                                else:
                                    pbbox_to_show = pbbox
                            except Exception:
                                pbbox_to_show = pbbox

                            # 这里用默认/占位的力学字段（如果有更精确信息可以替换）
                          #  stress = 1.00
                          # risk_level = "无"
                          # mechanics_risk = "无"

                            # 准备 dict（列名严格对应你的表头）
                            preview_row = {
                                "识别结果": pname,
                                "位置": str(pbbox),
                                "面积": int(parea),
                                "应力集中系数": f"{float(pstress):.2f}",
                                "风险等级": prisk,
                                "力学风险值": pmech,
                                "时间": ptime
                            }
                            # 将一个 dict 的 list 传给 st.table，会得到正确的列头和一行内容
                            self.table_placeholder.table([preview_row])
                        else:
                            # 若无任何检测，显示空表
                            self.show_empty_table()
                    except Exception as e:
                        print("更新顶部预览表出错:", e)
                        self.show_empty_table()
                    # --- 结束替换 ---

                    # 如果有保存的初始图像
                    if len(self.logTable.saved_images_ini) > 0:
                        if len(self.colors) < cls_id:
                            self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in
                                           range(cls_id+1)]
                        image = drawRectBox(image, bbox, alpha=0.2, addText=label,
                                            color=self.colors[cls_id])  # 绘制检测框和标签

            # 设置新的尺寸并调整图像尺寸
            new_width = 1080
            new_height = int(new_width * (9 / 16))
            resized_image = cv2.resize(image, (new_width, new_height))
            resized_frame = cv2.resize(frame, (new_width, new_height))

            # 根据显示模式显示处理后的图像或原始图像
            if self.display_mode == "叠加显示":
                self.image_placeholder.image(resized_image, channels="BGR", caption="识别画面")
            else:
                self.image_placeholder.image(resized_frame, channels="BGR", caption="原始画面")
                self.image_placeholder_res.image(resized_image, channels="BGR", caption="识别画面")
        else:
            # 如果没有检测结果，显示空表格
            self.show_empty_table()

    def show_empty_table(self):
        """显示空表格"""
        empty_result = {
            "识别结果": "None",
            "位置": "[0, 0, 0, 0]",
            "面积": "0",
            "应力集中系数": "0.00",
            "风险等级": "无",
            "力学风险值": "无",
            "时间": "0.00s"
        }
        import pandas as pd
        empty_df = pd.DataFrame([empty_result])
        self.table_placeholder.table(empty_df)

    def frame_process(self, image, file_name, video_time=None, criticality_level=None):
        """
        处理并预测单个图像帧的内容（改进版：加入面积->mm^2 转换与尺度因子）。
        """
        # 预处理与模型预测（保持原逻辑）
        pre_img = self.model.preprocess(image)
        params = {'conf': self.conf_threshold, 'iou': self.iou_threshold}
        self.model.set_param(params)

        t1 = time.time()
        pred = self.model.predict(pre_img)
        t2 = time.time()
        use_time = t2 - t1

        det = pred[0] if pred else None
        detInfo = []
        select_info = ["全部目标"]
        all_results = []

        # ===== calibration defaults （若你在其他地方已定义，则会使用已有值） =====
        pixel_to_mm = getattr(self, "pixel_to_mm", 0.1)  # 1 pixel = 0.1 mm （可按相机标定改）
        area_to_stress_scale = getattr(self, "area_to_stress_scale", 0.8)
        # 说明：area_mm2 * area_to_stress_scale => 等效应力量级（方便与 σ_allow 比较）
        # 你可在 sidebar 中暴露 area_to_stress_scale 以便调节

        # 如果检测到目标
        if det is not None and len(det):
            det_info = self.model.postprocess(pred)

            if det_info and len(det_info):
                cnt = 0
                for info in det_info:
                    if not info:
                        continue

                    name = info.get('class_name', 'Unknown')
                    bbox = info.get('bbox', [0, 0, 0, 0])
                    cls_id = info.get('class_id', 0)

                    # 绘制检测框并返回像素面积
                    image, aim_frame_area_pixels = draw_detections(image, info, alpha=0.5)

                    # 假如 draw_detections 已经返回 mm^2，请根据需要调整；这里假设为像素面积
                    # 转为 mm^2
                    area_mm2 = float(aim_frame_area_pixels) * (pixel_to_mm ** 2)

                    # 默认应力集中系数
                    Kt = float(info.get('stress_concentration_factor', 1.0))

                    # 材料许用应力字典（MPa）
                    MATERIAL_STRENGTH = {
                        "钢 Q235": 250,
                        "钢 45#": 355,
                        "铝合金 6061": 275,
                        "复合材料": 200,
                        "混凝土": 40,
                        "自定义材料": 300
                    }

                    # 读取 UI 设置（若未设置则取默认）
                    selected_material = getattr(self, "selected_material", "钢 Q235")
                    safety_factor = max(getattr(self, "safety_factor", 2.0), 1e-3)
                    σ_nominal = MATERIAL_STRENGTH.get(selected_material, 250)
                    σ_allow = σ_nominal / safety_factor  # MPa

                    # ===== 关键：把面积(mm^2)变成“等效应力量级” =====
                    # 等效值 E_eq = area_mm2 * area_to_stress_scale * Kt
                    # R = E_eq / σ_allow  （无量纲）
                    E_eq = area_mm2 * area_to_stress_scale * Kt
                    R = E_eq / max(σ_allow, 1e-4)

                    # 获取风险敏感度（若类中未定义，则默认 1.0）
                    risk_threshold = getattr(self, "risk_threshold", 1.0)

                    # 基于 R 与 risk_threshold 的绝对阈值定义风险等级（你可以调整这些阈值）
                    # 这里采用绝对阈值，不再直接用像素级阈值
                    if R < 0.2 * risk_threshold:
                        level = "低风险"
                    elif R < 0.5 * risk_threshold:
                        level = "中风险"
                    elif R < 1.0 * risk_threshold:
                        level = "高风险"
                    else:
                        level = "严重风险"

                    info['area'] = int(aim_frame_area_pixels)
                    info['area_mm2'] = round(area_mm2, 3)
                    info['stress_concentration_factor'] = Kt
                    info['mechanics_risk'] = f"R={R:.3f}, E_eq={E_eq:.3f}MPa, σ_allow={σ_allow:.1f}MPa"
                    info['criticality_level'] = level

                    # 构建结果字典（用于前端展示）
                    result_data = {
                        "识别结果": name,
                        "位置": str(bbox),
                        "面积(pix)": int(aim_frame_area_pixels),
                        "面积(mm²)": info['area_mm2'],
                        "应力集中系数": f"{Kt:.2f}",
                        "风险等级": level,
                        "力学风险值": info['mechanics_risk'],
                        "时间": video_time if video_time is not None else f"{use_time:.2f}s"
                    }

                    all_results.append(result_data)

                    # 写日志
                    self.logTable.add_log_entry(
                        file_name,
                        name,
                        bbox,
                        int(aim_frame_area_pixels),
                        Kt,
                        level,
                        info['mechanics_risk'],
                        video_time if video_time is not None else f"{use_time:.2f}s"
                    )

                    # 保存到 detInfo（供表格和选择使用）
                    detInfo.append([
                        name,
                        bbox,
                        int(aim_frame_area_pixels),
                        float(Kt),
                        level,
                        info['mechanics_risk'],
                        (video_time if video_time is not None else f"{use_time:.2f}s"),
                        cls_id
                    ])

                    select_info.append(f"{name}-{cnt}")
                    cnt += 1

                    # 在图上绘制带颜色的框和注释（根据 level）
                    image = self.draw_mechanics_annotations(image, info)

                # 展示表格
                if all_results:
                    import pandas as pd
                    results_df = pd.DataFrame(all_results)
                    self.table_placeholder.table(results_df)
                else:
                    self.show_empty_table()
            else:
                self.show_empty_table()
        else:
            self.show_empty_table()

        return image, detInfo, select_info

    def frame_table_process(self, frame, caption):
        # 显示画面并更新结果
        self.image_placeholder.image(frame, channels="BGR", caption=caption)

        # 更新检测结果
        detection_result = "None"
        detection_location = "[0, 0, 0, 0]"
        detection_confidence = str(random.random())
        detection_time = "0.00s"

        # 使用 display_detection_results 函数显示结果
        res = concat_results(detection_result, detection_location, detection_confidence, detection_time)
        self.table_placeholder.table(res)
        # 添加适当的延迟
        cv2.waitKey(1)

    def draw_mechanics_annotations(self, image, info, alpha=0.2):
        """
        绘制力学分析标注并根据风险等级设定 bbox 颜色。
        info 需要包含：
            - class_name
            - bbox
            - criticality_level
            - stress_concentration_factor
            - area / area_mm2（可选）
        """
        name = info.get('class_name', 'Unknown')
        bbox = info.get('bbox', [0, 0, 0, 0])
        risk_level = info.get('criticality_level', '无')
        stress_factor = info.get('stress_concentration_factor', 1.0)

        # 风险到颜色映射（BGR）
        color_map = {
            "低风险": (0, 200, 0),  # 绿色
            "中风险": (0, 200, 200),  # 黄色-青（看起来像黄色）
            "高风险": (0, 140, 255),  # 橙色
            "严重风险": (0, 0, 255),  # 红色
            "无": (255, 0, 0)  # 蓝色/默认
        }
        color = color_map.get(risk_level, (255, 0, 0))

        # 绘制 bbox
        try:
            x1, y1, x2, y2 = bbox
            thickness = max(2, int(adjust_parameter(image.shape[:2]) * 3))
            cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=thickness)
        except Exception:
            # bbox 可能是字符串或异常格式，忽略绘制
            pass

        # 构建注释文本
        area_mm2 = info.get('area_mm2', None)
        area_text = f"面积(mm²):{area_mm2}" if area_mm2 is not None else f"面积:{info.get('area', 0)}px²"
        mechanics_label = f"{name} | 风险:{risk_level} | Kt:{stress_factor:.1f}"
        # 在 bbox 顶部绘制文字（用 draw_with_chinese 保持中文）
        try:
            text_pos_x = int(bbox[0]) if isinstance(bbox, (list, tuple, np.ndarray)) else 10
            text_pos_y = int(bbox[1]) - 40 if isinstance(bbox, (list, tuple, np.ndarray)) else 10
            image = draw_with_chinese(image, mechanics_label, (text_pos_x, max(0, text_pos_y)), font_size=18,
                                      color=(int(color[2]), int(color[1]), int(color[0])))
            image = draw_with_chinese(image, area_text, (text_pos_x, max(0, text_pos_y + 20)), font_size=16,
                                      color=(int(color[2]), int(color[1]), int(color[0])))
        except Exception:
            pass

        return image

    def calculate_polygon_area(points):
        """
        计算多边形面积 - 增强版，考虑实际尺寸
        """
        if len(points) < 3:
            return 0

        # 计算像素面积
        pixel_area = cv2.contourArea(points)

        # 假设标定参数（实际应用中应从标定数据获取）
        pixel_to_mm = 0.1  # 1像素 = 0.1mm
        actual_area = pixel_area * (pixel_to_mm ** 2)

        return actual_area

    def setupMainWindow(self):
        """
        运行检测系统。
        如果侧边栏选择了“训练结果”，则切换到 show_results_page 页面；否则保持检测主页面逻辑。
        """
        # 路由：先判断当前页面
        if hasattr(self, 'page') and self.page == "训练结果":
            self.show_results_page()
            return

        # st.title(self.title)  # 显示系统标题
        st.write("--------")
        st.write("——————————————————欢迎使用我们的系统——————————————————")
        st.write("--------")  # 插入一条分割线

        # 创建列布局
        col1, col2, col3, col4, col5 = st.columns([2, 2, 1, 2, 1])

        # 在第一列设置显示模式的选择
        with col1:
            self.display_mode = st.radio("单/双画面显示设置", ["叠加显示", "对比显示"])

        # 根据显示模式创建用于显示视频画面的空容器
        if self.display_mode == "叠加显示":
            self.image_placeholder = st.empty()
            if not self.logTable.saved_images_ini:
                self.image_placeholder.image(load_default_image(), caption="原始画面")
        else:  # "双画面显示"
            self.image_placeholder = st.empty()
            self.image_placeholder_res = st.empty()
            if not self.logTable.saved_images_ini:
                self.image_placeholder.image(load_default_image(), caption="原始画面")
                self.image_placeholder_res.image(load_default_image(), caption="识别画面")

        # 显示用的进度条
        self.progress_bar = st.progress(0)

        # 创建表格占位符
        self.table_placeholder = st.empty()

        # 只在有数据时显示表格，否则不显示空表格
        if hasattr(self, 'logTable') and len(self.logTable.saved_results) > 0:
            # 显示第一个检测结果作为预览
            try:
                first_result = self.logTable.saved_results[0][0]  # 获取第一个检测的第一个结果
                preview_row = {
                    "识别结果": first_result[0] if len(first_result) > 0 else "None",
                    "位置": str(first_result[1]) if len(first_result) > 1 else "[0,0,0,0]",
                    "面积": int(first_result[2]) if len(first_result) > 2 else 0,
                    "应力集中系数": f"{float(first_result[3]):.2f}" if len(first_result) > 3 else "0.00",
                    "风险等级": first_result[4] if len(first_result) > 4 else "无",
                    "力学风险值": first_result[5] if len(first_result) > 5 else "无",
                    "时间": first_result[6] if len(first_result) > 6 else "0.00s"
                }
                self.table_placeholder.table([preview_row])
            except Exception as e:
                print("初始化表格时出错:", e)
                # 不显示任何表格，而不是显示空表格

        # 创建一个导出结果的按钮
        st.write("---------------------")
        if st.button("导出结果"):
            self.logTable.save_to_csv()

            if self.uploaded_video is None:
                name_in = None
            else:
                name_in = self.uploaded_video.name

            res = self.logTable.save_frames_file(fps = self.FPS,video_name = name_in)
            st.write("识别结果文件已经保存：" + self.saved_log_data)
            if res:
                st.write(f"结果的目标文件已经保存：{res}")
            self.logTable.clear_data()

        # 显示所有结果记录的空白表格
        self.log_table_placeholder = st.empty()
        self.logTable.update_table(self.log_table_placeholder)

        # 在第五列设置一个空的停止按钮占位符
        with col5:
            st.write("")
            self.close_placeholder = st.empty()

        # 在第二列处理目标过滤
        # with col2:
        #     self.selectbox_placeholder = st.empty()
        #     detected_targets = ["全部目标"]  # 初始化目标列表

             # 遍历并显示检测结果
        #     for i, info in enumerate(self.logTable.saved_results):
        #         name, bbox, conf, use_time, cls_id = info
        #         detected_targets.append(name + "-" + str(i))
        #     self.selectbox_target = self.selectbox_placeholder.selectbox("目标过滤", detected_targets)

        #     # 处理目标过滤的选择
        #     for i, info in enumerate(self.logTable.saved_results):
        #         name, bbox, conf, use_time, cls_id = info
        #         if self.selectbox_target == name + "-" + str(i):
        #             self.toggle_comboBox(i)
        #         elif self.selectbox_target == "全部目标":
        #            self.toggle_comboBox(-1)

        # 在第四列设置一个开始运行的按钮
        with col4:
            st.write("")
            # 检查是否上传了图片
            if self.uploaded_file is not None:
                st.info(f"已上传图片: {self.uploaded_file.name}")
                # 自动开始检测
                self.process_camera_or_file()
            else:
                # 显示按钮
                run_button = st.button("开始检测")
                if run_button:
                    self.process_camera_or_file()
                else:
                    # 如果没有保存的图像，则显示默认图像
                    if not self.logTable.saved_images_ini:
                        self.image_placeholder.image(load_default_image(), caption="原始画面")
                        if self.display_mode == "对比显示":
                            self.image_placeholder_res.image(load_default_image(), caption="识别画面")

            # 自动启动摄像头检测和显示实时性能的
        if self.page == "检测" and self.selected_camera != "摄像头检测关闭":
            if not hasattr(self, 'camera_started') or not self.camera_started:
                self.camera_started = True
                self.process_camera_or_file()

        if self.selected_camera != "摄像头检测关闭" and self.display_mode == "叠加显示":
            st.sidebar.markdown("### 实时性能")
            st.sidebar.metric("FPS", f"{self.FPS:.1f}")
            st.sidebar.metric("处理时间", f"{self.detection_time:.2f}s")

            # 添加结果筛选功能
        if self.logTable.saved_results:
            st.sidebar.subheader("结果筛选")
            # 构造目标名列表（带索引以保证唯一）
            target_names = [res[0] if len(res) > 0 else "None" for res in self.logTable.saved_results]
            unique_names = sorted(list(dict.fromkeys(target_names)))
            all_targets = ["全部目标"] + unique_names
            selected_target = st.sidebar.selectbox("选择目标", all_targets)

            # 将 saved_results 转为字典列表，统一列头
            rows = []
            for res in self.logTable.saved_results:
                row = {
                    "识别结果": res[0] if len(res) > 0 else "",
                    "位置": str(res[1]) if len(res) > 1 else "",
                    "面积": int(res[2]) if len(res) > 2 else 0,
                    "应力集中系数": f"{float(res[3]):.2f}" if len(res) > 3 else "0.00",
                    "风险等级": res[4] if len(res) > 4 else "无",
                    "力学风险值": res[5] if len(res) > 5 else "无",
                    "时间": res[6] if len(res) > 6 else ""
                }
                rows.append(row)

            df_all = pd.DataFrame(rows)

            if selected_target == "全部目标":
                if not df_all.empty:
                    self.table_placeholder.table(df_all)
            else:
                df_filtered = df_all[df_all["识别结果"] == selected_target]
                if not df_filtered.empty:
                    self.table_placeholder.table(df_filtered)





# 实例化并运行应用
if __name__ == "__main__":
    app = Detection_UI()
    app.setupMainWindow()
