# -*- coding: utf-8 -*-
import cv2  # 导入OpenCV库，用于处理图像和视频
import torch
from QtFusion.models import Detector, HeatmapGenerator  # 从QtFusion库中导入Detector抽象基类
from rich import box

from chinese_name_list import Chinese_name  # 从datasets库中导入Chinese_name字典，用于获取类别的中文名称
from ultralytics import YOLO  # 从ultralytics库中导入YOLO类，用于加载YOLO模型
from ultralytics.utils.torch_utils import select_device  # 从ultralytics库中导入select_device函数，用于选择设备
import os
import numpy as np
from scipy import stats
device = "cuda:0" if torch.cuda.is_available() else "cpu"   #可先确认是否有gpu

ini_params = {
    'device': device,  # 设备类型，带GPU选择GPU
    'conf': 0.25,  # 物体置信度阈值
    'iou': 0.5,  # 用于非极大值抑制的IOU阈值
    'classes': None,  # 类别过滤器，这里设置为None表示不过滤任何类别
    'verbose': False
}


def count_classes(det_info, class_names):
    """
    统计检测信息中每个类别的数量。

    :param det_info: 检测信息列表，每个项目都是类似的列表，如 [class_name, bbox, conf, class_id]
    :param class_names: 所有可能的类名列表
    :return: 每个类别计数的列表
    """
    count_dict = {name: 0 for name in class_names}  # 创建一个字典，用于存储每个类别的数量
    for info in det_info:  # 遍历检测信息
        class_name = info['class_name']  # 获取类别名称
        if class_name in count_dict:  # 如果类别名称在字典中
            count_dict[class_name] += 1  # 将该类别的数量加1

    # 将字典转换为与 class_names 相同顺序的列表
    count_list = [count_dict[name] for name in class_names]  # 将字典转换为列表，列表的顺序与class_names相同
    return count_list  # 返回列表


class Web_Detector(Detector):  # 定义YOLOv8Detector类，继承自Detector类
    def __init__(self, params=None):  # 定义构造函数
        super().__init__(params)  # 调用父类的构造函数
        self.model = None
        self.img = None  # 初始化图像为None
        self.names = list(Chinese_name.values())  # 获取所有类别的中文名称
        self.params = params if params else ini_params  # 如果提供了参数则使用提供的参数，否则使用默认参数
        self.mechanics_analyzer = MechanicsAnalyzer()  #进行力学分析
        self.material_database = self._load_material_database()

    def load_model(self, model_path):  # 定义加载模型的方法
        self.device = select_device(self.params['device'])  # 选择设备
        # print(os.path.basename(model_path)[:3])
        if os.path.basename(model_path)[:3] == 'seg':
            task = 'segment'
        else:
            task = 'detect'
        self.model = YOLO(model_path, task=task)
        names_dict = self.model.names  # 获取类别名称字典
        self.names = [Chinese_name[v] if v in Chinese_name else v for v in names_dict.values()]  # 将类别名称转换为中文
        self.model(torch.zeros(1, 3, *[self.imgsz] * 2).to(self.device).
                   type_as(next(self.model.model.parameters())))  # 预热
        
    def preprocess(self, img):  # 定义预处理方法
        self.img = img  # 保存原始图像
        return img  # 返回处理后的图像

    def predict(self, img):  # 定义预测方法
        results = self.model(img, **ini_params)
        return results

    def postprocess(self, pred, aim_id=None):  # 定义后处理方法
        results = []  # 初始化结果列表
        if not pred or len(pred) == 0:
            return results

        # 直接遍历 boxes
        for i, box in enumerate(pred[0].boxes):
            try:
                class_id = int(box.cls.cpu().item())
                bbox = box.xyxy.cpu().squeeze().tolist()
                if isinstance(bbox, float):  # 单个值的情况
                    continue
                bbox = [int(coord) for coord in bbox]

                # 计算缺陷面积
                area = max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))

                # 确保 class_id 在有效范围内
                if class_id >= len(self.names):
                    class_name = f"unknown_class_{class_id}"
                else:
                    class_name = self.names[class_id]

                result = {
                    "class_name": self.names[class_id],  # 类别名称
                    "bbox": bbox,  # 边界框
                    "score": box.conf.cpu().squeeze().item(),  # 置信度
                    "class_id": class_id,  # 类别ID
                    "mask": pred[0].masks[aim_id].xy if pred[0].masks is not None else None  # 边界框
                }
                # 添加力学分析
                material_params = self.material_database.get('steel_Q235')  # 默认材料
                mechanics_analysis = self.mechanics_analyzer.calculate_mechanics_risk(
                    result, material_params
                )
                result.update(mechanics_analysis)

                results.append(result)
                print(f"Detection {i}: {result}")

            except Exception as e:
                print(f"Error processing box {i}: {e}")
                continue

            print(f"Total detections processed: {len(results)}")
            return results


    def set_param(self, params):
        self.params.update(params)

    def _load_material_database(self):
        """加载材料力学参数数据库"""
        return {
            'steel_Q235': {'yield_strength': 235, 'sensitivity': 1.0},
            'steel_45': {'yield_strength': 355, 'sensitivity': 0.8},
            'aluminum_6061': {'yield_strength': 275, 'sensitivity': 1.2},
            # 更多材料参数...
        }

    def postprocess(self, pred, aim_id=None):
        results = []
        for res in pred[0].boxes:
            for box in res:
                class_id = int(box.cls.cpu())
                bbox = box.xyxy.cpu().squeeze().tolist()
                bbox = [int(coord) for coord in bbox]

                # 计算缺陷面积
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

                result = {
                    "class_name": self.names[class_id],
                    "bbox": bbox,
                    "score": box.conf.cpu().squeeze().item(),
                    "class_id": class_id,
                    "area": area,
                    "mask": pred[0].masks[aim_id].xy if pred[0].masks is not None else None
                }

                # 添加力学分析
                material_params = self.material_database.get('steel_Q235')  # 默认材料
                mechanics_analysis = self.mechanics_analyzer.calculate_mechanics_risk(
                    result, material_params
                )
                result.update(mechanics_analysis)

                results.append(result)
        return results


class MechanicsAnalyzer:
    """力学特征分析器"""

    def __init__(self):
        self.stress_concentration_factors = {
                'ThermalCracking': 1.0,  # 裂纹应力集中系数
                'Chipping': 0.3,  # 剥落应力集中系数
                'pitting': 0.6,  # 点蚀应力集中系数
                'Rusting': 0.4,  # 生锈应力集中系数
                'Dirt' :  0.2  #污垢应力系数
        }


    def calculate_mechanics_risk(self, defect_info, material_params):
                """
                计算缺陷的力学风险等级
                """
                # 提取几何特征
                area = defect_info['area']
                perimeter = self._calculate_perimeter(defect_info['bbox'])
                aspect_ratio = self._calculate_aspect_ratio(defect_info['bbox'])

                # 计算应力集中影响
                stress_factor = self.stress_concentration_factors.get(
                    defect_info['class_name'], 1.0
                )

                # 综合风险评分
                geometry_risk = (area * aspect_ratio) / 1000
                mechanics_risk = geometry_risk * stress_factor

                # 考虑材料参数
                if material_params:
                    mechanics_risk *= material_params.get('sensitivity', 1.0)

                return {
                    'mechanics_risk': mechanics_risk,
                    'stress_concentration_factor': stress_factor,
                    'criticality_level': self._classify_criticality(mechanics_risk),
                    'geometry_features': {
                        'area': area,
                        'perimeter': perimeter,
                        'aspect_ratio': aspect_ratio
                    }
                }

    def _calculate_perimeter(self, bbox):
                """计算缺陷周长"""
                x1, y1, x2, y2 = bbox
                return 2 * ((x2 - x1) + (y2 - y1))

    def _calculate_aspect_ratio(self, bbox):
                """计算长宽比"""
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                return max(width / height, height / width) if min(width, height) > 0 else 1.0

    def _classify_criticality(self, risk_score):
                """根据风险评分分类严重程度"""
                if risk_score < 10:
                    return "低风险"
                elif risk_score < 25:
                    return "中风险"
                elif risk_score < 50:
                    return "高风险"
                else:
                    return "严重风险"

