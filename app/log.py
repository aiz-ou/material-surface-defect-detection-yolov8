import os
import time
# from turtle import position

import cv2
import pandas as pd
from QtFusion.path import abs_path
from PIL import Image
import numpy as np
from datetime import datetime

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


class ResultLogger:
    def __init__(self):
        """
        初始化ResultLogger类。
        """
        self.results_df = pd.DataFrame(columns = ['文件路径', '识别结果', '位置', '面积', '应力集中系数', '风险等级', '力学风险值', '时间'])

    # 在 log.py 中找到 ResultLogger 类，替换 concat_results 为下面内容
    def concat_results(self, result, location, area, risk_level=None, mechanics_risk=None, time=None):
        """
        将检测结果拼接到内部 DataFrame 中（兼容不同参数数目）。
        允许 risk_level / mechanics_risk / time 为可选参数（兼容旧调用）。
        返回更新后的 DataFrame。
        """
        # 规范化字段
        result_str = str(result) if result is not None else "unknown"
        # 位置可能是 list/tuple/np.ndarray，转换为字符串
        try:
            if isinstance(location, (list, tuple,)):
                loc_str = str(list(location))
            else:
                loc_str = str(location)
        except Exception:
            loc_str = str(location)

        area_str = str(area) if area is not None else "0"
        risk_level_str = str(risk_level) if risk_level is not None else ""
        mechanics_risk_str = str(mechanics_risk) if mechanics_risk is not None else ""
        time_str = str(time) if time is not None else ""

        result_data = {
            "识别结果": [result_str],
            "位置": [loc_str],
            "面积": [area_str],
            "风险等级": [risk_level_str],
            "力学风险值": [mechanics_risk_str],
            "时间": [time_str]
        }

        new_row = pd.DataFrame(result_data)
        self.results_df = pd.concat([self.results_df, new_row], ignore_index=True)
        return self.results_df


class LogTable:
    def __init__(self, csv_file_path=None):
        """
        初始化类实例。

        Args:
            csv_file_path (str): 保存初始数据的CSV文件路径。
        """
        self.csv_file_path = csv_file_path
        self.saved_images = []
        self.saved_target_images = []
        self.saved_images_ini = []
        self.saved_results = []

        columns = ['文件路径', '识别结果', '位置', '面积', '应力集中系数', '风险等级', '力学风险值', '时间']
        # 尝试从CSV文件加载数据，如果失败则创建一个空的DataFrame
        # 检查CSV文件是否存在
        if csv_file_path and os.path.exists(csv_file_path):
            try:
                # 从CSV文件加载数据
                self.data = pd.read_csv(csv_file_path, encoding='utf-8')
            except Exception as e:
                print(f"从CSV文件加载数据时出错: {e}")
                self.data = pd.DataFrame(columns=columns)
        else:
            # 如果文件不存在，创建一个带有初始表头的空DataFrame
            self.data = pd.DataFrame(columns=columns)
            if csv_file_path:
                # 保存空DataFrame到CSV文件
                self.data.to_csv(csv_file_path, index=False, header=True)

    def add_frames(self, image, detInfo, img_ini):
        self.saved_images.append(image)
        self.saved_images_ini.append(img_ini)
        self.saved_results = detInfo
        if detInfo:
            self.saved_target_images.append(image)
        # print('____')
        # print(detInfo)
        # print('____')

    def clear_frames(self):
        self.saved_images = []
        self.saved_images_ini = []
        self.saved_results = []
        self.saved_target_images = []

    def save_frames_file(self,fps = 30,video_name = 'save', video_time = None):

        if self.saved_images:  # 检查列表是否不为空
            # 执行保存操作
            now_time = time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
            if len(self.saved_images) == 1:
                # 只有一张图像时，保存为图片
                file_name = abs_path('tempDir/pic_' + str(now_time) + '.png', path_type="current")
                cv2.imwrite(file_name, self.saved_images[0])
                return file_name
            else:
                # 为图像序列时，保存为视频
                height, width, layers = self.saved_images[0].shape
                size = (width, height)
                save_name = 'camera' if video_name is None else video_name
                file_name = abs_path('tempDir/' + str(save_name) + '.avi', path_type="current")

                out = cv2.VideoWriter(file_name, cv2.VideoWriter_fourcc(*'DIVX'), fps, size)
                for img in self.saved_images:
                    out.release()
                    return file_name
                return False

                # # 保存视频和摄像头目标截图
                # if video_name is None:
                #     camera_savepath = './tempDir/camera'
                #     if not os.path.exists(camera_savepath):
                #         os.makedirs(camera_savepath)
                #
                #     try:
                #         for imgid in range(len(self.saved_target_images)):
                #             file_name = abs_path(camera_savepath + '/' + str(imgid + 1) + '.jpg', path_type="current")
                #             # cv2.imwrite(file_name, self.saved_target_images[imgid])
                #             save_chinese_image(file_name, self.saved_target_images[imgid])
                #     except:
                #         pass
                # else:
                #     video_savepath = './tempDir/' + video_name
                #     if not os.path.exists(video_savepath):
                #         os.makedirs(video_savepath)
                #
                #     try:
                #         for imgid in range(len(self.saved_target_images)):
                #             # 将字符串转换为 datetime 对象
                #             time_obj = datetime.strptime(video_time, "%H:%M:%S")
                #
                #             # 将 datetime 对象格式化为所需的字符串格式
                #             formatted_time = time_obj.strftime("%H_%M_%S")
                #             file_name = abs_path(video_savepath + '/' + formatted_time + '_' + str(imgid + 1) + '.jpg', path_type="current")
                #             # cv2.imwrite(file_name, self.saved_target_images[imgid])
                #             save_chinese_image(file_name, self.saved_target_images[imgid])
                #     except:
                #         pass

    def add_log_entry(self, file_name, name, bbox, area, stress_factor=None, risk_level=None, mechanics_risk=None,
                      time_spent=None):
        """
        向日志中添加一条新记录（包含所有字段）。
        返回更新后的 DataFrame（self.data）。
        """
        try:
            # 规范化输入
            file_path = str(file_name) if file_name else "unknown"
            recognition_result = str(name) if name else "unknown"

            # bbox 可以是 list / tuple / np.ndarray / dict / str 等，将其安全地转为字符串
            try:
                import numpy as _np
                if isinstance(bbox, _np.ndarray):
                    position_str = str(bbox.tolist())
                elif isinstance(bbox, (list, tuple)):
                    position_str = str(list(bbox))
                else:
                    position_str = str(bbox)
            except Exception:
                position_str = str(bbox)

            area_str = str(area) if area is not None else "0"
            stress_factor_str = str(stress_factor) if stress_factor is not None else "1.00"
            risk_level_str = str(risk_level) if risk_level is not None else "无"
            mechanics_risk_str = str(mechanics_risk) if mechanics_risk is not None else "无"
            time_str = str(time_spent) if time_spent is not None else "0.00s"

            new_entry = pd.DataFrame([[
                file_path,
                recognition_result,
                position_str,
                area_str,
                stress_factor_str,
                risk_level_str,
                mechanics_risk_str,
                time_str
            ]], columns=['文件路径', '识别结果', '位置', '面积', '应力集中系数', '风险等级', '力学风险值', '时间'])

            self.data = pd.concat([self.data, new_entry], ignore_index=True)
            return self.data

        except Exception as e:
            print(f"添加日志条目时出错: {e}")
            return self.data

    def clear_data(self):
        columns = ['文件路径', '识别结果', '位置', '面积', '应力集中系数', '风险等级', '力学风险值', '时间']
        self.data = pd.DataFrame(columns=columns)

    def save_to_csv(self):
        try:
            # 只保存有效数据（非空数据）
            valid_data = self.data.dropna()
            if not valid_data.empty:
                valid_data.to_csv(self.csv_file_path, index=False, encoding='utf-8', mode='a', header=False)
        except Exception as e:
            print(f"保存CSV时出错: {e}")

    def update_table(self, log_table_placeholder):
        """
        更新表格，显示最新的500条记录。

        Args:
            log_table_placeholder: Streamlit的表格占位符

        Returns:
            None
        """
        # 判断DataFrame的长度是否超过500
        try:
            # 过滤掉无效数据
            valid_data = self.data.dropna()

            if len(valid_data) > 500:
                display_data = valid_data.head(500)
            else:
                display_data = valid_data

            log_table_placeholder.table(display_data)
        except Exception as e:
            print(f"更新表格时出错: {e}")
