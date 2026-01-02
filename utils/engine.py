# engines.py
import cv2
import numpy as np
from doclayout_yolo import YOLOv10
from transformers import TrOCRProcessor
from optimum.onnxruntime import ORTModelForVision2Seq
from zhipuai import ZhipuAI
from PIL import Image

import torch
import numpy as np
from doclayout_yolo import YOLOv10
from huggingface_hub import snapshot_download

class LayoutEngine:
    def __init__(self, model_dir: str = None, conf: float = 0.2, device: str = "cpu"):
        if model_dir is None:
            model_dir = self.download_model()
            
        model_path = f"{model_dir}/doclayout_yolo_docstructbench_imgsz1024.pt"
        self.model = YOLOv10(model_path)
        self.conf = conf
        self.device = device
        self.names = self.model.names  # 类别映射字典

    @staticmethod
    def download_model():
        return snapshot_download(
            repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
            local_dir="./models/DocLayout-YOLO-DocStructBench",
            revision="main",
        )

    def detect(self, image: np.ndarray, iou_threshold: float = 0.1):
        """
        执行检测并返回过滤后的元素
        :param image: 输入图像 (NumPy array, RGB)
        :param iou_threshold: 过滤重叠框的 IOU 阈值
        :return: List of dicts [{"bbox": [x0,y0,x1,y1], "label": "text", "conf": 0.9}]
        """
        results = self.model.predict(
            image,
            imgsz=1024,
            conf=self.conf,
            device=self.device,
            verbose=False
        )[0]

        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()

        kept_indices = self._filter_overlapping_boxes(boxes, iou_threshold)

        final_elements = []
        for idx in kept_indices:
            final_elements.append({
                "bbox": [int(x) for x in boxes[idx]],
                "label": self.names[int(classes[idx])],
                "conf": float(scores[idx])
            })
            
        return final_elements

    def _filter_overlapping_boxes(self, boxes: np.ndarray, iou_threshold: float) -> list:
        n = len(boxes)
        if n == 0:
            return []

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        to_remove = set()
        
        for i in range(n):
            if i in to_remove:
                continue
            for j in range(i + 1, n):
                if j in to_remove:
                    continue
                
                iou = self._compute_iou(boxes[i], boxes[j])
                
                if iou > iou_threshold:
                    # 谁面积小就删除谁
                    if areas[i] >= areas[j]:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        # 如果 i 被删除了，就不需要再拿 i 去比对剩下的了
                        break
        
        return [i for i in range(n) if i not in to_remove]

    @staticmethod
    def _compute_iou(box1, box2):
        """计算两个框的交并比"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        iou = inter_area / (area1 + area2 - inter_area + 1e-6)
        return iou

class OCREngine:
    def __init__(self, model_dir: str):
        self.processor = TrOCRProcessor.from_pretrained('breezedeus/pix2text-mfr')
        self.model = ORTModelForVision2Seq.from_pretrained(
            'breezedeus/pix2text-mfr', cache_dir=model_dir, use_cache=False
        )

    def parse_formula(self, image_path: str) -> str:
        img = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

class TranslationEngine:
    def __init__(self, api_key: str):
        self.client = ZhipuAI(api_key=api_key)

    def translate_text(self, text: str) -> str:
        pass