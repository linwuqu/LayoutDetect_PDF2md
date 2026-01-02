# processor.py
import os
import cv2
from utils.model import Document, Page, TextElement, ImageElement, FormulaElement
from utils.pdf_handler import PDFHandler
from utils.engine import LayoutEngine, OCREngine

class DocumentProcessor:
    def __init__(self, pdf_handler: PDFHandler, layout_engine: LayoutEngine, ocr_engine: OCREngine, output_dir):
        self.pdf = pdf_handler
        self.layout_engine = layout_engine
        self.ocr_engine = ocr_engine
        self.output_dir = output_dir

    def process(self) -> Document:
        doc_obj = Document(os.path.basename(self.pdf.doc.name))
        
        for i in range(self.pdf.get_page_count()):
            page_num = i + 1
            print(f"Processing page {page_num}...")
            
            page_obj = Page(page_num)
            image = self.pdf.get_page_image(i)
            words = self.pdf.get_page_words(i)
            
            detections = self.layout_engine.detect(image)

            for idx, det in enumerate(detections):
                bbox = det["bbox"]
                label = det["label"]
                
                if label in ["figure", "table", "isolate_formula"]:
                    # 处理图像/公式
                    element = self._handle_visual_element(image, bbox, label, page_num, idx)
                elif label == "abandon":
                    continue
                else:
                    # 处理文本逻辑
                    # 匹配在该 bbox 范围内的所有单词
                    matched_text_list = [w["text"] for w in words if self._point_in_bbox(w, bbox)]
                    if not matched_text_list:
                        continue
                        
                    content = " ".join(matched_text_list)
                    element = TextElement(bbox, page_num, content, label)
                    
                if element:
                    page_obj.add_element(element)
            
            doc_obj.add_page(page_obj)
        return doc_obj

    def _handle_visual_element(self, page_image, bbox, label, page_num, idx):
        x0, y0, x1, y1 = map(int, bbox)
        # 增加边界检查，防止切片越界
        h, w = page_image.shape[:2]
        crop = page_image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        
        path = os.path.join(self.output_dir + "/temp", f"page{page_num}_idx{idx}_{label}.png")
        cv2.imwrite(path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        
        if label == "isolate_formula":
            formula = self.ocr_engine.parse_formula(path)
            return FormulaElement(bbox, page_num, path, formula)
        
        # figure 或 table 统一作为 ImageElement
        return ImageElement(bbox, page_num, path, label)

    def _point_in_bbox(self, word, bbox):
        # word["cx"], word["cy"] 是中心点坐标
        return bbox[0] <= word["cx"] <= bbox[2] and bbox[1] <= word["cy"] <= bbox[3]