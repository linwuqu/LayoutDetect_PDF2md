# models.py
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any

class BaseElement(ABC):
    def __init__(self, bbox: Tuple[float, float, float, float], page_num: int):
        self.bbox = bbox  # (x0, y0, x1, y1)
        self.page_num = page_num

    def contains_point(self, cx: float, cy: float) -> bool:
        x0, y0, x1, y1 = self.bbox
        return x0 <= cx <= x1 and y0 <= cy <= y1

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def to_markdown(self) -> str:
        pass

class TextElement(BaseElement):
    def __init__(self, bbox, page_num, content: str, category: str):
        super().__init__(bbox, page_num)
        self.content = content
        self.category = category

    def to_markdown(self) -> str:
        if self.category == "title":
            return f"# {self.content}\n"
        if self.category in ("figure_caption", "table_caption", "table_footnote"):
            return f'<PAD><div style="text-align: center;">{self.content}</div><PAD>\n'
        return f"{self.content}\n\n"

    def to_dict(self):
        return {"type": "text", "bbox": self.bbox, "content": self.content, "category": self.category}

class ImageElement(BaseElement):
    def __init__(self, bbox, page_num, image_path: str, label: str):
        super().__init__(bbox, page_num)
        self.image_path = image_path
        self.label = label

    def to_markdown(self) -> str:
        width = round((self.bbox[2] - self.bbox[0]) * 0.4)
        return (f'<PAD><div style="text-align: center;">'
                f'<img src="{self.image_path}" alt="{self.label}" style="width: {width}px; height: auto;">'
                f'</div><PAD>\n')

    def to_dict(self):
        return {"type": "image", "bbox": self.bbox, "image_path": self.image_path, "label": self.label}

class FormulaElement(BaseElement):
    def __init__(self, bbox, page_num, image_path: str, formula_text: str):
        super().__init__(bbox, page_num)
        self.image_path = image_path
        self.formula_text = formula_text

    def to_markdown(self) -> str:
        return f'<PAD><div style="text-align: center;">${self.formula_text}$</div><PAD>\n'

    def to_dict(self):
        return {"type": "formula", "bbox": self.bbox, "formula_text": self.formula_text}

class Page:
    def __init__(self, page_num: int):
        self.page_num = page_num
        self.elements: List[BaseElement] = []

    def add_element(self, element: BaseElement):
        self.elements.append(element)

    def get_sorted_elements(self):
        # 按 y 坐标排序
        return sorted(self.elements, key=lambda e: e.bbox[1])

class Document:
    def __init__(self, file_name: str):
        self.file_name = file_name
        self.pages: List[Page] = []

    def add_page(self, page: Page):
        self.pages.append(page)