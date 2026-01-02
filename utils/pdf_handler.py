# pdf_handler.py
import fitz
import numpy as np
from PIL import Image
import io

class PDFHandler:
    def __init__(self, pdf_path: str, resolution: int = 300):
        self.doc = fitz.open(pdf_path)
        self.resolution = resolution
        self.zoom = resolution / 72

    def get_page_count(self):
        return len(self.doc)

    def get_page_image(self, page_idx: int):
        page = self.doc[page_idx]
        matrix = fitz.Matrix(self.zoom, self.zoom)
        pix = page.get_pixmap(matrix=matrix)
        img_data = pix.tobytes("png")
        return np.array(Image.open(io.BytesIO(img_data)).convert("RGB"))

    def get_page_words(self, page_idx: int):
        page = self.doc[page_idx]
        raw_words = page.get_text("words")
        words = []
        for w in raw_words:
            words.append({
                "cx": (w[0] + w[2]) / 2 * self.zoom,
                "cy": (w[1] + w[3]) / 2 * self.zoom,
                "text": w[4]
            })
        return words

    def close(self):
        self.doc.close()