# main.py
from utils.pdf_handler import PDFHandler
from utils.engine import LayoutEngine, OCREngine
from utils.processor import DocumentProcessor
import time
from functools import wraps

def time_it(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed = end_time - start_time

        if elapsed < 1:
            elapsed_str = f"{elapsed * 1000:.2f}ms"
        else:
            elapsed_str = f"{elapsed:.2f}s"

        print(f"Function '{func.__name__}' executed in {elapsed_str}")
        return result

    return wrapper

@time_it
def main():
    # 配置
    PDF_PATH = "data/atten.pdf"
    OUTPUT_DIR = "output"
    MODEL_PATH = "models/DocLayout-YOLO-DocStructBench"
    
    # 1. 初始化引擎
    pdf_handler = PDFHandler(PDF_PATH)
    layout_engine = LayoutEngine(MODEL_PATH)
    ocr_engine = OCREngine(model_dir="models")
    
    # 2. 执行处理
    processor = DocumentProcessor(pdf_handler, layout_engine, ocr_engine, OUTPUT_DIR)
    document = processor.process()
    
    # 3. 生成结果 (可以进一步封装成 Exporter 类)
    md_content = ""
    for page in document.pages:
        for elem in page.get_sorted_elements():
            md_content += elem.to_markdown()
            
    with open(f"{OUTPUT_DIR}/result.md", "w", encoding="utf-8") as f:
        f.write(md_content)
    
    print("Done!")

if __name__ == "__main__":
    main()