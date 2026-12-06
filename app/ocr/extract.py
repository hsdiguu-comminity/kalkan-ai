from typing import Dict, Any, List
import pytesseract
from PIL import Image
from app.ocr.preprocess import preprocess_image

class OCRExtractor:
    def __init__(self, lang: str = "tur+eng"):
        self.lang = lang

    def extract_text(self, image_bytes: bytes) -> str:
        """
        Ön işlenmiş görselden metin çıkarır.
        """
        processed_img = preprocess_image(image_bytes)
        pil_img = Image.fromarray(processed_img)
        text = pytesseract.image_to_string(pil_img, lang=self.lang)
        return text.strip()

    def process_and_forward(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Ekran görüntüsünden metni çıkarır ve sınıflandırıcıya iletilmeye
        uygun risk formatında yapılandırır.
        """
        extracted_text = self.extract_text(image_bytes)
        
        reasons: List[str] = []
        if not extracted_text:
            return {
                "risk_level": "Bilinmiyor",
                "extracted_text": "",
                "reasons": ["Görselden okunabilir herhangi bir metin çıkarılamadı."]
            }

        reasons.append("Ekran görüntüsünden metin başarıyla ayrıştırıldı.")
        
        return {
            "risk_level": "İnceleniyor",
            "extracted_text": extracted_text,
            "reasons": reasons
        }