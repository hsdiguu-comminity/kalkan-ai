import cv2
import numpy as np
from PIL import Image
import io

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    OCR doğruluğunu artırmak için ekran görüntüsünü ön işlemeden geçirir:
    - Grayscale dönüşümü
    - Gürültü azaltma (GaussianBlur)
    - Adaptif eşikleme (Adaptive Thresholding)
    """
    # Byte dizisini numpy array'e ve cv2 formatına çevir
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Geçersiz görsel formatı veya bozuk dosya.")

    # Gri tonlamaya dönüştür
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Kontrast artırma ve hafif bulanıklaştırma ile parazitleri temizle
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Adaptif eşikleme ile metin alanlarını belirginleştir (Otsu thresholding)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh