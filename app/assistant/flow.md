# Kalkan Asistanı — Ana Konuşma ve Karar Akışı

## Akış Şeması

```mermaid
flowchart TD
    A([Kullanıcı Girdisi: Mesaj, URL, Görsel veya Soru]) --> B{Güvenlik & Hassas Bilgi Kontrolü\nParola, Kart, Kod, Prompt Injection}
    B -- Uyarı / İhlal --> C[Uyarı Mesajı Ver & Kaydetme / Durdur]
    B -- Uygun --> D{İstek Türü Nedir?}

    D -- Mesaj / URL / Ekran Görüntüsü Analizi --> E[Analiz Araçlarını Çağır\nSınıflandırıcı, URL Modeli, OCR]
    D -- Genel Bilgi / Tavsiye Sorusu --> F[Bilgi Tabanından Bağlam Getir\nRAG Arama]

    E --> G{Sonuç Yeterli ve Emin mi?}
    F --> G

    G -- Hayır / Belirsiz --> H[Canlı Desteğe Devir Bayrağını İşaretle]
    G -- Evet --> I[Türkçe Cevap Metnini Hazırla\nKesin Hüküm Vermeden Açıkla]
    H --> I

    I --> J[Çıktıyı Standartlaştır\nrisk_level + reasons]
    J --> K([Kullanıcıya Cevabı Döndür])