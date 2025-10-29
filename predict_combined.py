import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# === HÀM LOAD VÀ DỰ ĐOÁN ===
def predict_combined(img_path, model_fruit_path, model_quality_path, fruit_classes, quality_classes):
    # Load models
    model_fruit = tf.keras.models.load_model(model_fruit_path)
    model_quality = tf.keras.models.load_model(model_quality_path)

    # Đọc và xử lý ảnh
    img_size = (224, 224)
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Dự đoán loại trái cây
    pred_fruit = model_fruit.predict(img_array)
    fruit_idx = np.argmax(pred_fruit)
    fruit_label = fruit_classes[fruit_idx]
    fruit_conf = np.max(pred_fruit)

    # Dự đoán chất lượng
    pred_quality = model_quality.predict(img_array)
    quality_idx = np.argmax(pred_quality)
    quality_label = quality_classes[quality_idx]
    quality_conf = np.max(pred_quality)

    # Kết quả cuối cùng
    print("====== KẾT QUẢ DỰ ĐOÁN ======")
    print(f"→ Loại trái cây: {fruit_label} (độ tin cậy {fruit_conf*100:.2f}%)")
    print(f"→ Chất lượng: {quality_label} (độ tin cậy {quality_conf*100:.2f}%)")

    # Hiển thị ảnh và nhãn dự đoán
    plt.imshow(image.load_img(img_path))
    plt.title(f"{fruit_label} ({fruit_conf*100:.1f}%) - {quality_label} ({quality_conf*100:.1f}%)")
    plt.axis("off")
    plt.show()

    return fruit_label, quality_label

# === VÍ DỤ SỬ DỤNG ===
if __name__ == "__main__":
    fruit_classes = ["Apple", "Banana", "Orange", "Mango", "Grape", "Pineapple"]
    quality_classes = ["Good", "Bad"]

    img_path = "..."

    predict_combined(
        img_path,
        model_fruit_path="model_fruit.h5",
        model_quality_path="model_quality.h5",
        fruit_classes=fruit_classes,
        quality_classes=quality_classes
    )
