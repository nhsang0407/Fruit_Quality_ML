import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt

# =============================
# 1. CẤU HÌNH CƠ BẢN
# =============================
dataset_dir = "Fruit_Type_Dataset"
img_size = (224, 224)
batch_size = 32
epochs_stage1 = 5
epochs_stage2 = 15
learning_rate = 0.001

# =============================
# 2. CHUẨN BỊ DỮ LIỆU
# =============================
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='training',
    class_mode='categorical',
    shuffle=True
)

valid_data = val_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='validation',
    class_mode='categorical'
)

num_classes = train_data.num_classes
print(f"Số lớp cần phân loại (loại quả): {num_classes}")
print(train_data.class_indices)

# =============================
# 3. XÂY DỰNG MÔ HÌNH EFFICIENTNET
# =============================
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(img_size[0], img_size[1], 3),
    pooling='avg'
)
base_model.trainable = False

x = base_model.output
x = BatchNormalization()(x)
x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=outputs)

# =============================
# 4. CALLBACKS
# =============================
ckpt = ModelCheckpoint("best_fruit_type_model.h5", monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1, min_lr=1e-6)
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
callbacks = [ckpt, lr_scheduler, early_stop]

# =============================
# 5. HUẤN LUYỆN GIAI ĐOẠN 1
# =============================
optimizer = Adam(learning_rate=learning_rate)
model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print("Huấn luyện giai đoạn 1 (freeze base)...")
history_stage1 = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=epochs_stage1,
    callbacks=callbacks
)

# =============================
# 6. FINE-TUNE TOÀN BỘ MÔ HÌNH
# =============================
base_model.trainable = True
optimizer = Adam(learning_rate=1e-5)
model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print("Fine-tune toàn bộ mô hình...")
history_stage2 = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=epochs_stage2,
    callbacks=callbacks
)

# =============================
# 7. LƯU MÔ HÌNH
# =============================
model.save("fruit_type_model.h5")
print("✅ Huấn luyện xong mô hình phân loại loại quả.")

# =============================
# 8. VẼ BIỂU ĐỒ
# =============================
train_acc = history_stage1.history['accuracy'] + history_stage2.history['accuracy']
val_acc = history_stage1.history['val_accuracy'] + history_stage2.history['val_accuracy']
train_loss = history_stage1.history['loss'] + history_stage2.history['loss']
val_loss = history_stage1.history['val_loss'] + history_stage2.history['val_loss']

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_acc, label='Train Acc')
plt.plot(val_acc, label='Val Acc')
plt.legend(); plt.title('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(train_loss, label='Train Loss')
plt.plot(val_loss, label='Val Loss')
plt.legend(); plt.title('Loss')

plt.show()
