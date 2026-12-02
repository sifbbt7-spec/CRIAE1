
from pathlib import Path
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Dataset path: cats and dogs are beside sifou.py
root = Path(__file__).resolve().parent
size, batch = (160, 160), 32
classes = ["cats", "dogs"]

# 2. Check folders
for name in classes:
    folder = root / name
    if not folder.is_dir() or not any(
        p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        for p in folder.iterdir() if p.is_file()
    ):
        raise FileNotFoundError(f"Missing images in: {folder}")

# 3. Load and split dataset automatically (80% / 20%)
train = keras.utils.image_dataset_from_directory(
    root, class_names=classes, validation_split=0.2,
    subset="training", seed=42, image_size=size,
    batch_size=batch, label_mode="binary"
)

val = keras.utils.image_dataset_from_directory(
    root, class_names=classes, validation_split=0.2,
    subset="validation", seed=42, image_size=size,
    batch_size=batch, label_mode="binary"
)

names = train.class_names
print("Classes:", names)

train = train.prefetch(tf.data.AUTOTUNE)
val = val.prefetch(tf.data.AUTOTUNE)

# 4. Display sample images
images, labels = next(iter(train))
plt.figure(figsize=(8, 6))

for i in range(min(9, len(images))):
    ax = plt.subplot(3, 3, i + 1)
    ax.imshow(tf.cast(images[i], tf.uint8).numpy())
    ax.set_title(names[int(labels[i].numpy()[0])])
    ax.axis("off")

plt.tight_layout()
plt.savefig("cats_dogs_examples.png", dpi=300)
plt.show()

# 5. Load pretrained MobileNetV2
base = keras.applications.MobileNetV2(
    input_shape=size + (3,), include_top=False, weights="imagenet"
)
base.trainable = False

# 6. Build CNN classification model
inputs = keras.Input(shape=size + (3,))
x = layers.Rescaling(1./127.5, offset=-1)(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs, outputs)

# 7. Compile and train
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()
history = model.fit(train, validation_data=val, epochs=5)

# 8. Evaluate
loss, acc = model.evaluate(val, verbose=0)
print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {acc:.4f}")

# 9. Plot accuracy
plt.figure(figsize=(7, 5))
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("cats_dogs_training_history.png", dpi=300)
plt.show()

# 10. Save model
model.save("cats_dogs_mobilenetv2.keras")
print("Model saved successfully!")
