import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split


# ---------------------------
# DATASET LOADER
# ---------------------------
def load_dataset(root, img_size=(128,128)):

    images = []
    masks = []

    for tile in sorted(os.listdir(root)):

        img_dir = os.path.join(root, tile, "images")
        mask_dir = os.path.join(root, tile, "masks")

        if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
            continue

        for f in os.listdir(img_dir):

            if not f.lower().endswith(".jpg"):
                continue

            img_path = os.path.join(img_dir, f)
            mask_path = os.path.join(mask_dir, os.path.splitext(f)[0] + ".png")

            if not os.path.exists(mask_path):
                continue

            # görüntü
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, img_size)
            img = img / 255.0

            # maske
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, img_size)
            mask = np.expand_dims(mask, axis=-1)
            mask = mask / 255.0

            images.append(img)
            masks.append(mask)

    return np.array(images), np.array(masks)


# ---------------------------
# U-NET MODEL
# ---------------------------
def build_unet(input_size=(128,128,3)):

    inputs = keras.Input(input_size)

    # Encoder
    c1 = layers.Conv2D(16,3,activation="relu",padding="same")(inputs)
    c1 = layers.Conv2D(16,3,activation="relu",padding="same")(c1)
    p1 = layers.MaxPooling2D((2,2))(c1)

    c2 = layers.Conv2D(32,3,activation="relu",padding="same")(p1)
    c2 = layers.Conv2D(32,3,activation="relu",padding="same")(c2)
    p2 = layers.MaxPooling2D((2,2))(c2)

    c3 = layers.Conv2D(64,3,activation="relu",padding="same")(p2)
    c3 = layers.Conv2D(64,3,activation="relu",padding="same")(c3)
    p3 = layers.MaxPooling2D((2,2))(c3)

    c4 = layers.Conv2D(128,3,activation="relu",padding="same")(p3)
    c4 = layers.Conv2D(128,3,activation="relu",padding="same")(c4)
    p4 = layers.MaxPooling2D((2,2))(c4)

    # Bottleneck
    c5 = layers.Conv2D(256,3,activation="relu",padding="same")(p4)
    c5 = layers.Conv2D(256,3,activation="relu",padding="same")(c5)

    # Decoder
    u6 = layers.Conv2DTranspose(128,2,strides=2,padding="same")(c5)
    u6 = layers.concatenate([u6,c4])
    c6 = layers.Conv2D(128,3,activation="relu",padding="same")(u6)
    c6 = layers.Conv2D(128,3,activation="relu",padding="same")(c6)

    u7 = layers.Conv2DTranspose(64,2,strides=2,padding="same")(c6)
    u7 = layers.concatenate([u7,c3])
    c7 = layers.Conv2D(64,3,activation="relu",padding="same")(u7)
    c7 = layers.Conv2D(64,3,activation="relu",padding="same")(c7)

    u8 = layers.Conv2DTranspose(32,2,strides=2,padding="same")(c7)
    u8 = layers.concatenate([u8,c2])
    c8 = layers.Conv2D(32,3,activation="relu",padding="same")(u8)
    c8 = layers.Conv2D(32,3,activation="relu",padding="same")(c8)

    u9 = layers.Conv2DTranspose(16,2,strides=2,padding="same")(c8)
    u9 = layers.concatenate([u9,c1])
    c9 = layers.Conv2D(16,3,activation="relu",padding="same")(u9)
    c9 = layers.Conv2D(16,3,activation="relu",padding="same")(c9)

    outputs = layers.Conv2D(1,1,activation="sigmoid")(c9)

    model = keras.Model(inputs, outputs)

    return model


# ---------------------------
# TRAIN
# ---------------------------
def train(dataset_path):

    X, y = load_dataset(dataset_path)

    print("Toplam görüntü:", len(X))

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_unet()

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.MeanIoU(num_classes=2)]
    )

    model.summary()

    callbacks = [

        keras.callbacks.ModelCheckpoint(
            "unet_best.h5",
            save_best_only=True
        ),

        keras.callbacks.ReduceLROnPlateau(),

        keras.callbacks.EarlyStopping(
            patience=5,
            restore_best_weights=True
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val,y_val),
        epochs=10,
        batch_size=16,
        callbacks=callbacks
    )

    # loss grafiği
    plt.plot(history.history["loss"],label="train loss")
    plt.plot(history.history["val_loss"],label="val loss")
    plt.legend()
    plt.show()

    return model, X_val, y_val


# ---------------------------
# PREDICTION
# ---------------------------
def show_prediction(model, X_val, y_val, idx=0):

    img = X_val[idx]
    mask_true = y_val[idx].squeeze()

    pred = model.predict(img[None,...])[0].squeeze()
    mask_pred = (pred > 0.5).astype("float32")

    plt.figure(figsize=(10,4))

    plt.subplot(1,3,1)
    plt.imshow(img)
    plt.title("Image")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(mask_true,cmap="gray")
    plt.title("True Mask")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.imshow(mask_pred,cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":

    DATASET_PATH = "dataset"

    mode = "train"   # train veya predict

    if mode == "train":

        model, X_val, y_val = train(DATASET_PATH)

        show_prediction(model, X_val, y_val, 1)

    elif mode == "predict":

        model = keras.models.load_model("unet_best.h5")

        X, y = load_dataset(DATASET_PATH)

        _, X_val, _, y_val = train_test_split(
            X,y,test_size=0.2,random_state=42
        )

        show_prediction(model, X_val, y_val, 1)