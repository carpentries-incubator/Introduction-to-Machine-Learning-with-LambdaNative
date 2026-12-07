---
title: "Skin Disease Detection with Neural Networks"
teaching: 30 # teaching time in minutes
exercises: 10 # exercise time in minutes
---

:::::::::::::::::::::::::::::::::::::: questions 

- How do you create and train a neural network to classify a skin disease?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Learn to create a neural network for image classification
- Demonstrate training of a neural network on GPU and CPU

::::::::::::::::::::::::::::::::::::::::::::::::

## Introduction

Machine learning classifiers are trained on data sets.  Here, we
will use [SkinDisNet: A comprehensive dataset of clinical images and metadata for skin disease detection and classification](https://doi.org/10.1016/j.dib.2025.112239), an openly available dataset.

::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 1: Where does the data in SkinDisNet come from and how was it collected?


:::::::::::::::::::::::: solution 

## Output
 
The data was collected by smart phone cameras from hospitals in
Bangladesh.

:::::::::::::::::::::::::::::::::


## Challenge 2: What skin diseases are represented in the data set?

:::::::::::::::::::::::: solution 

The skin diseases are Atopic Dermatitis, Contact Dermatitis, Eczema, Scabies,
Seborrheic Dermatitis, and Tinea Corporis.

:::::::::::::::::::::::::::::::::
::::::::::::::::::::::::::::::::::::::::::::::::


## Developing and training the model

We will develop and train the model in a Jupyter notebook.

### Update and install system dependencies

For quick training, be sure to connect to a GPU or TPU runtime before
running the steps if one is available on your platform.

::::::::::::::::::::::::::::::::::::: callout

Training can take upto 40 minutes on a T4 GPU, so you may
want to use a pre-trained model while you wait for
training to complete or start the training early in the
lesson.

::::::::::::::::::::::::::::::::::::::::::::::::

```bash
!apt update
!apt install -y wget curl
!pip install numpy tensorflow
```

### Get the data and rename folders to use full skin disease names

```bash
!mkdir data
!mkdir models
%cd data
!wget https://data.mendeley.com/public-files/datasets/yj3md44hxg/files/ec865f3f-59d9-47b8-b715-4fe11edd3c83/file_downloaded
!mv file_downloaded SkinDisNet.zip
!unzip SkinDisNet.zip
%cd Augmented
!mv AD AtopicDermatitis
!mv CD ContactDermatitis
!mv EC Eczema
!mv SC Scabies
!mv SD SeborrheicDermatitis
!mv TC TineaCorporis
%cd ..
%cd ..
```

### Load the data

```python
import sys
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
DATASET_PATH = "data/Augmented"
MODEL_NAME = "models/skin-disease-model.keras"

# =================
```

```output
Found 11970 files belonging to 6 classes.

Classes:
0 AtopicDermatitis
1 ContactDermatitis
2 Eczema
3 Scabies
4 SeborrheicDermatitis
5 TineaCorporis

Number of classes: 6
```

### Train the model

```python
# ============================================================
# Normalize pixels
# ============================================================

normalization = layers.Rescaling(
    1.0 / 255.0
)

# ============================================================
# Build model
# ============================================================

model = keras.Sequential([

    layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    ),

    normalization,

    # --------------------------------------------------------
    # 512x512x3 -> 64x64x16
    # --------------------------------------------------------

    layers.Conv2D(
        32,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="relu"
    ),

    # --------------------------------------------------------
    # 64x64x16 -> 32x32x32
    # --------------------------------------------------------

    layers.Conv2D(
        32,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="relu"
    ),

    # --------------------------------------------------------
    # 32x32x32 -> 16x16x64
    # --------------------------------------------------------

    layers.Conv2D(
        64,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="relu"
    ),

    # --------------------------------------------------------
    # 16x16x64 -> 1x1x64
    # --------------------------------------------------------

    layers.GlobalAveragePooling2D(),

    # --------------------------------------------------------
    # 64 -> 1x1x64
    #
    # Required so we can use Conv2D.
    # --------------------------------------------------------

    layers.Reshape((1, 1, 64)),

    # --------------------------------------------------------
    # Equivalent of Dense(128, activation="relu")
    #
    # 1x1x64 -> 1x1x128
    # --------------------------------------------------------

    layers.Conv2D(
        128,
        kernel_size=1,
        activation="relu"
    ),

    # --------------------------------------------------------
    # Equivalent of Dense(NUM_CLASSES)
    #
    # 1x1x128 -> 1x1xNUM_CLASSES
    #
    # NO activation: these are logits.
    # --------------------------------------------------------

    layers.Conv2D(
        NUM_CLASSES,
        kernel_size=1,
        activation=None
    ),

    # --------------------------------------------------------
    # 1x1xNUM_CLASSES -> NUM_CLASSES
    # --------------------------------------------------------

    layers.Reshape((NUM_CLASSES,))
])

# ============================================================
# Display architecture
# ============================================================

print("\nModel:")
model.summary()

# ============================================================
# Compile
# ============================================================

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"]
)

# ============================================================
# Train
# ============================================================

print("\nStarting training...\n")

model.fit(
    dataset,
    epochs=EPOCHS
)

# ============================================================
# Save
# ============================================================

model.save(MODEL_NAME)

print("\n========================================")
print("Training complete")
print("========================================")
print("Model saved:", MODEL_NAME)
```

```output

Model:

Model: "sequential"

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ rescaling (Rescaling)           │ (None, 512, 512, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d (Conv2D)                 │ (None, 256, 256, 32)   │           896 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_1 (Conv2D)               │ (None, 128, 128, 32)   │         9,248 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_2 (Conv2D)               │ (None, 64, 64, 64)     │        18,496 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_average_pooling2d        │ (None, 64)             │             0 │
│ (GlobalAveragePooling2D)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reshape (Reshape)               │ (None, 1, 1, 64)       │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_3 (Conv2D)               │ (None, 1, 1, 128)      │         8,320 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_4 (Conv2D)               │ (None, 1, 1, 6)        │           774 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reshape_1 (Reshape)             │ (None, 6)              │             0 │
└─────────────────────────────────┴────────────────────────┴───────────────┘

 Total params: 37,734 (147.40 KB)

 Trainable params: 37,734 (147.40 KB)

 Non-trainable params: 0 (0.00 B)


Starting training...

Epoch 1/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 55s 29ms/step - accuracy: 0.2974 - loss: 1.5820
Epoch 2/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 63s 23ms/step - accuracy: 0.3304 - loss: 1.5197
Epoch 3/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 40s 23ms/step - accuracy: 0.3557 - loss: 1.4923
Epoch 4/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.3878 - loss: 1.4595
Epoch 5/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 34s 23ms/step - accuracy: 0.4122 - loss: 1.4215
Epoch 6/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 23ms/step - accuracy: 0.4376 - loss: 1.3852
Epoch 7/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.4461 - loss: 1.3596
Epoch 8/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.4646 - loss: 1.3313
Epoch 9/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.4756 - loss: 1.3022
Epoch 10/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 23ms/step - accuracy: 0.4911 - loss: 1.2675
Epoch 11/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.5052 - loss: 1.2314
Epoch 12/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.5280 - loss: 1.1888
Epoch 13/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.5482 - loss: 1.1472
Epoch 14/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.5634 - loss: 1.1101
Epoch 15/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.5772 - loss: 1.0717
Epoch 16/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 25ms/step - accuracy: 0.6035 - loss: 1.0251
Epoch 17/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.6185 - loss: 0.9900
Epoch 18/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 42s 24ms/step - accuracy: 0.6282 - loss: 0.9585
Epoch 19/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.6454 - loss: 0.9225
Epoch 20/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.6535 - loss: 0.8971
Epoch 21/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 24ms/step - accuracy: 0.6677 - loss: 0.8710
Epoch 22/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.6838 - loss: 0.8289
Epoch 23/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 24ms/step - accuracy: 0.6890 - loss: 0.8166
Epoch 24/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 23ms/step - accuracy: 0.7027 - loss: 0.7836
Epoch 25/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.7127 - loss: 0.7633
Epoch 26/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.7226 - loss: 0.7381
Epoch 27/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.7342 - loss: 0.7067
Epoch 28/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 23ms/step - accuracy: 0.7442 - loss: 0.6897
Epoch 29/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 24ms/step - accuracy: 0.7542 - loss: 0.6564
Epoch 30/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.7617 - loss: 0.6460
Epoch 31/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.7689 - loss: 0.6322
Epoch 32/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.7784 - loss: 0.5961
Epoch 33/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.7858 - loss: 0.5825
Epoch 34/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.7917 - loss: 0.5677
Epoch 35/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 52s 32ms/step - accuracy: 0.8014 - loss: 0.5478
Epoch 36/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.7997 - loss: 0.5414
Epoch 37/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 40s 24ms/step - accuracy: 0.8132 - loss: 0.5131
Epoch 38/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.8196 - loss: 0.4965
Epoch 39/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 23ms/step - accuracy: 0.8216 - loss: 0.4894
Epoch 40/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.8312 - loss: 0.4619
Epoch 41/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.8336 - loss: 0.4593
Epoch 42/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 25ms/step - accuracy: 0.8416 - loss: 0.4447
Epoch 43/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 35s 24ms/step - accuracy: 0.8450 - loss: 0.4366
Epoch 44/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.8478 - loss: 0.4217
Epoch 45/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 24ms/step - accuracy: 0.8470 - loss: 0.4276
Epoch 46/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.8564 - loss: 0.4031
Epoch 47/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.8535 - loss: 0.4062
Epoch 48/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.8641 - loss: 0.3837
Epoch 49/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 36s 24ms/step - accuracy: 0.8692 - loss: 0.3716
Epoch 50/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 25ms/step - accuracy: 0.8703 - loss: 0.3637

========================================
Training complete
========================================
Model saved: models/skin-disease-model.keras

```

::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 3: How long does the model take to train and what is the accuracy?


:::::::::::::::::::::::: solution 

## Output
 
On a T4 GPU it takes about 30 minutes to train the model.  The model has an accuracy
of 87%.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::


::::::::::::::::::::::::::::::::::::: keypoints 

- Model training can take some time
- Consider training your models on more powerful devices than you use for inference

::::::::::::::::::::::::::::::::::::::::::::::::

