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

# ============================================================
# Load dataset
# ============================================================

dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True
)

class_names = dataset.class_names

print("\nClasses:")
for i, name in enumerate(class_names):
    print(i, name)

NUM_CLASSES = len(class_names)

print("\nNumber of classes:", NUM_CLASSES)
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
        16,
        kernel_size=3,
        strides=4,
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
Model: "sequential_3"

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ rescaling_3 (Rescaling)         │ (None, 512, 512, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_15 (Conv2D)              │ (None, 128, 128, 16)   │           448 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_16 (Conv2D)              │ (None, 64, 64, 32)     │         4,640 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_17 (Conv2D)              │ (None, 32, 32, 64)     │        18,496 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_average_pooling2d_3      │ (None, 64)             │             0 │
│ (GlobalAveragePooling2D)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reshape_6 (Reshape)             │ (None, 1, 1, 64)       │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_18 (Conv2D)              │ (None, 1, 1, 128)      │         8,320 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_19 (Conv2D)              │ (None, 1, 1, 6)        │           774 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reshape_7 (Reshape)             │ (None, 6)              │             0 │
└─────────────────────────────────┴────────────────────────┴───────────────┘

 Total params: 32,678 (127.65 KB)

 Trainable params: 32,678 (127.65 KB)

 Non-trainable params: 0 (0.00 B)


Starting training...

Epoch 1/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 22ms/step - accuracy: 0.2871 - loss: 1.5872
Epoch 2/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 37s 21ms/step - accuracy: 0.3372 - loss: 1.5102
Epoch 3/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.3688 - loss: 1.4709
Epoch 4/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.4017 - loss: 1.4359
Epoch 5/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.4190 - loss: 1.4091
Epoch 6/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.4369 - loss: 1.3794
Epoch 7/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.4662 - loss: 1.3411
Epoch 8/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.4792 - loss: 1.3008
Epoch 9/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.4959 - loss: 1.2627
Epoch 10/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.5177 - loss: 1.2251
Epoch 11/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.5343 - loss: 1.1818
Epoch 12/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.5582 - loss: 1.1386
Epoch 13/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.5725 - loss: 1.0956
Epoch 14/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.5889 - loss: 1.0568
Epoch 15/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.6135 - loss: 1.0127
Epoch 16/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.6283 - loss: 0.9793
Epoch 17/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.6420 - loss: 0.9374
Epoch 18/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 42s 21ms/step - accuracy: 0.6587 - loss: 0.8980
Epoch 19/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 42s 22ms/step - accuracy: 0.6707 - loss: 0.8633
Epoch 20/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.6905 - loss: 0.8263
Epoch 21/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.6953 - loss: 0.8044
Epoch 22/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.7135 - loss: 0.7633
Epoch 23/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.7251 - loss: 0.7352
Epoch 24/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.7402 - loss: 0.6971
Epoch 25/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 22ms/step - accuracy: 0.7537 - loss: 0.6763
Epoch 26/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.7644 - loss: 0.6474
Epoch 27/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.7734 - loss: 0.6221
Epoch 28/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.7813 - loss: 0.6027
Epoch 29/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.7891 - loss: 0.5798
Epoch 30/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.8000 - loss: 0.5570
Epoch 31/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.8016 - loss: 0.5464
Epoch 32/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.8094 - loss: 0.5256
Epoch 33/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.8218 - loss: 0.5047
Epoch 34/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.8211 - loss: 0.4957
Epoch 35/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.8307 - loss: 0.4831
Epoch 36/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.8379 - loss: 0.4524
Epoch 37/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.8455 - loss: 0.4347
Epoch 38/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 22ms/step - accuracy: 0.8462 - loss: 0.4249
Epoch 39/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 40s 21ms/step - accuracy: 0.8497 - loss: 0.4216
Epoch 40/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.8567 - loss: 0.4066
Epoch 41/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.8576 - loss: 0.3941
Epoch 42/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.8638 - loss: 0.3909
Epoch 43/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 31s 21ms/step - accuracy: 0.8696 - loss: 0.3675
Epoch 44/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 21ms/step - accuracy: 0.8719 - loss: 0.3634
Epoch 45/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 33s 22ms/step - accuracy: 0.8764 - loss: 0.3449
Epoch 46/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.8740 - loss: 0.3614
Epoch 47/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 41s 22ms/step - accuracy: 0.8827 - loss: 0.3320
Epoch 48/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.8846 - loss: 0.3329
Epoch 49/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 22ms/step - accuracy: 0.8898 - loss: 0.3193
Epoch 50/50
1497/1497 ━━━━━━━━━━━━━━━━━━━━ 32s 21ms/step - accuracy: 0.8901 - loss: 0.3167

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
of 89%.

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::


::::::::::::::::::::::::::::::::::::: keypoints 

- Model training can take some time
- Consider training your models on more powerful devices than you use for inference

::::::::::::::::::::::::::::::::::::::::::::::::

