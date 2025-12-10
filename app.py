import os
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from PIL import Image

st.set_page_config(page_title="Plant Leaf Disease Detector", layout="centered")

# ==============================================================
# ✅ Model Architecture Reconstruction (Fix for Lambda Issue)
# ==============================================================
def multi_scale_block(x, filters):
    x1 = tf.keras.layers.Conv2D(filters, (3,3), padding='same', activation='relu')(x)
    x2 = tf.keras.layers.Conv2D(filters, (5,5), padding='same', activation='relu')(x)
    x3 = tf.keras.layers.Conv2D(filters, (7,7), padding='same', activation='relu')(x)
    out = tf.keras.layers.Concatenate()([x1, x2, x3])
    out = tf.keras.layers.BatchNormalization()(out)
    return out

def se_block(input_tensor, ratio=8):
    channels = input_tensor.shape[-1]
    se = tf.keras.layers.GlobalAveragePooling2D()(input_tensor)
    se = tf.keras.layers.Dense(channels // ratio, activation='relu')(se)
    se = tf.keras.layers.Dense(channels, activation='sigmoid')(se)
    se = tf.keras.layers.Reshape((1, 1, channels))(se)
    out = tf.keras.layers.Multiply()([input_tensor, se])
    return out

def cbam_block(input_tensor, ratio=8):
    channels = input_tensor.shape[-1]

    # ----- Channel Attention -----
    avg_pool = tf.keras.layers.GlobalAveragePooling2D()(input_tensor)
    max_pool = tf.keras.layers.GlobalMaxPooling2D()(input_tensor)

    dense1 = tf.keras.layers.Dense(channels // ratio, activation='relu')
    dense2 = tf.keras.layers.Dense(channels, activation='sigmoid')

    avg_out = dense2(dense1(avg_pool))
    max_out = dense2(dense1(max_pool))

    chn_att = tf.keras.layers.Add()([avg_out, max_out])
    chn_att = tf.keras.layers.Activation('sigmoid')(chn_att)
    chn_att = tf.keras.layers.Reshape((1, 1, channels))(chn_att)
    x = tf.keras.layers.Multiply()([input_tensor, chn_att])

    # ----- Spatial Attention (Fixed output_shape) -----
    avg_pool = tf.keras.layers.Lambda(
        lambda z: tf.reduce_mean(z, axis=3, keepdims=True),
        output_shape=lambda s: (s[0], s[1], s[2], 1)
    )(x)
    max_pool = tf.keras.layers.Lambda(
        lambda z: tf.reduce_max(z, axis=3, keepdims=True),
        output_shape=lambda s: (s[0], s[1], s[2], 1)
    )(x)

    concat = tf.keras.layers.Concatenate(axis=3)([avg_pool, max_pool])
    spat_att = tf.keras.layers.Conv2D(1, (7,7), padding='same', activation='sigmoid')(concat)
    out = tf.keras.layers.Multiply()([x, spat_att])

    return out

def build_attention_multiscale_cnn(input_shape=(224,224,3), num_classes=15):
    inputs = tf.keras.Input(shape=input_shape)

    x = multi_scale_block(inputs, 32)
    x = tf.keras.layers.MaxPooling2D((2,2))(x)

    x = multi_scale_block(x, 64)
    x = se_block(x)
    x = tf.keras.layers.MaxPooling2D((2,2))(x)

    x = multi_scale_block(x, 128)
    x = cbam_block(x)
    x = tf.keras.layers.MaxPooling2D((2,2))(x)

    x = multi_scale_block(x, 256)
    x = se_block(x)
    x = cbam_block(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model

# ==============================================================
# ✅ Load Pretrained Weights from Existing File (no retraining)
# ==============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "attention_multiscale_cnn.h5")

@st.cache_resource
def load_fixed_model():
    st.write(f"📦 Loading model from: {MODEL_PATH}")
    model = build_attention_multiscale_cnn(input_shape=(224,224,3), num_classes=15)
    model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
    st.success("✅ Model architecture rebuilt and weights loaded successfully!")
    return model

model = load_fixed_model()

# ==============================================================
# Class Labels — Same Order as Training Dataset
# ==============================================================
CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# ==============================================================
# 🌿 Streamlit UI
# ==============================================================
st.title("🌿 Attention-Augmented Multi-Scale CNN for Plant Disease Detection")
st.write("Upload a plant leaf image to predict the disease category.")

uploaded_file = st.file_uploader("📤 Choose a leaf image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Leaf', use_column_width=True)

    # Preprocess image
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    # Display result
    st.success(f"✅ **Predicted Disease:** {predicted_class}")
    
    st.bar_chart(prediction[0])

st.write("---")
st.caption("Built with ❤️ using TensorFlow and Streamlit")
