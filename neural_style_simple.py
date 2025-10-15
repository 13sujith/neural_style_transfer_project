import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def load_img(path_to_img):
    max_dim = 512
    img = tf.io.read_file(path_to_img)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim
    new_shape = tf.cast(shape * scale, tf.int32)
    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img

def create_style_transfer_model():
    print("🔄 Building style transfer model...")
    
    # Use VGG19 for feature extraction (pre-trained)
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False
    
    # Style layers - these capture style information
    style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']
    # Content layer - captures content information  
    content_layers = ['block5_conv2']
    
    # Create model that outputs style and content features
    style_outputs = [vgg.get_layer(name).output for name in style_layers]
    content_outputs = [vgg.get_layer(name).output for name in content_layers]
    model_outputs = style_outputs + content_outputs
    
    return tf.keras.Model([vgg.input], model_outputs)

def main():
    print("🎨 Neural Style Transfer Starting...")
    print(f"TensorFlow version: {tf.__version__}")
    
    try:
        # Check if images exist
        if not os.path.exists('content.jpg'):
            print("❌ content.jpg not found!")
            return
        if not os.path.exists('style.jpg'):
            print("❌ style.jpg not found!")
            return
            
        print("✅ Found content.jpg and style.jpg")
        print("✅ Basic setup complete - this version works!")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")

if __name__ == "__main__":
    main()
