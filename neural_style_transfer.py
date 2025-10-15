import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def load_img_pil(path_to_img):
    max_dim = 512
    try:
        pil_img = Image.open(path_to_img)
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        
        img_array = np.array(pil_img)
        img = tf.constant(img_array, dtype=tf.float32) / 255.0
        
        shape = tf.shape(img)[:2]
        shape = tf.cast(shape, tf.float32)
        long_dim = max(shape)
        scale = max_dim / long_dim
        new_shape = tf.cast(shape * scale, tf.int32)
        img = tf.image.resize(tf.expand_dims(img, 0), new_shape)
        
        return img
    except Exception as e:
        print(f"❌ Error loading {path_to_img}: {e}")
        return None

def simple_style_transfer(content_image, style_image):
    print("🎨 Applying style transfer...")
    
    target_size = [512, 512]
    content_resized = tf.image.resize(content_image, target_size)
    style_resized = tf.image.resize(style_image, target_size)
    
    style_mean = tf.reduce_mean(style_resized, axis=[1, 2], keepdims=True)
    style_std = tf.math.reduce_std(style_resized, axis=[1, 2], keepdims=True)
    
    content_mean = tf.reduce_mean(content_resized, axis=[1, 2], keepdims=True)
    content_std = tf.math.reduce_std(content_resized, axis=[1, 2], keepdims=True)
    
    normalized_content = (content_resized - content_mean) / (content_std + 1e-8)
    stylized = normalized_content * style_std + style_mean
    
    alpha = 0.8
    stylized = alpha * stylized + (1 - alpha) * content_resized
    stylized = tf.clip_by_value(stylized, 0.0, 1.0)
    
    return stylized

def main():
    print("🎨 Neural Style Transfer Starting...")
    print(f"TensorFlow version: {tf.__version__}")
    
    try:
        if not os.path.exists('content.jpg'):
            print("❌ content.jpg not found!")
            return
        if not os.path.exists('style.jpg'):
            print("❌ style.jpg not found!")
            return
            
        print("✅ Found content.jpg and style.jpg")
        
        print("🔄 Loading images...")
        content_image = load_img_pil('content.jpg')
        style_image = load_img_pil('style.jpg')
        
        if content_image is None or style_image is None:
            print("❌ Failed to load images!")
            return
            
        print("✅ Images loaded successfully")
        
        stylized_image = simple_style_transfer(content_image, style_image)
        print("✅ Style transfer completed")
        
        print("💾 Saving result...")
        output = tf.image.convert_image_dtype(stylized_image[0], dtype=tf.uint8)
        Image.fromarray(output.numpy()).save("stylized_output.jpg")
        print("✅ Result saved as 'stylized_output.jpg'")
        
        print("🖼️ Creating comparison...")
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.imshow(tf.squeeze(content_image))
        plt.title('Content Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(tf.squeeze(style_image))
        plt.title('Style Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(tf.squeeze(stylized_image))
        plt.title('Stylized Result')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
        print("✅ Comparison saved as 'comparison.png'")
        
        print("\n🎉 ALL DONE! Check your files:")
        print("  📄 stylized_output.jpg - Your stylized image")
        print("  📄 comparison.png - Side-by-side comparison")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")

if __name__ == "__main__":
    main()
