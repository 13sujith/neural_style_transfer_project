# Neural Style Transfer Project

This project implements neural style transfer using TensorFlow to blend the artistic style of one image ("style image") with the content of another ("content image").

## Overview

- Combines the visual style of a chosen artwork (e.g., Starry Night) with the content of another photograph.
- Supports simple and VGG19-based neural style transfer implementations.
- Produces stylized image outputs and side-by-side comparisons.

## Files and Structure

- `neural_style_transfer.py`: Main script for style transfer and result visualization.
- `neural_style_simple.py`: Basic script utilizing VGG19 and TensorFlow operations.
- `content.jpg`: Content image file (e.g. a photo of a bridge).
- `style.jpg`: Style image file (e.g. a painting).
- `stylized_output.jpg`: Output stylized image.
- `comparison.jpg`: Side-by-side comparison of content, style, and result.
- `requirement.txt`: Python package dependencies.

## Installation

First, install required Python libraries using:


Key dependencies:
- tensorflow==2.15.0
- tensorflow-hub==0.15.0
- pillow>=9.0.0
- matplotlib>=3.5.0
- numpy>=1.21.0

## Usage

1. Ensure you have the images `content.jpg` and `style.jpg` in your working directory.
2. Run the main script:
    ```
    python neural_style_transfer.py
    ```
3. After completion, the generated image will be saved as `stylized_output.jpg` and the comparison plot as `comparison.jpg`.

## Example Output

The project produces results similar to:
- **Content Image:** The base photograph.
- **Style Image:** The chosen artwork.
- **Stylized Result:** The merged output that applies the style to the content.

## Customization

- Adjust target image sizes and blending alpha in the script for different results.
- Try different style and content images for creative variations.
- Modify transfer methods in `neural_style_simple.py` for educational experiments.

## License

This project is intended for educational and research use.

