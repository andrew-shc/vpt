#!/usr/bin/env python3
"""
Create animated GIF from rendered frame sequence
"""

import os
import sys
from PIL import Image
import glob

def create_gif(input_dir="../output", output_file="../output/animation.gif", duration=100):
    """
    Create animated GIF from PNG frame sequence
    
    Args:
        input_dir: Directory containing frame_XXX.png files
        output_file: Output GIF filename
        duration: Duration per frame in milliseconds
    """
    
    # Get script directory and resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, input_dir)
    output_path = os.path.join(script_dir, output_file)
    
    print(f"Looking for frames in: {input_path}")
    
    # Find all frame files
    frame_pattern = os.path.join(input_path, "frame_*.png")
    frame_files = sorted(glob.glob(frame_pattern))
    
    if not frame_files:
        print(f"No frame files found matching: {frame_pattern}")
        return False
    
    print(f"Found {len(frame_files)} frames")
    
    # Load images
    images = []
    for frame_file in frame_files:
        try:
            img = Image.open(frame_file)
            images.append(img)
            print(f"Loaded: {os.path.basename(frame_file)}")
        except Exception as e:
            print(f"Error loading {frame_file}: {e}")
            return False
    
    if not images:
        print("No valid images loaded")
        return False
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save as animated GIF with improved quantization and dithering
    try:
        # Convert first image to P mode with optimized palette and dithering
        first_img = images[0].convert('RGB')  # Ensure RGB mode first
        
        # Create optimized palette using median cut quantization
        first_img_p = first_img.quantize(
            colors=256,           # Maximum colors for GIF
            method=Image.Quantize.MEDIANCUT,  # Better color selection
            dither=Image.Dither.FLOYDSTEINBERG  # Add dithering to reduce banding
        )
        
        # Convert all other images to use the same palette
        converted_images = [first_img_p]
        for img in images[1:]:
            rgb_img = img.convert('RGB')
            # Use the same palette as the first image
            converted_img = rgb_img.quantize(
                palette=first_img_p,
                dither=Image.Dither.FLOYDSTEINBERG
            )
            converted_images.append(converted_img)
        
        converted_images[0].save(
            output_path,
            save_all=True,
            append_images=converted_images[1:],
            duration=duration,
            loop=0,  # Loop forever
            optimize=True  # Enable GIF optimization
        )
        print(f"Created animated GIF: {output_path}")
        print(f"Frames: {len(images)}, Duration: {duration}ms per frame")
        print("Applied Floyd-Steinberg dithering to reduce color banding")
        return True
    except Exception as e:
        print(f"Error creating GIF: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create animated GIF from frame sequence")
    parser.add_argument("--input", "-i", default="../output", 
                       help="Input directory containing frame_XXX.png files")
    parser.add_argument("--output", "-o", default="../output/animation.gif",
                       help="Output GIF filename")
    parser.add_argument("--duration", "-d", type=int, default=100,
                       help="Duration per frame in milliseconds (default: 100)")
    
    args = parser.parse_args()
    
    success = create_gif(args.input, args.output, args.duration)
    sys.exit(0 if success else 1)