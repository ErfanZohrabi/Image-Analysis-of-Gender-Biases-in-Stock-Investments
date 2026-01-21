"""
Extract Sample Advertisement Images from Dataset

This script extracts actual ad images from the AdImageNet dataset
and saves them as viewable PNG files for easy browsing.
"""

import os
from pathlib import Path
from datasets import load_dataset
from PIL import Image

def extract_sample_images(n_samples=50, output_dir="data/sample_ads"):
    """
    Extract sample advertisement images from AdImageNet
    
    Args:
        n_samples: Number of images to extract
        output_dir: Directory to save images
    """
    print(f"Extracting {n_samples} sample advertisement images...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load dataset from local cache
    print("Loading dataset from local cache...")
    dataset = load_dataset(
        "PeterBrendan/AdImageNet",
        split="train",
        cache_dir="data/huggingface_cache"
    )
    
    print(f"✓ Dataset loaded: {len(dataset)} advertisements")
    
    # Extract and save images
    print(f"\nSaving images to {output_dir}/...")
    for i in range(min(n_samples, len(dataset))):
        sample = dataset[i]
        image = sample['image']
        
        # Get metadata if available
        text = sample.get('text', '')[:50] if 'text' in sample else f'ad_{i}'
        text = text.replace('/', '_').replace('\\', '_')  # Clean filename
        
        # Save image
        filename = f"{i+1:04d}_{text}.png" if text else f"{i+1:04d}_ad.png"
        filepath = output_path / filename
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image.save(filepath)
        
        if (i + 1) % 10 == 0:
            print(f"  Saved {i+1}/{n_samples} images...")
    
    print(f"\n✅ Successfully extracted {n_samples} images to {output_dir}/")
    print(f"\nYou can now browse the images:")
    print(f"  > open {output_dir}/")
    print(f"  or navigate to the folder in Finder")
    
    # Create index HTML for easy browsing
    create_image_gallery(output_path, n_samples)


def create_image_gallery(output_dir, n_images):
    """Create an HTML gallery to view all images"""
    html = """
<!DOCTYPE html>
<html>
<head>
    <title>AdImageNet Sample Gallery</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        h1 { color: #333; }
        .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 20px; }
        .item { background: white; padding: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .item img { width: 100%; height: 200px; object-fit: contain; border-radius: 4px; }
        .item p { margin: 10px 0 0 0; font-size: 12px; color: #666; }
    </style>
</head>
<body>
    <h1>AdImageNet Advertisement Gallery</h1>
    <p>Sample of {} real advertisement images from the dataset</p>
    <div class="gallery">
""".format(n_images)
    
    for i in range(n_images):
        # Find the image file
        images = list(Path(output_dir).glob(f"{i+1:04d}_*.png"))
        if images:
            img_file = images[0]
            html += f"""
        <div class="item">
            <img src="{img_file.name}" alt="Ad {i+1}">
            <p>Ad #{i+1}</p>
        </div>
"""
    
    html += """
    </div>
</body>
</html>
"""
    
    # Save HTML file
    gallery_path = Path(output_dir) / "gallery.html"
    with open(gallery_path, 'w') as f:
        f.write(html)
    
    print(f"\n📱 Image gallery created: {gallery_path}")
    print(f"   > open {gallery_path}")
    print(f"   (Opens in your web browser)")


if __name__ == "__main__":
    # Extract 100 sample images
    extract_sample_images(n_samples=100, output_dir="data/sample_ads")
    
    print("\n" + "="*70)
    print("DONE! You now have:")
    print("  • 100 viewable PNG images in data/sample_ads/")
    print("  • An HTML gallery for easy browsing")
    print("  • Full dataset cached in data/huggingface_cache/")
    print("="*70)
