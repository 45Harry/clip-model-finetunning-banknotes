import os
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from torchvision import transforms
import torch
from tqdm import tqdm

def augment_dataset(root_dir, target_count=150):
    """
    Augments images in each subfolder of root_dir until each folder has target_count images.
    """
    if not os.path.exists(root_dir):
        print(f"Error: {root_dir} does not exist.")
        return

    subfolders = [f for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))]
    print(f"Found {len(subfolders)} classes.")

    # Define transforms
    # We'll use PIL for some and torchvision for others for flexibility
    
    for folder in tqdm(subfolders, desc="Augmenting classes"):
        folder_path = os.path.join(root_dir, folder)
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        num_images = len(images)
        if num_images == 0:
            print(f"Skipping {folder}: No images found.")
            continue
            
        if num_images >= target_count:
            print(f"Skipping {folder}: Already has {num_images} images.")
            continue

        num_to_generate = target_count - num_images
        print(f"Generating {num_to_generate} images for {folder}...")

        for i in range(num_to_generate):
            # Pick a random source image
            src_image_name = random.choice(images)
            src_image_path = os.path.join(folder_path, src_image_name)
            
            with Image.open(src_image_path) as img:
                img = img.convert('RGB')
                
                # Apply random augmentations
                aug_type = random.choice(['blur', 'zoom', 'crop', 'brightness', 'contrast', 'rotate', 'flip', 'torn', 'scratchy', 'old'])
                
                if aug_type == 'blur':
                    # Gaussian Blur
                    radius = random.uniform(1, 3)
                    img = img.filter(ImageFilter.GaussianBlur(radius))
                
                elif aug_type == 'zoom':
                    # Zoom in/out (Scale and then resize back)
                    scale = random.uniform(0.7, 1.3)
                    w, h = img.size
                    new_w, new_h = int(w * scale), int(h * scale)
                    img = img.resize((new_w, new_h), Image.LANCZOS)
                    # Crop or pad to original size
                    if scale > 1.0:
                        left = (new_w - w) / 2
                        top = (new_h - h) / 2
                        img = img.crop((left, top, left + w, top + h))
                    else:
                        new_img = Image.new("RGB", (w, h), (0, 0, 0))
                        new_img.paste(img, (int((w - new_w) / 2), int((h - new_h) / 2)))
                        img = new_img

                elif aug_type == 'crop':
                    # Random Crop (take 80-90% of the image)
                    w, h = img.size
                    crop_scale = random.uniform(0.8, 0.95)
                    nw, nh = int(w * crop_scale), int(h * crop_scale)
                    left = random.randint(0, w - nw)
                    top = random.randint(0, h - nh)
                    img = img.crop((left, top, left + nw, top + nh))
                    img = img.resize((w, h), Image.LANCZOS)

                elif aug_type == 'brightness':
                    enhancer = ImageEnhance.Brightness(img)
                    img = enhancer.enhance(random.uniform(0.5, 1.5))

                elif aug_type == 'contrast':
                    enhancer = ImageEnhance.Contrast(img)
                    img = enhancer.enhance(random.uniform(0.5, 1.5))

                elif aug_type == 'rotate':
                    angle = random.randint(-30, 30)
                    img = img.rotate(angle, expand=False, fillcolor=(0, 0, 0))

                elif aug_type == 'flip':
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)

                elif aug_type == 'torn':
                    # Simulate torn edges/corners
                    draw = ImageDraw.Draw(img)
                    w, h = img.size
                    # Randomly "tear" 1-2 corners or edges
                    for _ in range(random.randint(1, 2)):
                        tear_type = random.choice(['corner', 'edge'])
                        if tear_type == 'corner':
                            corner = random.choice([(0,0), (w,0), (0,h), (w,h)])
                            size = random.randint(min(w,h)//10, min(w,h)//4)
                            poly = [corner, (corner[0]+random.randint(-size,size), corner[1]), (corner[0], corner[1]+random.randint(-size,size))]
                            draw.polygon(poly, fill=(0, 0, 0))
                        else:
                            # Edge tear
                            side = random.choice(['t', 'b', 'l', 'r'])
                            size = random.randint(min(w,h)//15, min(w,h)//6)
                            if side == 't': poly = [(random.randint(0,w), 0), (random.randint(0,w), size), (random.randint(0,w), 0)]
                            elif side == 'b': poly = [(random.randint(0,w), h), (random.randint(0,w), h-size), (random.randint(0,w), h)]
                            elif side == 'l': poly = [(0, random.randint(0,h)), (size, random.randint(0,h)), (0, random.randint(0,h))]
                            else: poly = [(w, random.randint(0,h)), (w-size, random.randint(0,h)), (w, random.randint(0,h))]
                            draw.polygon(poly, fill=(0, 0, 0))

                elif aug_type == 'scratchy':
                    # Add random scratches/lines
                    draw = ImageDraw.Draw(img)
                    w, h = img.size
                    for _ in range(random.randint(5, 15)):
                        x1, y1 = random.randint(0, w), random.randint(0, h)
                        x2, y2 = x1 + random.randint(-50, 50), y1 + random.randint(-50, 50)
                        color = random.randint(0, 50) # Dark scratches
                        draw.line((x1, y1, x2, y2), fill=(color, color, color), width=random.randint(1, 2))

                elif aug_type == 'old':
                    # Simulate old/yellowed/dirty note
                    # 1. Yellow/Brown tint
                    overlay = Image.new('RGB', img.size, (100, 80, 30))
                    img = Image.blend(img, overlay, random.uniform(0.1, 0.3))
                    # 2. Reduce contrast
                    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 0.9))
                    # 3. Add noise
                    arr = np.array(img).astype(np.float32)
                    noise = np.random.normal(0, 15, arr.shape)
                    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
                    img = Image.fromarray(arr)

                # Save augmented image
                base_name = os.path.splitext(src_image_name)[0]
                save_path = os.path.join(folder_path, f"{base_name}_aug_{i}.jpg")
                img.save(save_path, "JPEG")

if __name__ == "__main__":
    import sys
    path = "data/dataset"
    target = 150
    if len(sys.argv) > 1:
        path = sys.argv[1]
    if len(sys.argv) > 2:
        target = int(sys.argv[2])
    
    augment_dataset(path, target_count=target)
