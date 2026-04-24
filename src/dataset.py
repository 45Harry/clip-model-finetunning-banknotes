import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import clip

class NepaliBanknoteDataset(Dataset):
    def __init__(self, root_dir, preprocess, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images organized in subfolders.
                               Folder names should be descriptive (e.g., '10_rupees_spotted_deer').
            preprocess: CLIP preprocessing function.
        """
        self.root_dir = root_dir
        self.preprocess = preprocess
        self.image_paths = []
        self.labels = []

        # Supported image extensions
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

        for subdir in os.listdir(root_dir):
            subdir_path = os.path.join(root_dir, subdir)
            if os.path.isdir(subdir_path):
                # We use the folder name as the caption base
                # Replace underscores with spaces for better natural language
                caption = subdir.replace('_', ' ')
                
                for filename in os.listdir(subdir_path):
                    if filename.lower().endswith(extensions):
                        self.image_paths.append(os.path.join(subdir_path, filename))
                        self.labels.append(f"a {caption} Nepali banknote")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = self.preprocess(Image.open(image_path))
        label = self.labels[idx]
        tokens = clip.tokenize([label])[0]
        
        return image, tokens
