import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import clip
import os
from tqdm import tqdm
from dataset import NepaliBanknoteDataset

def train():
    # Parameters
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model_name = "ViT-B/32"
    batch_size = 16
    epochs = 10
    learning_rate = 1e-6  # Reduced for stability
    dataset_path = "data/dataset"
    output_model_path = "models/nepali_banknote_clip.pt"

    print(f"Using device: {device}")

    # Load CLIP model
    model, preprocess = clip.load(model_name, device=device, jit=False)
    model = model.float() # Ensure float32 for training stability
    
    # Check if dataset exists
    if not os.path.exists(dataset_path) or not os.listdir(dataset_path):
        print(f"Error: Dataset directory '{dataset_path}' is empty or does not exist.")
        print("Please place your images in folders under 'data/dataset/'.")
        return

    # Load dataset
    dataset = NepaliBanknoteDataset(dataset_path, preprocess)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Optimizer and Loss function
    # CLIP's loss is calculated internally or manually via contrastive loss
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.2)
    loss_img = torch.nn.CrossEntropyLoss()
    loss_txt = torch.nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        total_loss = 0
        
        for images, texts in pbar:
            images = images.to(device)
            texts = texts.to(device)

            optimizer.zero_grad()

            # Forward pass
            logits_per_image, logits_per_text = model(images, texts)

            # Ground truth labels (diagonal matrix)
            ground_truth = torch.arange(len(images), dtype=torch.long, device=device)

            # Contrastive loss
            total_loss_batch = (loss_img(logits_per_image, ground_truth) + 
                                loss_txt(logits_per_text, ground_truth)) / 2
            
            if torch.isnan(total_loss_batch):
                print("Skipping batch due to NaN loss")
                continue

            total_loss_batch.backward()
            optimizer.step()

            total_loss += total_loss_batch.item()
            pbar.set_postfix({"loss": f"{total_loss_batch.item():.4f}"})

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} finished. Average Loss: {avg_loss:.4f}")

    # Save the model
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    torch.save(model.state_dict(), output_model_path)
    print(f"Model saved to {output_model_path}")

if __name__ == "__main__":
    train()
