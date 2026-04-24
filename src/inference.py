import torch
import clip
from PIL import Image
import os
import sys

def predict(image_path, model_path=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "ViT-B/32"
    
    # Load model and preprocess
    model, preprocess = clip.load(model_name, device=device)
    
    if model_path and os.path.exists(model_path):
        print(f"Loading weights from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("Using base CLIP model (no weights provided or file not found).")

    # Load image
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    # Define candidate labels (you can expand this based on your dataset)
    candidate_labels = [
        "a banknote with a spotted deer",
        "a banknote with a rhinoceros",
        "a banknote with an elephant",
        "a banknote with a yak",
        "a banknote with two yaks",
        "a banknote with a mountain tahr goat",
        "a banknote with a sambhar deer",
        "a green banknote",
        "a blue banknote",
        "a brown banknote",
        "a red banknote",
        "a purple banknote",
    ]
    
    text_tokens = clip.tokenize(candidate_labels).to(device)

    with torch.no_grad():
        logits_per_image, _ = model(image, text_tokens)
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()

    print("\nResults:")
    # Get top 5
    results = sorted(zip(candidate_labels, probs[0]), key=lambda x: x[1], reverse=True)
    for label, prob in results[:5]:
        print(f"  {label}: {prob:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/inference.py <image_path> [model_weights_path]")
    else:
        img_p = sys.argv[1]
        mod_p = sys.argv[2] if len(sys.argv) > 2 else "models/nepali_banknote_clip.pt"
        predict(img_p, mod_p)
