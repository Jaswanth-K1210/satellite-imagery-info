import os
import argparse
import wandb
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pandas as pd
import cv2
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

def get_train_transforms():
    """
    Aggressive augmentations for Stage 1 robustness.
    """
    return A.Compose([
        A.RandomResizedCrop(224, 224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.GaussianBlur(p=0.1),
        A.GaussNoise(p=0.1),
        # A simulated synthetic cloud overlay could go here visually
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def train_stage1(args):
    """
    Stage 1: Train the quality detection model (Clean, Cloudy, Hazy, Noisy)
    """
    wandb.init(project="satellite-quality-scorer", config=args)
    config = wandb.config
    
    print(f"Initializing Stage 1 training using {config.backbone}")
    
    # Load model architecture
    if config.backbone == "efficientnet-b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        # Adapt classifier for 4 custom classes (clean, cloudy, hazy, noisy)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
    else:
        raise NotImplementedError("Backbone not supported")
        
    # Create dataset mapping
    class SatelliteQualityDataset(torch.utils.data.Dataset):
        def __init__(self, csv_file, transform=None):
            if os.path.exists(csv_file):
                self.data = pd.read_csv(csv_file)
            else:
                # Return empty to allow dry-runs if data isn't prepared
                self.data = pd.DataFrame(columns=["file_path", "quality_label"])
                print("Warning: Manifest missing. Run data_pipeline.py first.")
            self.transform = transform
            self.label_map = {"clean": 0, "cloudy": 1, "hazy": 2, "noisy": 3}
            
        def __len__(self):
            return len(self.data)
            
        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            img_path = row["file_path"]
            label = self.label_map[row["quality_label"]]
            
            # Simulated dummy image for dry run if real image doesn't exist
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            if os.path.exists(img_path):
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
                
            return image, torch.tensor(label, dtype=torch.long)

    # Initialize dataloader
    dataset = SatelliteQualityDataset("data/stage1_quality/stage1_manifest.csv", transform=get_train_transforms())
    
    if len(dataset) == 0:
        print("Skipping training. No data available.")
        return
        
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    print("Starting Training Loop...")
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        
        for images, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{config.epochs}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        # Metrics
        p = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        r = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": total_loss / len(loader),
            "precision": p,
            "recall": r,
            "f1_score": f1
        })
        
        print(f"Epoch {epoch+1} | Loss: {total_loss / len(loader):.4f} | F1: {f1:.4f} | Prec: {p:.4f} | Rec: {r:.4f}")
        
    print("Training loop complete!")

def train_stage2(args):
    """
    Stage 2: Fine-tune VLM for structured land use extraction using LoRA.
    """
    from transformers import AutoProcessor, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    import torch
    
    wandb.init(project="satellite-landuse-extractor", config=args)
    config = wandb.config
    
    model_id = "microsoft/Florence-2-base"
    print(f"Loading processor and model for {model_id}...")
    
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    
    # Configure LoRA Adapters
    lora_config = LoraConfig(
        r=8, 
        lora_alpha=16, 
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    print("Applying LoRA to the base VLM...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Custom Dataset for VLM Fine-Tuning
    class FlorenceLandUseDataset(torch.utils.data.Dataset):
        def __init__(self, csv_file, processor):
            self.processor = processor
            if os.path.exists(csv_file):
                self.data = pd.read_csv(csv_file)
            else:
                self.data = pd.DataFrame(columns=["file_path", "land_use", "has_water"])
                print("Warning: EuroSAT manifest missing. Run data_pipeline.py first.")
                
        def __len__(self):
            return len(self.data)
            
        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            img_path = row["file_path"]
            
            # Construct JSON string for target answer
            # We enforce a clean JSON string that Florence-2 would generate
            target_json = f'{{"land_use": "{row["land_use"]}", "has_water": {str(row["has_water"]).lower()}}}'
            
            # Fixed Task Prompt
            text = "<OCR> Extract structured land use metadata:"
            
            # Dummy image processing
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            if os.path.exists(img_path):
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
            inputs = self.processor(text=text, images=image, return_tensors="pt", padding=True)
            # Add labels for Causal LM training natively
            labels = self.processor.tokenizer(text=target_json, return_tensors="pt", padding=True).input_ids
            return inputs, labels
            
    dataset = FlorenceLandUseDataset("data/stage2_eurosat/train_manifest.csv", processor)
    if len(dataset) == 0:
        print("Skipping VLM training. No data available.")
        return
        
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    print("Starting VLM Fine-tuning Loop (LoRA)...")
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        
        for inputs, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{config.epochs}"):
            # Move manually due to dictionary from processor
            inputs = {k: v.squeeze(0).to(device) for k, v in inputs.items()}
            labels = labels.squeeze(0).to(device)
            
            optimizer.zero_grad()
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        wandb.log({"epoch": epoch + 1, "vlm_train_loss": avg_loss})
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")
        
    print("VLM LoRA adaptation complete. Ready for structured JSON generation.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2], help="Which stage to train")
    parser.add_argument("--backbone", type=str, default="efficientnet-b0")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    
    if args.stage == 1:
        train_stage1(args)
    else:
        train_stage2(args)
