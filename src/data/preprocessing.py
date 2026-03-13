"""
Data preprocessing pipeline for meme caption dataset
Optimized for research mode (keep all data)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
from PIL import Image
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk, Dataset, DatasetDict
from sklearn.cluster import KMeans
import torch
from transformers import CLIPProcessor, CLIPModel
import hashlib
from dotenv import load_dotenv

# Load environment variables (including HF token)
load_dotenv()

class MemeDataProcessor:
    def __init__(self, config_path: str = "configs/data_config.yaml"):
        with open(config_path, 'r') as f:
            full_config = yaml.safe_load(f)
            self.config = full_config['data_processing']
            self.statistics_config = full_config.get('statistics', {})
        
        self.raw_data_path = Path(self.config['raw_data_path'])
        self.processed_data_path = Path(self.config['processed_data_path'])
        self.splits_path = Path(self.config['splits_path'])
        
        # Create output directories
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        self.splits_path.mkdir(parents=True, exist_ok=True)
        
        # Statistics
        self.stats = {
            'total_samples': 0,
            'removed_samples': 0,
            'duplicate_images': 0,
            'corrupted_images': 0,
            'empty_captions': 0,
            'clusters': 0
        }
    
    def load_raw_dataset(self) -> Dataset:
        """Load raw dataset from HuggingFace format"""
        print("📂 Loading raw dataset...")
        dataset = load_from_disk(str(self.raw_data_path))
        
        # Handle different dataset structures
        if isinstance(dataset, DatasetDict):
            dataset = dataset['train']  # Use train split if exists
        
        self.stats['total_samples'] = len(dataset)
        print(f"✅ Loaded {len(dataset)} samples")
        print(f"📊 Columns: {dataset.column_names}")
        
        return dataset
    
    def clean_text(self, text: str) -> Optional[str]:
        """Clean caption text (minimal filtering per user request)"""
        if text is None:
            return None
        
        text = str(text).strip()
        
        # Remove only if completely empty
        if len(text) < self.config['text_cleaning']['min_caption_length']:
            return None
        
        # Normalize whitespace
        if self.config['text_cleaning']['normalize_whitespace']:
            text = ' '.join(text.split())
        
        return text
    
    def process_image(self, image: Image.Image) -> Optional[Image.Image]:
        """Process image (minimal transformations)"""
        try:
            # Convert to RGB
            if self.config['image_processing']['convert_to_rgb']:
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            
            # Resize if too large (keep aspect ratio)
            max_size = self.config['image_processing']['target_size']
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            return image
        
        except Exception as e:
            print(f"⚠️ Image processing error: {e}")
            self.stats['corrupted_images'] += 1
            return None
    
    def compute_image_hash(self, image: Image.Image) -> str:
        """Compute perceptual hash for duplicate detection"""
        # Simple approach: resize to small size and hash
        small = image.resize((8, 8), Image.Resampling.LANCZOS).convert('L')
        pixels = list(small.getdata())
        avg = sum(pixels) / len(pixels)
        bits = ''.join('1' if p > avg else '0' for p in pixels)
        return hashlib.md5(bits.encode()).hexdigest()
    
    def clean_dataset(self, dataset: Dataset) -> Dataset:
        """Clean dataset (minimal filtering)"""
        print("\n🧹 Cleaning dataset...")
        
        cleaned_samples = []
        seen_hashes = set()
        
        for idx, sample in enumerate(tqdm(dataset, desc="Cleaning")):
            # Clean text
            caption = self.clean_text(sample['text'])
            if caption is None:
                self.stats['empty_captions'] += 1
                continue
            
            # Process image
            image = sample['image']
            if isinstance(image, dict):  # Handle PIL Image dict format
                image = Image.open(sample['image']['path']) if 'path' in sample['image'] else sample['image']
            
            processed_image = self.process_image(image)
            if processed_image is None:
                continue
            
            # Check for duplicates
            if self.config['text_cleaning']['remove_duplicates']:
                img_hash = self.compute_image_hash(processed_image)
                if img_hash in seen_hashes:
                    self.stats['duplicate_images'] += 1
                    continue
                seen_hashes.add(img_hash)
            
            # Keep sample
            cleaned_samples.append({
                'image': processed_image,
                'text': caption,
                'original_idx': idx
            })
        
        self.stats['removed_samples'] = len(dataset) - len(cleaned_samples)
        print(f"✅ Kept {len(cleaned_samples)}/{len(dataset)} samples")
        print(f"   Removed: {self.stats['removed_samples']} total")
        print(f"   - Empty captions: {self.stats['empty_captions']}")
        print(f"   - Duplicates: {self.stats['duplicate_images']}")
        print(f"   - Corrupted: {self.stats['corrupted_images']}")
        
        # Convert to Dataset
        return Dataset.from_list(cleaned_samples)
    
    def cluster_templates(self, dataset: Dataset) -> np.ndarray:
        """Cluster meme templates using CLIP embeddings"""
        if not self.config['clustering']['enabled']:
            return np.zeros(len(dataset))
        
        print("\n🎨 Clustering meme templates...")
        
        # Get HF token from environment
        hf_token = os.getenv('HF_TOKEN') or os.getenv('HUGGINGFACE_TOKEN')
        
        # Load CLIP model
        model_name = self.config['clustering']['embedding_model']
        print(f"Loading CLIP model: {model_name}")
        
        try:
            clip_model = CLIPModel.from_pretrained(
                model_name,
                token=hf_token
            )
            clip_processor = CLIPProcessor.from_pretrained(
                model_name,
                token=hf_token
            )
        except Exception as e:
            print(f"⚠️  Error loading CLIP model: {e}")
            print("Continuing without clustering (will use random assignment)...")
            return np.random.randint(0, self.config['clustering']['n_clusters'], size=len(dataset))
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model = clip_model.to(device)
        clip_model.eval()  # Set to evaluation mode
        
        print(f"Using device: {device}")
        
        # Compute embeddings
        embeddings = []
        batch_size = 16  # Reduced batch size for stability
        
        try:
            for i in tqdm(range(0, len(dataset), batch_size), desc="Computing embeddings"):
                batch = dataset[i:i+batch_size]
                images = batch['image']
                
                # Process inputs
                inputs = clip_processor(images=images, return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    # Get image features
                    outputs = clip_model.get_image_features(**inputs)
                    
                    # Handle different output types
                    if isinstance(outputs, torch.Tensor):
                        image_features = outputs
                    elif hasattr(outputs, 'pooler_output'):
                        image_features = outputs.pooler_output
                    elif hasattr(outputs, 'last_hidden_state'):
                        image_features = outputs.last_hidden_state[:, 0, :]  # Use CLS token
                    else:
                        # Try to extract tensor from output object
                        image_features = outputs
                    
                    # Ensure it's a tensor
                    if not isinstance(image_features, torch.Tensor):
                        print(f"⚠️  Unexpected output type: {type(image_features)}")
                        # Fallback: random embeddings for this batch
                        image_features = torch.randn(len(images), 512).to(device)
                    
                    # Normalize the features
                    image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)
                
                embeddings.append(image_features.cpu().numpy())
        
        except Exception as e:
            print(f"⚠️  Error during embedding computation: {e}")
            print("Falling back to random cluster assignment...")
            return np.random.randint(0, self.config['clustering']['n_clusters'], size=len(dataset))
        
        embeddings = np.vstack(embeddings)
        print(f"✅ Computed embeddings: {embeddings.shape}")
        
        # K-Means clustering
        n_clusters = min(self.config['clustering']['n_clusters'], len(dataset) // 10)
        print(f"Running K-Means clustering (K={n_clusters})...")
        
        try:
            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.config['splitting']['random_seed'],
                n_init=10
            )
            cluster_labels = kmeans.fit_predict(embeddings)
            
            self.stats['clusters'] = n_clusters
            print(f"✅ Clustered into {n_clusters} template groups")
            
            # Print cluster distribution
            unique, counts = np.unique(cluster_labels, return_counts=True)
            print(f"   Cluster sizes: min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}")
            
            return cluster_labels
            
        except Exception as e:
            print(f"⚠️  Error during clustering: {e}")
            print("Using random cluster assignment...")
            return np.random.randint(0, n_clusters, size=len(dataset))
    
    def create_splits(
        self, 
        dataset: Dataset, 
        cluster_labels: np.ndarray
    ) -> DatasetDict:
        """Create train/val/test splits (template-aware)"""
        print("\n📊 Creating dataset splits...")
        
        # Add cluster labels to dataset
        dataset = dataset.add_column("cluster_id", cluster_labels.tolist())
        
        # Get split ratios
        train_ratio = self.config['splitting']['train_ratio']
        val_ratio = self.config['splitting']['val_ratio']
        test_ratio = self.config['splitting']['test_ratio']
        
        if self.config['splitting']['strategy'] == 'template_aware':
            # Cluster-based splitting (no template leakage)
            unique_clusters = np.unique(cluster_labels)
            np.random.seed(self.config['splitting']['random_seed'])
            np.random.shuffle(unique_clusters)
            
            n_train = int(len(unique_clusters) * train_ratio)
            n_val = int(len(unique_clusters) * val_ratio)
            
            train_clusters = set(unique_clusters[:n_train])
            val_clusters = set(unique_clusters[n_train:n_train+n_val])
            test_clusters = set(unique_clusters[n_train+n_val:])
            
            train_indices = [i for i, c in enumerate(cluster_labels) if c in train_clusters]
            val_indices = [i for i, c in enumerate(cluster_labels) if c in val_clusters]
            test_indices = [i for i, c in enumerate(cluster_labels) if c in test_clusters]
            
            print(f"   Template-aware split:")
            print(f"   Train: {len(train_indices)} samples ({len(train_clusters)} clusters)")
            print(f"   Val: {len(val_indices)} samples ({len(val_clusters)} clusters)")
            print(f"   Test: {len(test_indices)} samples ({len(test_clusters)} clusters)")
        
        else:
            # Random splitting
            dataset = dataset.shuffle(seed=self.config['splitting']['random_seed'])
            n_train = int(len(dataset) * train_ratio)
            n_val = int(len(dataset) * val_ratio)
            
            train_indices = list(range(n_train))
            val_indices = list(range(n_train, n_train + n_val))
            test_indices = list(range(n_train + n_val, len(dataset)))
        
        # Create DatasetDict
        dataset_dict = DatasetDict({
            'train': dataset.select(train_indices),
            'validation': dataset.select(val_indices),
            'test': dataset.select(test_indices)
        })
        
        return dataset_dict
    
    def save_statistics(self):
        """Save processing statistics"""
        if not self.statistics_config:
            print("⚠️  No statistics configuration found, skipping report")
            return
            
        report_path = self.statistics_config.get('report_path', './Data/data_quality_report.json')
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        print(f"\n📊 Statistics saved to {report_path}")
    
    def process(self):
        """Run full preprocessing pipeline"""
        print("="*60)
        print("🚀 Starting Data Preprocessing Pipeline")
        print("="*60)
        
        # Load raw data
        raw_dataset = self.load_raw_dataset()
        
        # Clean dataset
        cleaned_dataset = self.clean_dataset(raw_dataset)
        
        # Cluster templates
        cluster_labels = self.cluster_templates(cleaned_dataset)
        
        # Create splits
        dataset_dict = self.create_splits(cleaned_dataset, cluster_labels)
        
        # Save processed data
        output_path = self.processed_data_path / "meme_captions"
        dataset_dict.save_to_disk(str(output_path))
        print(f"\n💾 Saved processed dataset to {output_path}")
        
        # Save statistics
        self.save_statistics()
        
        print("\n" + "="*60)
        print("✅ Data preprocessing complete!")
        print("="*60)
        print(f"Final dataset sizes:")
        print(f"  Train: {len(dataset_dict['train'])} samples")
        print(f"  Validation: {len(dataset_dict['validation'])} samples")
        print(f"  Test: {len(dataset_dict['test'])} samples")
        print(f"  Total: {len(dataset_dict['train']) + len(dataset_dict['validation']) + len(dataset_dict['test'])} samples")
        
        return dataset_dict


if __name__ == "__main__":
    processor = MemeDataProcessor()
    dataset = processor.process()
