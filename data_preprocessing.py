"""
Data Preprocessing Pipeline for Eye Disease Detection
Handles data collection, cleaning, and preprocessing for model training
"""

import os
import numpy as np
import cv2
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
import logging
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handles data preprocessing for eye disease detection"""
    
    def __init__(self, data_dir='data', output_dir='processed_data'):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.image_size = (224, 224)
        self.class_names = [
            'Normal',
            'Diabetic Retinopathy', 
            'Glaucoma',
            'Macular Degeneration',
            'Cataract'
        ]
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'train'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'validation'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'test'), exist_ok=True)
        
    def create_sample_dataset(self):
        """Create a sample dataset for demonstration"""
        logger.info("Creating sample dataset...")
        
        # Create sample images for each class
        for class_name in self.class_names:
            class_dir = os.path.join(self.data_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Create 50 sample images per class
            for i in range(50):
                # Generate synthetic retinal images
                image = self.generate_synthetic_retinal_image(class_name)
                filename = f"{class_name.lower().replace(' ', '_')}_{i:03d}.jpg"
                filepath = os.path.join(class_dir, filename)
                
                # Save image
                cv2.imwrite(filepath, image)
        
        logger.info("Sample dataset created successfully")
    
    def generate_synthetic_retinal_image(self, disease_type):
        """Generate synthetic retinal images for demonstration"""
        # Create base retinal image
        image = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
        
        # Add retinal vessel-like structures
        for _ in range(20):
            x1, y1 = np.random.randint(0, 224, 2)
            x2, y2 = np.random.randint(0, 224, 2)
            color = np.random.randint(100, 200, 3)
            cv2.line(image, (x1, y1), (x2, y2), color.tolist(), 2)
        
        # Add disease-specific features
        if disease_type == 'Diabetic Retinopathy':
            # Add microaneurysms (small red dots)
            for _ in range(10):
                center = np.random.randint(50, 174, 2)
                cv2.circle(image, tuple(center), 3, (0, 0, 255), -1)
        
        elif disease_type == 'Glaucoma':
            # Add optic nerve head changes
            center = (112, 112)
            cv2.circle(image, center, 40, (200, 200, 200), -1)
            cv2.circle(image, center, 30, (150, 150, 150), -1)
        
        elif disease_type == 'Macular Degeneration':
            # Add drusen (yellow deposits)
            for _ in range(15):
                center = np.random.randint(80, 144, 2)
                cv2.circle(image, tuple(center), 5, (0, 255, 255), -1)
        
        elif disease_type == 'Cataract':
            # Add cloudy appearance
            overlay = image.copy()
            cv2.circle(overlay, (112, 112), 100, (200, 200, 200), -1)
            cv2.addWeighted(image, 0.7, overlay, 0.3, 0, image)
        
        # Add noise and blur for realism
        noise = np.random.normal(0, 10, image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Apply slight blur
        image = cv2.GaussianBlur(image, (3, 3), 0)
        
        return image
    
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        logger.info("Loading and preprocessing data...")
        
        images = []
        labels = []
        filenames = []
        
        # Load images from each class directory
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.data_dir, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Class directory {class_dir} not found")
                continue
            
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    filepath = os.path.join(class_dir, filename)
                    
                    try:
                        # Load and preprocess image
                        image = self.preprocess_image(filepath)
                        images.append(image)
                        labels.append(class_idx)
                        filenames.append(filename)
                        
                    except Exception as e:
                        logger.error(f"Error processing {filepath}: {str(e)}")
                        continue
        
        if not images:
            logger.error("No images found in dataset")
            return None, None, None
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = np.array(labels)
        
        logger.info(f"Loaded {len(images)} images with {len(np.unique(labels))} classes")
        
        return images, labels, filenames
    
    def preprocess_image(self, image_path):
        """Preprocess individual image"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        image = cv2.resize(image, self.image_size)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def augment_data(self, images, labels):
        """Apply data augmentation"""
        logger.info("Applying data augmentation...")
        
        augmented_images = []
        augmented_labels = []
        
        for image, label in zip(images, labels):
            # Original image
            augmented_images.append(image)
            augmented_labels.append(label)
            
            # Horizontal flip
            flipped = np.fliplr(image)
            augmented_images.append(flipped)
            augmented_labels.append(label)
            
            # Rotation
            rotated = self.rotate_image(image, angle=15)
            augmented_images.append(rotated)
            augmented_labels.append(label)
            
            # Brightness adjustment
            brightened = self.adjust_brightness(image, factor=1.2)
            augmented_images.append(brightened)
            augmented_labels.append(label)
        
        return np.array(augmented_images), np.array(augmented_labels)
    
    def rotate_image(self, image, angle):
        """Rotate image by given angle"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        return rotated
    
    def adjust_brightness(self, image, factor):
        """Adjust image brightness"""
        brightened = image * factor
        return np.clip(brightened, 0, 1)
    
    def split_data(self, images, labels, filenames):
        """Split data into train, validation, and test sets"""
        logger.info("Splitting data into train/validation/test sets...")
        
        # First split: train+val vs test (80-20)
        X_temp, X_test, y_temp, y_test, files_temp, files_test = train_test_split(
            images, labels, filenames, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Second split: train vs val (75-25 of remaining 80%)
        X_train, X_val, y_train, y_val, files_train, files_val = train_test_split(
            X_temp, y_temp, files_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        logger.info(f"Data split: Train={len(X_train)}, Validation={len(X_val)}, Test={len(X_test)}")
        
        return (X_train, y_train, files_train), (X_val, y_val, files_val), (X_test, y_test, files_test)
    
    def save_processed_data(self, train_data, val_data, test_data):
        """Save processed data to files"""
        logger.info("Saving processed data...")
        
        (X_train, y_train, files_train), (X_val, y_val, files_val), (X_test, y_test, files_test) = train_data, val_data, test_data
        
        # Save training data
        np.save(os.path.join(self.output_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(self.output_dir, 'y_train.npy'), y_train)
        
        # Save validation data
        np.save(os.path.join(self.output_dir, 'X_val.npy'), X_val)
        np.save(os.path.join(self.output_dir, 'y_val.npy'), y_val)
        
        # Save test data
        np.save(os.path.join(self.output_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(self.output_dir, 'y_test.npy'), y_test)
        
        # Save metadata
        metadata = {
            'class_names': self.class_names,
            'image_size': self.image_size,
            'num_classes': len(self.class_names),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'train_files': files_train,
            'val_files': files_val,
            'test_files': files_test
        }
        
        with open(os.path.join(self.output_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Processed data saved successfully")
    
    def visualize_data_distribution(self, labels):
        """Visualize data distribution"""
        plt.figure(figsize=(10, 6))
        unique, counts = np.unique(labels, return_counts=True)
        
        plt.bar([self.class_names[i] for i in unique], counts)
        plt.title('Data Distribution by Class')
        plt.xlabel('Eye Disease Type')
        plt.ylabel('Number of Images')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.output_dir, 'data_distribution.png'))
        plt.close()
        
        logger.info("Data distribution visualization saved")
    
    def run_preprocessing_pipeline(self):
        """Run the complete preprocessing pipeline"""
        logger.info("Starting data preprocessing pipeline...")
        
        # Create sample dataset if data directory is empty
        if not os.path.exists(self.data_dir) or not os.listdir(self.data_dir):
            self.create_sample_dataset()
        
        # Load and preprocess data
        images, labels, filenames = self.load_and_preprocess_data()
        
        if images is None:
            logger.error("Failed to load data")
            return
        
        # Visualize data distribution
        self.visualize_data_distribution(labels)
        
        # Apply data augmentation
        images_augmented, labels_augmented = self.augment_data(images, labels)
        
        # Split data
        train_data, val_data, test_data = self.split_data(images_augmented, labels_augmented, filenames * 4)  # *4 due to augmentation
        
        # Save processed data
        self.save_processed_data(train_data, val_data, test_data)
        
        logger.info("Data preprocessing pipeline completed successfully")

if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Run preprocessing pipeline
    preprocessor = DataPreprocessor()
    preprocessor.run_preprocessing_pipeline()
