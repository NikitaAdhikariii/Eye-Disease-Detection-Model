"""
Create test images for the eye disease detection system
"""

import os
import numpy as np
import cv2
from PIL import Image
import random

def create_sample_retinal_image(disease_type='Normal', size=(224, 224)):
    """Create a synthetic retinal image for testing"""
    
    # Create base image
    image = np.random.randint(20, 60, (*size, 3), dtype=np.uint8)
    
    # Add retinal vessel-like structures
    center = (size[0]//2, size[1]//2)
    
    # Create main blood vessels
    for _ in range(15):
        x1, y1 = center[0] + random.randint(-50, 50), center[1] + random.randint(-50, 50)
        x2, y2 = center[0] + random.randint(-80, 80), center[1] + random.randint(-80, 80)
        color = random.randint(80, 120)
        thickness = random.randint(1, 3)
        cv2.line(image, (x1, y1), (x2, y2), (color, color, color), thickness)
    
    # Add optic nerve head (central area)
    cv2.circle(image, center, 25, (180, 180, 180), -1)
    cv2.circle(image, center, 20, (160, 160, 160), -1)
    
    # Add disease-specific features
    if disease_type == 'Diabetic Retinopathy':
        # Add microaneurysms (small red dots)
        for _ in range(8):
            center_dot = (center[0] + random.randint(-80, 80), center[1] + random.randint(-80, 80))
            cv2.circle(image, center_dot, 2, (0, 0, 200), -1)
        
        # Add hemorrhages
        for _ in range(3):
            center_hem = (center[0] + random.randint(-60, 60), center[1] + random.randint(-60, 60))
            cv2.circle(image, center_hem, random.randint(3, 6), (0, 0, 150), -1)
    
    elif disease_type == 'Glaucoma':
        # Add cupping of optic nerve
        cv2.circle(image, center, 15, (100, 100, 100), -1)
        cv2.circle(image, center, 12, (120, 120, 120), -1)
        
        # Add visual field defects (darker areas)
        for _ in range(4):
            defect_center = (center[0] + random.randint(-70, 70), center[1] + random.randint(-70, 70))
            cv2.circle(image, defect_center, random.randint(8, 15), (30, 30, 30), -1)
    
    elif disease_type == 'Macular Degeneration':
        # Add drusen (yellow deposits)
        for _ in range(12):
            drusen_center = (center[0] + random.randint(-60, 60), center[1] + random.randint(-60, 60))
            cv2.circle(image, drusen_center, random.randint(2, 4), (0, 200, 200), -1)
        
        # Add geographic atrophy (dark areas)
        for _ in range(2):
            atrophy_center = (center[0] + random.randint(-40, 40), center[1] + random.randint(-40, 40))
            cv2.circle(image, atrophy_center, random.randint(6, 10), (20, 20, 20), -1)
    
    elif disease_type == 'Cataract':
        # Add cloudy appearance
        overlay = image.copy()
        cv2.circle(overlay, center, 80, (200, 200, 200), -1)
        cv2.addWeighted(image, 0.6, overlay, 0.4, 0, image)
        
        # Add some opacity variations
        for _ in range(5):
            opacity_center = (center[0] + random.randint(-60, 60), center[1] + random.randint(-60, 60))
            cv2.circle(image, opacity_center, random.randint(4, 8), (180, 180, 180), -1)
    
    # Add some noise for realism
    noise = np.random.normal(0, 8, image.shape)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    
    # Apply slight blur
    image = cv2.GaussianBlur(image, (3, 3), 0)
    
    return image

def create_test_images():
    """Create test images for all disease types"""
    
    # Create test directory
    test_dir = 'test_images'
    os.makedirs(test_dir, exist_ok=True)
    
    # Disease types
    diseases = ['Normal', 'Diabetic Retinopathy', 'Glaucoma', 'Macular Degeneration', 'Cataract']
    
    print("Creating test images...")
    
    for disease in diseases:
        print(f"Creating {disease} images...")
        
        # Create 5 images for each disease type
        for i in range(5):
            # Create image
            image = create_sample_retinal_image(disease)
            
            # Save image
            filename = f"{disease.lower().replace(' ', '_')}_{i+1}.jpg"
            filepath = os.path.join(test_dir, filename)
            
            # Convert BGR to RGB for PIL
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            pil_image.save(filepath, 'JPEG', quality=95)
            
            print(f"  Saved: {filename}")
    
    print(f"\n✅ Created {len(diseases) * 5} test images in '{test_dir}' directory")
    print("\nTest images created:")
    for disease in diseases:
        print(f"  - {disease}: 5 images")
    
    return test_dir

if __name__ == '__main__':
    create_test_images()
