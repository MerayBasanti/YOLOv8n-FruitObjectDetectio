import os
import glob
import xml.etree.ElementTree as ET
import shutil
import random
import yaml

# Set up paths
cache_path = r"C:\Users\Kimo Store\.cache\kagglehub\datasets\mbkinaci\fruit-images-for-object-detection\versions\1"
project_path = r"c:\Users\Kimo Store\Desktop\VR - ObjectDetection Project"
output_dataset_path = os.path.join(project_path, "yolo_dataset")

# Classes mapped to integer IDs
class_mapping = {
    'apple': 0,
    'banana': 1,
    'orange': 2
}

def convert_voc_to_yolo(xml_file, output_txt_file, img_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    size = root.find('size')
    w_img = int(size.find('width').text) if size is not None and size.find('width') is not None else 0
    h_img = int(size.find('height').text) if size is not None and size.find('height') is not None else 0
    
    if w_img == 0 or h_img == 0:
        from PIL import Image
        with Image.open(img_file) as img:
            w_img, h_img = img.size
            
    with open(output_txt_file, 'w') as f:
        for obj in root.findall('object'):
            cls_name = obj.find('name').text
            if cls_name not in class_mapping:
                continue
            cls_id = class_mapping[cls_name]
            
            xmlbox = obj.find('bndbox')
            xmin = float(xmlbox.find('xmin').text)
            xmax = float(xmlbox.find('xmax').text)
            ymin = float(xmlbox.find('ymin').text)
            ymax = float(xmlbox.find('ymax').text)
            
            # YOLO format: x_center, y_center, width, height (normalized)
            x_center = (xmin + xmax) / 2.0 / w_img
            y_center = (ymin + ymax) / 2.0 / h_img
            w = (xmax - xmin) / w_img
            h = (ymax - ymin) / h_img
            
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

def main():
    # Create output directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dataset_path, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(output_dataset_path, 'labels', split), exist_ok=True)
        
    # Gather all images and xmls
    xml_files = glob.glob(os.path.join(cache_path, '**', '*.xml'), recursive=True)
    dataset = []
    for xml_file in xml_files:
        jpg_file = xml_file.replace('.xml', '.jpg')
        if os.path.exists(jpg_file):
            dataset.append((jpg_file, xml_file))
            
    # Shuffle and split (80/20)
    random.seed(42)
    random.shuffle(dataset)
    split_idx = int(len(dataset) * 0.8)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]
    
    print(f"Total images: {len(dataset)}")
    print(f"Training set: {len(train_data)}")
    print(f"Validation set: {len(val_data)}")
    
    # Process train
    for img_path, xml_path in train_data:
        basename = os.path.basename(img_path)
        txt_basename = basename.replace('.jpg', '.txt')
        
        # Copy image
        shutil.copy(img_path, os.path.join(output_dataset_path, 'images', 'train', basename))
        # Convert and write label
        convert_voc_to_yolo(xml_path, os.path.join(output_dataset_path, 'labels', 'train', txt_basename), img_path)
        
    # Process val
    for img_path, xml_path in val_data:
        basename = os.path.basename(img_path)
        txt_basename = basename.replace('.jpg', '.txt')
        
        # Copy image
        shutil.copy(img_path, os.path.join(output_dataset_path, 'images', 'val', basename))
        # Convert and write label
        convert_voc_to_yolo(xml_path, os.path.join(output_dataset_path, 'labels', 'val', txt_basename), img_path)
        
    # Create data.yaml
    yaml_content = {
        'path': output_dataset_path,
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(class_mapping),
        'names': ['apple', 'banana', 'orange']
    }
    
    with open(os.path.join(output_dataset_path, 'data.yaml'), 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
        
    print(f"Dataset preparation complete. Saved to {output_dataset_path}")

if __name__ == '__main__':
    main()
