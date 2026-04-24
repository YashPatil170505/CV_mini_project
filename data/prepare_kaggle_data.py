"""
data/prepare_kaggle_data.py

This script processes the raw Kaggle dataset you downloaded.
It crops out the number plates from the full vehicle images using the provided XML
bounding boxes and saves them into the format our model expects for training.

Usage:
  python data/prepare_kaggle_data.py
"""

import os
import csv
import xml.etree.ElementTree as ET
from PIL import Image

def process_kaggle_dataset():
    # Base paths based on your extraction
    base_dir = r"C:\Users\YASH\hack\data\archive (1)"
    xml_dir = os.path.join(base_dir, "number_plate_annos_ocr", "number_plate_annos_ocr")
    img_dir = os.path.join(base_dir, "number_plate_images_ocr", "number_plate_images_ocr")
    
    # Where to save the processed data
    out_img_dir = r"C:\Users\YASH\hack\data\images"
    out_csv = r"C:\Users\YASH\hack\data\labels.csv"
    
    # Create output directory
    os.makedirs(out_img_dir, exist_ok=True)
    
    samples = []
    plate_counter = 1
    
    print("Processing Kaggle dataset... This might take a minute.")
    
    if not os.path.exists(xml_dir):
        print(f"Error: Could not find XML directory at {xml_dir}")
        return
        
    for xml_filename in os.listdir(xml_dir):
        if not xml_filename.endswith('.xml'):
            continue
            
        xml_path = os.path.join(xml_dir, xml_filename)
        
        # Parse XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Get corresponding image filename
        img_filename = root.find('filename').text
        img_path = os.path.join(img_dir, img_filename)
        
        if not os.path.exists(img_path):
            continue
            
        try:
            # Open the full vehicle image
            with Image.open(img_path) as img:
                # Find all plates in this image
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    if name != 'number_plate':
                        continue
                        
                    # Get Bounding Box
                    bndbox = obj.find('bndbox')
                    xmin = int(float(bndbox.find('xmin').text))
                    ymin = int(float(bndbox.find('ymin').text))
                    xmax = int(float(bndbox.find('xmax').text))
                    ymax = int(float(bndbox.find('ymax').text))
                    
                    # Get Plate Text
                    plate_text = ""
                    attributes = obj.find('attributes')
                    if attributes is not None:
                        for attr in attributes.findall('attribute'):
                            if attr.find('name').text == 'number_plate_text':
                                plate_text = attr.find('value').text
                                break
                    
                    if not plate_text or len(plate_text) < 4:
                        continue # Skip empty or invalid plates
                        
                    # Clean up text (remove spaces, uppercase)
                    plate_text = plate_text.replace(" ", "").upper()
                    
                    # Crop the plate
                    plate_crop = img.crop((xmin, ymin, xmax, ymax))
                    
                    # Save cropped plate
                    out_filename = f"plate_{plate_counter:05d}.jpg"
                    out_path = os.path.join(out_img_dir, out_filename)
                    plate_crop.convert('RGB').save(out_path)
                    
                    # Add to our list
                    samples.append({
                        'filename': out_filename,
                        'plate_text': plate_text
                    })
                    
                    plate_counter += 1
        except Exception as e:
            print(f"Skipping {img_filename} due to error: {e}")

    # Write the labels.csv file
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'plate_text'])
        writer.writeheader()
        writer.writerows(samples)
        
    print(f"\n✅ Done! Successfully processed {len(samples)} number plates.")
    print(f"Cropped images saved to: {out_img_dir}")
    print(f"Labels saved to: {out_csv}")
    print("\nYou can now run the training script!")

if __name__ == "__main__":
    process_kaggle_dataset()
