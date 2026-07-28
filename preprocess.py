import os
import xml.etree.ElementTree as ET
import random
import shutil

def convert_to_yolo_bbox(size, box):
    # size is (width, height), box is (xmin, xmax, ymin, ymax)
    dw = 1. / size[0]
    dh = 1. / size[1]
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    
    x_center = x_center * dw
    w = w * dw
    y_center = y_center * dh
    h = h * dh
    return (x_center, y_center, w, h)

def main():
    raw_images_dir = 'data/raw/images'
    raw_ann_dir = 'data/raw/annotations'
    
    proc_img_train = 'data/processed/images/train'
    proc_img_val = 'data/processed/images/val'
    proc_lbl_train = 'data/processed/labels/train'
    proc_lbl_val = 'data/processed/labels/val'
    
    for d in [proc_img_train, proc_img_val, proc_lbl_train, proc_lbl_val]:
        os.makedirs(d, exist_ok=True)
        
    image_files = [f for f in os.listdir(raw_images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    random.seed(42)
    random.shuffle(image_files)
    
    split_idx = int(0.8 * len(image_files))
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    def process_split(files, img_out, lbl_out):
        for img_file in files:
            # Copy image
            src_img = os.path.join(raw_images_dir, img_file)
            dst_img = os.path.join(img_out, img_file)
            shutil.copy(src_img, dst_img)
            
            # Parse annotation
            base_name = os.path.splitext(img_file)[0]
            xml_file = os.path.join(raw_ann_dir, base_name + '.xml')
            
            if not os.path.exists(xml_file):
                print(f"Warning: Annotation missing for {img_file}")
                continue
                
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            size = root.find('size')
            w = int(size.find('width').text)
            h = int(size.find('height').text)
            
            yolo_labels = []
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name != 'pothole':
                    continue
                class_id = 0 # Pothole is class 0
                
                xmlbox = obj.find('bndbox')
                xmin = float(xmlbox.find('xmin').text)
                xmax = float(xmlbox.find('xmax').text)
                ymin = float(xmlbox.find('ymin').text)
                ymax = float(xmlbox.find('ymax').text)
                
                b = (xmin, xmax, ymin, ymax)
                bb = convert_to_yolo_bbox((w, h), b)
                yolo_labels.append(f"{class_id} {' '.join(map(str, bb))}")
                
            # Write label file
            txt_file = os.path.join(lbl_out, base_name + '.txt')
            with open(txt_file, 'w') as f:
                f.write('\n'.join(yolo_labels))
                
    process_split(train_files, proc_img_train, proc_lbl_train)
    process_split(val_files, proc_img_val, proc_lbl_val)
    print("Conversion complete.")

if __name__ == '__main__':
    main()
