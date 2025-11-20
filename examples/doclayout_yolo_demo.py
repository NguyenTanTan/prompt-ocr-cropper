"""
DocLayout-YOLO: Document Layout Analysis Demo
Based on: https://github.com/opendatalab/DocLayout-YOLO
"""

from doclayout_yolo import YOLOv10
from huggingface_hub import hf_hub_download
import cv2
import json
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np


def load_doclayout_model(model_name: str = "juliozhao/DocLayout-YOLO-DocStructBench"):
    """
    Load DocLayout-YOLO model from HuggingFace.
    
    Args:
        model_name: HuggingFace model repository name
    
    Returns:
        YOLOv10 model instance
    """
    print(f"Loading DocLayout-YOLO model from {model_name}...")
    try:
        # Try loading directly from pretrained (if supported)
        try:
            model = YOLOv10.from_pretrained(model_name)
            print("Model loaded successfully!")
            return model
        except AttributeError:
            # from_pretrained might not be available, use alternative method
            pass
    except Exception as e:
        print(f"Error loading from pretrained: {e}")
    
    print("Downloading model from HuggingFace...")
    # Alternative: download model file and load
    model_path = hf_hub_download(
        repo_id=model_name,
        filename="doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    model = YOLOv10(model_path)
    print("Model loaded successfully!")
    return model


def predict_layout(model, image_path: str, conf: float = 0.2, imgsz: int = 1024, device: str = "cpu"):
    """
    Perform document layout analysis on an image.
    
    Args:
        model: YOLOv10 model instance
        image_path: Path to input image
        conf: Confidence threshold
        imgsz: Image size for prediction
        device: Device to use ('cpu', 'cuda:0', 'mps', etc.)
    
    Returns:
        Detection results
    """
    print(f"Analyzing image: {image_path}")
    det_res = model.predict(
        image_path,
        imgsz=imgsz,
        conf=conf,
        device=device
    )
    return det_res


def visualize_results(image_path: str, results, save_path: str = None):
    """
    Visualize detection results on the image.
    
    Args:
        image_path: Path to original image
        results: YOLO detection results
        save_path: Optional path to save annotated image
    """
    # Get annotated image
    annotated_frame = results[0].plot(pil=True, line_width=3, font_size=16)
    
    # Display
    plt.figure(figsize=(20, 15))
    plt.imshow(annotated_frame)
    plt.axis('off')
    plt.title('DocLayout-YOLO Detection Results', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        cv2.imwrite(save_path, cv2.cvtColor(np.array(annotated_frame), cv2.COLOR_RGB2BGR))
        print(f"Annotated image saved to: {save_path}")
    
    plt.show()


def extract_detections(results) -> List[Dict[str, Any]]:
    """
    Extract detection information from results.
    
    Args:
        results: YOLO detection results
    
    Returns:
        List of detection dictionaries
    """
    detections = []
    result = results[0]
    
    if result.boxes is not None:
        boxes = result.boxes
        for i in range(len(boxes)):
            box = boxes[i]
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            detection = {
                "class_id": cls_id,
                "class_name": result.names[cls_id],
                "confidence": conf,
                "bbox": {
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3])
                },
                "width": float(xyxy[2] - xyxy[0]),
                "height": float(xyxy[3] - xyxy[1])
            }
            detections.append(detection)
    
    return detections


def save_results_json(detections: List[Dict[str, Any]], output_path: str):
    """
    Save detection results to JSON file.
    
    Args:
        detections: List of detection dictionaries
        output_path: Path to save JSON file
    """
    output = {
        "total_detections": len(detections),
        "detections": detections
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Results saved to: {output_path}")


def crop_table_images(image_path: str, detections: List[Dict[str, Any]], output_dir: Path) -> List[np.ndarray]:
    """
    Crop table regions from the image and save them.
    
    Args:
        image_path: Path to the original image
        detections: List of detection dictionaries
        output_dir: Directory to save cropped images
    
    Returns:
        List of cropped table images as numpy arrays
    """
    # Read the original image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Filter table detections
    table_detections = [det for det in detections if det['class_name'] == 'table']
    
    cropped_tables = []
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    
    for i, det in enumerate(table_detections, 1):
        bbox = det['bbox']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
        
        # Ensure coordinates are within image bounds
        h, w = img_rgb.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        # Crop the table region
        cropped = img_rgb[y1:y2, x1:x2]
        cropped_tables.append(cropped)
        
        # Save cropped image
        save_path = table_dir / f"table_{i}_conf_{det['confidence']:.3f}.jpg"
        cv2.imwrite(str(save_path), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
        print(f"Saved table {i} to: {save_path}")
    
    return cropped_tables


def display_cropped_tables(cropped_tables: List[np.ndarray], detections: List[Dict[str, Any]]):
    """
    Display cropped table images in a grid.
    
    Args:
        cropped_tables: List of cropped table images
        detections: List of detection dictionaries (for metadata)
    """
    if not cropped_tables:
        print("No tables found to display.")
        return
    
    table_detections = [det for det in detections if det['class_name'] == 'table']
    n_tables = len(cropped_tables)
    
    # Calculate grid dimensions
    cols = min(2, n_tables)
    rows = (n_tables + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 8 * rows))
    if n_tables == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if rows > 1 else axes
    
    for i, (cropped, det) in enumerate(zip(cropped_tables, table_detections)):
        ax = axes[i] if n_tables > 1 else axes[0]
        ax.imshow(cropped)
        ax.axis('off')
        ax.set_title(f"Table {i+1}\nConfidence: {det['confidence']:.3f}\n"
                    f"Size: {int(det['width'])} x {int(det['height'])}", 
                    fontsize=12, pad=10)
    
    # Hide unused subplots
    for i in range(n_tables, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def print_summary(detections: List[Dict[str, Any]]):
    """
    Print a summary of detections.
    
    Args:
        detections: List of detection dictionaries
    """
    print("\n" + "="*60)
    print("DOCUMENT LAYOUT ANALYSIS SUMMARY")
    print("="*60)
    print(f"Total detections: {len(detections)}\n")
    
    # Group by class
    class_counts = {}
    for det in detections:
        class_name = det["class_name"]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("Detections by class:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")
    
    print("\nDetailed detections:")
    for i, det in enumerate(detections, 1):
        print(f"\n{i}. {det['class_name']} (confidence: {det['confidence']:.3f})")
        print(f"   BBox: ({det['bbox']['x1']:.1f}, {det['bbox']['y1']:.1f}) -> "
              f"({det['bbox']['x2']:.1f}, {det['bbox']['y2']:.1f})")
        print(f"   Size: {det['width']:.1f} x {det['height']:.1f}")
    
    print("="*60 + "\n")


def main():
    """Main function to run DocLayout-YOLO analysis."""
    # Configuration
    # Update these paths as needed
    image_path = "../test.png"  # Update to your image path
    output_dir = Path("../output/doclayout_yolo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine device
    import torch
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    
    # Load model
    model = load_doclayout_model()
    
    # Perform prediction
    results = predict_layout(
        model=model,
        image_path=image_path,
        conf=0.2,
        imgsz=1024,
        device=device
    )
    
    # Extract detections
    detections = extract_detections(results)
    
    # Print summary
    print_summary(detections)
    
    # Save results
    json_path = output_dir / "detections.json"
    save_results_json(detections, str(json_path))
    
    # Visualize and save
    viz_path = output_dir / "annotated_image.jpg"
    visualize_results(image_path, results, save_path=str(viz_path))
    
    # Crop and display table images
    print("\n" + "="*60)
    print("CROPPING TABLE IMAGES")
    print("="*60)
    cropped_tables = crop_table_images(image_path, detections, output_dir)
    
    if cropped_tables:
        print(f"\nFound {len(cropped_tables)} table(s). Displaying...")
        display_cropped_tables(cropped_tables, detections)
    else:
        print("No tables detected in the image.")
    
    print(f"\nAnalysis complete! Results saved in: {output_dir}")


if __name__ == "__main__":
    main()

