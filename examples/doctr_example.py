"""
Simple example of using doctr to extract text and crop areas.
"""

from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Load model
print("Loading doctr OCR model...")
model = ocr_predictor(pretrained=True)
print("Model loaded!")

# Process image
# Note: Update this path to point to your image file
# You can use a relative path from the project root or an absolute path
image_path = "../test.png"  # Update this to your image path
print(f"\nProcessing: {image_path}")

# Get image dimensions for normalization conversion
img = Image.open(image_path)
img_width, img_height = img.size

doc = DocumentFile.from_images(image_path)
result = model(doc)

# Extract text and coordinates
words = []
full_text = []

for page in result.pages:
    for block in page.blocks:
        for line in block.lines:
            line_text = ""
            for word in line.words:
                word_text = word.value
                
                # Get bounding box from geometry
                geometry = word.geometry
                
                if hasattr(geometry, '__iter__'):
                    coords = list(geometry)
                    if len(coords) == 2 and isinstance(coords[0], (list, tuple, np.ndarray)):
                        # Polygon format: ((x1,y1), (x2,y2)) - typically normalized
                        xs = []
                        ys = []
                        for p in coords:
                            p_list = list(p)
                            x_val = float(p_list[0])
                            y_val = float(p_list[1])
                            xs.append(x_val)
                            ys.append(y_val)
                        
                        # Check if normalized (0-1) or pixel coordinates
                        if max(xs) <= 1.0 and max(ys) <= 1.0:
                            # Normalized - convert to pixels
                            bbox = (min(xs) * img_width, min(ys) * img_height,
                                   max(xs) * img_width, max(ys) * img_height)
                        else:
                            # Pixel coordinates
                            bbox = (min(xs), min(ys), max(xs), max(ys))
                    elif len(coords) == 4 and isinstance(coords[0], (int, float)):
                        # Already bbox: [x1, y1, x2, y2]
                        coords_list = [float(c) for c in coords]
                        if max(coords_list) <= 1.0:
                            # Normalized
                            bbox = (coords_list[0] * img_width, coords_list[1] * img_height,
                                   coords_list[2] * img_width, coords_list[3] * img_height)
                        else:
                            bbox = tuple(coords_list)
                    else:
                        continue
                else:
                    continue
                
                words.append({
                    'text': word_text,
                    'bbox': bbox,
                    'confidence': word.confidence if hasattr(word, 'confidence') else None
                })
                
                line_text += word_text + " "
            
            full_text.append(line_text.strip())

print(f"\nFound {len(words)} words")
print(f"\nFull text:\n{'\n'.join(full_text[:20])}...")

# Search for a specific text
search_text = "easing"  # Change this to your prompt
print(f"\nSearching for: '{search_text}'")

matches = []
for word in words:
    if search_text.lower() in word['text'].lower():
        matches.append(word)
        print(f"Found: '{word['text']}' at {word['bbox']}")

if matches:
    # Use first match
    match = matches[0]
    x1, y1, x2, y2 = match['bbox']
    
    # Convert image to array (already loaded earlier)
    img_array = np.array(img)
    
    # Add padding
    padding = 20
    h, w = img_array.shape[:2]
    x1 = max(0, int(x1 - padding))
    y1 = max(0, int(y1 - padding))
    x2 = min(w, int(x2 + padding))
    y2 = min(h, int(y2 + padding))
    
    cropped = img_array[y1:y2, x1:x2]
    
    # Display
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Original with highlight
    axes[0].imshow(img_array)
    rect = Rectangle((match['bbox'][0], match['bbox'][1]), 
                    match['bbox'][2] - match['bbox'][0],
                    match['bbox'][3] - match['bbox'][1],
                    linewidth=3, edgecolor='red', facecolor='none')
    axes[0].add_patch(rect)
    axes[0].set_title(f"Original - Found: '{match['text']}'", fontsize=14)
    axes[0].axis('off')
    
    # Cropped
    axes[1].imshow(cropped)
    axes[1].set_title("Cropped Area", fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Save cropped image
    Image.fromarray(cropped).save("output/cropped_doctr.png")
    print(f"\nSaved cropped image to: output/cropped_doctr.png")
else:
    print(f"No matches found for '{search_text}'")

