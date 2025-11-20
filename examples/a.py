import deepdoctection as dd
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
import re

# 1. instantiate analyzer
analyzer = dd.get_dd_analyzer()

# 2. analyze a document (PDF or image)
# For single images, we need to read the file and pass bytes
image_path = "../test.png"  # Update this to your image path
# Read image as bytes
with open(image_path, "rb") as f:
    image_bytes = f.read()
df = analyzer.analyze(path=image_path, bytes=image_bytes)

# 3. reset state (required before iterating)
df.reset_state()

# 4. iterate pages
doc = iter(df)
page = next(doc)

# 5. Load original image for cropping
original_image = Image.open(image_path)
img_array = np.array(original_image)

# 6. Extract and display cropped layout images
print("--------------------------------")
print("Extracting layout elements...")
print("--------------------------------")

# Search text to filter by
search_text = "easing"

# Collect all layout elements with their text
layout_elements = []
if hasattr(page, 'layouts'):
    for layout in page.layouts:
        if hasattr(layout, 'bbox'):
            bbox = layout.bbox
            layout_type = layout.category_name if hasattr(layout, 'category_name') else 'layout'
            # Get text content from layout - try multiple methods
            text_content = ""
            if hasattr(layout, 'text'):
                text_content = str(layout.text)
            elif hasattr(layout, 'get_text'):
                text_content = str(layout.get_text())
            elif hasattr(layout, 'text_content'):
                text_content = str(layout.text_content)
            # Try to get text from words or text blocks if available
            elif hasattr(layout, 'words'):
                text_content = " ".join([str(word) for word in layout.words if hasattr(word, 'text')])
            elif hasattr(layout, 'text_blocks'):
                text_content = " ".join([str(block.text) if hasattr(block, 'text') else str(block) for block in layout.text_blocks])
            
            layout_elements.append({
                'type': layout_type,
                'bbox': bbox,
                'layout': layout,
                'text': text_content
            })

# Also collect tables and figures separately
for i, table in enumerate(page.tables):
    if hasattr(table, 'bbox'):
        text_content = ""
        if hasattr(table, 'text'):
            text_content = str(table.text)
        elif hasattr(table, 'get_text'):
            text_content = str(table.get_text())
        elif hasattr(table, 'html'):
            # Extract text from HTML if available
            text_content = re.sub('<[^<]+?>', '', str(table.html))
        
        layout_elements.append({
            'type': 'table',
            'bbox': table.bbox,
            'layout': table,
            'index': i,
            'text': text_content
        })

if hasattr(page, 'figures'):
    for i, figure in enumerate(page.figures):
        if hasattr(figure, 'bbox'):
            text_content = ""
            if hasattr(figure, 'text'):
                text_content = figure.text
            elif hasattr(figure, 'get_text'):
                text_content = figure.get_text()
            
            layout_elements.append({
                'type': 'figure',
                'bbox': figure.bbox,
                'layout': figure,
                'index': i,
                'text': text_content
            })

print(f"Found {len(layout_elements)} total layout elements")

# Filter elements that contain the search text and calculate their areas
matching_elements = []
for element in layout_elements:
    text_content = element.get('text', '')
    if search_text.lower() in text_content.lower():
        # Extract bbox coordinates to calculate area
        bbox = element['bbox']
        try:
            # Get coordinates using the same method we'll use later
            if hasattr(bbox, 'as_list'):
                coords = bbox.as_list()
                x1, y1, x2, y2 = [float(c) for c in coords]
            elif hasattr(bbox, 'ulx'):
                x1, y1, x2, y2 = float(bbox.ulx), float(bbox.uly), float(bbox.lrx), float(bbox.lry)
            elif hasattr(bbox, 'x0'):
                x1, y1, x2, y2 = float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)
            elif hasattr(bbox, '__iter__') and not isinstance(bbox, str):
                coords = list(bbox)
                if len(coords) == 4:
                    x1, y1, x2, y2 = [float(c) for c in coords]
                else:
                    continue
            else:
                continue
            
            area = (x2 - x1) * (y2 - y1)
            element['area'] = area
            element['coords'] = (x1, y1, x2, y2)
            matching_elements.append(element)
            print(f"Found matching element: {element['type']} - Area: {area:.0f} - Text snippet: {text_content[:80]}...")
        except Exception as e:
            print(f"Error calculating area for element: {e}")
            continue

if not matching_elements:
    print(f"\nNo elements found containing '{search_text}'")
    layout_elements = []
else:
    # Find the smallest element by area
    smallest_element = min(matching_elements, key=lambda x: x.get('area', float('inf')))
    print(f"\nFound {len(matching_elements)} elements containing '{search_text}'")
    print(f"Smallest element: {smallest_element['type']} with area {smallest_element['area']:.0f}")
    print(f"Text: {smallest_element.get('text', '')[:200]}...")
    
    # Use only the smallest element for display
    layout_elements = [smallest_element]

# Display cropped layout images
if layout_elements:
    n_elements = len(layout_elements)
    cols = min(3, n_elements)
    rows = (n_elements + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if n_elements == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if isinstance(axes, np.ndarray) else [axes]
    else:
        axes = axes.flatten()
    
    for idx, element in enumerate(layout_elements):
        bbox = element['bbox']
        layout_type = element['type']
        
        # Get bounding box coordinates - use pre-calculated if available
        try:
            # If we already calculated coordinates during filtering, use them
            if 'coords' in element:
                x1, y1, x2, y2 = element['coords']
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            else:
                # Method 1: Try as_list() method (common in deepdoctection)
                if hasattr(bbox, 'as_list'):
                    coords = bbox.as_list()
                    x1, y1, x2, y2 = [int(c) for c in coords]
                # Method 2: Try direct attribute access (ulx, uly, lrx, lry)
                elif hasattr(bbox, 'ulx'):
                    x1, y1, x2, y2 = int(bbox.ulx), int(bbox.uly), int(bbox.lrx), int(bbox.lry)
                # Method 3: Try x0, y0, x1, y1
                elif hasattr(bbox, 'x0'):
                    x1, y1, x2, y2 = int(bbox.x0), int(bbox.y0), int(bbox.x1), int(bbox.y1)
                # Method 4: Try as iterable (list/tuple)
                elif hasattr(bbox, '__iter__') and not isinstance(bbox, str):
                    coords = list(bbox)
                    if len(coords) == 4:
                        # Check if it's (x, y, w, h) or (x1, y1, x2, y2)
                        # If x2 < x1 or y2 < y1, it's likely (x, y, w, h)
                        if len(coords) == 4 and (coords[2] < coords[0] or coords[3] < coords[1] or 
                                                 (coords[2] - coords[0]) > 10000 or (coords[3] - coords[1]) > 10000):
                            # Likely (x, y, w, h) - but this is unusual, so try direct
                            x1, y1, x2, y2 = [int(c) for c in coords]
                        else:
                            # Likely (x1, y1, x2, y2)
                            x1, y1, x2, y2 = [int(c) for c in coords]
                    else:
                        raise ValueError(f"Unexpected bbox format with {len(coords)} elements: {coords}")
                # Method 5: Try accessing as dict-like
                elif hasattr(bbox, 'get'):
                    x1 = int(bbox.get('x0', bbox.get('ulx', bbox.get('x', 0))))
                    y1 = int(bbox.get('y0', bbox.get('uly', bbox.get('y', 0))))
                    x2 = int(bbox.get('x1', bbox.get('lrx', bbox.get('x', 0) + bbox.get('width', 0))))
                    y2 = int(bbox.get('y1', bbox.get('lry', bbox.get('y', 0) + bbox.get('height', 0))))
                else:
                    # Debug: print bbox info for first element
                    if idx == 0:
                        print(f"Debug - Bbox type: {type(bbox)}")
                        print(f"Debug - Bbox value: {bbox}")
                        print(f"Debug - Bbox dir: {[attr for attr in dir(bbox) if not attr.startswith('_')]}")
                    # Try to get coordinates from the layout object directly
                    if hasattr(element['layout'], 'bounding_box'):
                        bbox = element['layout'].bounding_box
                        if hasattr(bbox, 'as_list'):
                            coords = bbox.as_list()
                            x1, y1, x2, y2 = [int(c) for c in coords]
                        elif hasattr(bbox, 'ulx'):
                            x1, y1, x2, y2 = int(bbox.ulx), int(bbox.uly), int(bbox.lrx), int(bbox.lry)
                        else:
                            raise ValueError(f"Cannot extract coordinates from bbox: {bbox}")
                    else:
                        raise ValueError(f"Cannot extract coordinates from bbox: {bbox}")
        except Exception as e:
            print(f"Error extracting bbox for {layout_type} (element {idx}): {e}")
            if idx == 0:  # Only print detailed error for first element
                print(f"Bbox type: {type(bbox)}, Bbox value: {bbox}")
                if hasattr(bbox, '__dict__'):
                    print(f"Bbox __dict__: {bbox.__dict__}")
            continue
        
        # Ensure coordinates are within image bounds
        h, w = img_array.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        # Crop the region
        cropped = img_array[y1:y2, x1:x2]
        
        # Display
        ax = axes[idx] if n_elements > 1 else axes[0]
        ax.imshow(cropped)
        ax.axis('off')
        title = f"{layout_type}"
        if 'index' in element:
            title += f" {element['index'] + 1}"
        title += f"\n({x2-x1}x{y2-y1})"
        # Add area and text snippet if available
        if 'area' in element:
            title += f"\nArea: {element['area']:.0f}"
        text_content = element.get('text', '')
        if text_content:
            text_snippet = text_content[:60].replace('\n', ' ')
            if len(text_content) > 60:
                text_snippet += "..."
            title += f"\n{text_snippet}"
        ax.set_title(title, fontsize=9, pad=5)
    
    # Hide unused subplots
    for idx in range(n_elements, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
else:
    print("No layout elements found to display.")

# 7. visualize full page results
print("\n--------------------------------")
print("Full page visualization:")
print("--------------------------------")
img = page.viz(show_figures=True, show_residual_layouts=True)
plt.figure(figsize=(20, 15))
plt.axis("off")
plt.imshow(img)
plt.show()

# 8. you can also get extracted text, tables, etc
print("--------------------------------")
print("Text:")
text = page.text
print(text)
print("--------------------------------")
print("Tables:")
for table in page.tables:
    print(table.text)
print("--------------------------------")

if page.tables:
    html_table = page.tables[0].html
    try:
        from IPython.core.display import HTML, display
        # Try to use IPython display (works in Jupyter/IPython)
        display(HTML(html_table))
    except (ImportError, NameError, RuntimeError):
        # If not in IPython/Jupyter, print HTML content
        print("\nTable found! HTML content:")
        print(html_table)
        # Optionally save to file:
        # with open("table.html", "w") as f:
        #     f.write(html_table)