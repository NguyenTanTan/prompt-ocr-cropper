"""
Document cropping using Mindee's doctr library.
Extracts text with character-level coordinates, finds areas matching a prompt,
and crops the image area (optionally including nearby checkboxes).
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import re

try:
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor
except ImportError:
    print("Installing doctr...")
    import subprocess
    subprocess.check_call(["pip", "install", "python-doctr[torch]"])
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor


def extract_text_with_coordinates(image_path: str, model=None):
    """
    Extract text with character-level coordinates using doctr.
    
    Args:
        image_path: Path to the image file
        model: Optional pre-loaded doctr model (for efficiency)
    
    Returns:
        Dictionary containing:
        - 'words': List of word-level detections with coordinates
        - 'characters': List of character-level detections with coordinates
        - 'full_text': Full extracted text
        - 'image_size': (width, height) of the image
    """
    if model is None:
        print("Loading doctr OCR model...")
        model = ocr_predictor(pretrained=True)
        print("Model loaded!")
    
    # Get image dimensions
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Load document
    doc = DocumentFile.from_images(image_path)
    
    # Perform OCR
    print("Performing OCR...")
    result = model(doc)
    
    # Extract words and characters with coordinates
    words = []
    characters = []
    full_text_parts = []
    
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                line_text = ""
                for word in line.words:
                    word_text = word.value
                    word_geometry = word.geometry
                    
                    # Get word bounding box coordinates
                    # geometry is typically normalized coordinates (0-1) or polygon
                    coords = word_geometry
                    if isinstance(coords, (list, tuple)) and len(coords) > 0:
                        if isinstance(coords[0], (list, tuple)) or (hasattr(coords[0], '__iter__') and not isinstance(coords[0], str)):
                            # Polygon format: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] or tuple of tuples
                            # Extract x, y values (handle numpy types)
                            xs = []
                            ys = []
                            for p in coords:
                                if hasattr(p, '__iter__') and not isinstance(p, str):
                                    p_list = list(p)
                                    xs.append(float(p_list[0]))
                                    ys.append(float(p_list[1]))
                                else:
                                    break
                            
                            if xs and ys:
                                # Check if normalized (0-1 range) or pixel coordinates
                                # If max > 1, likely pixel coordinates; otherwise normalized
                                max_x, max_y = max(xs), max(ys)
                                if max_x <= 1.0 and max_y <= 1.0:
                                    # Normalized coordinates - convert to pixel coordinates
                                    bbox = (min(xs) * img_width, min(ys) * img_height, 
                                           max(xs) * img_width, max(ys) * img_height)
                                else:
                                    # Pixel coordinates
                                    bbox = (min(xs), min(ys), max(xs), max(ys))
                            else:
                                continue
                        else:
                            # Already bbox format: [x1, y1, x2, y2] - check if normalized
                            coords_list = [float(c) for c in coords]
                            if len(coords_list) == 4:
                                if max(coords_list) <= 1.0:
                                    # Normalized - convert to pixel coordinates
                                    bbox = (coords_list[0] * img_width, coords_list[1] * img_height,
                                           coords_list[2] * img_width, coords_list[3] * img_height)
                                else:
                                    # Pixel coordinates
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
                    
                    # Extract character-level coordinates if available
                    if hasattr(word, 'chars') or hasattr(word, 'characters'):
                        chars = getattr(word, 'chars', None) or getattr(word, 'characters', None)
                        if chars:
                            for char in chars:
                                char_geometry = char.geometry if hasattr(char, 'geometry') else None
                                if char_geometry:
                                    if hasattr(char_geometry, 'bbox'):
                                        char_bbox = char_geometry.bbox
                                    else:
                                        coords = char_geometry
                                        if isinstance(coords, (list, tuple)) and len(coords) > 0:
                                            if isinstance(coords[0], (list, tuple)):
                                                xs = [p[0] for p in coords]
                                                ys = [p[1] for p in coords]
                                                char_bbox = (min(xs), min(ys), max(xs), max(ys))
                                            else:
                                                char_bbox = tuple(coords)
                                        else:
                                            continue
                                    
                                    characters.append({
                                        'text': char.value if hasattr(char, 'value') else str(char),
                                        'bbox': char_bbox,
                                        'confidence': char.confidence if hasattr(char, 'confidence') else None
                                    })
                
                full_text_parts.append(line_text.strip())
    
    full_text = "\n".join(full_text_parts)
    
    return {
        'words': words,
        'characters': characters,
        'full_text': full_text,
        'image_size': (img_width, img_height),
        'model': model  # Return model for reuse
    }


def group_nearby_matches(matches: List[Dict], max_distance: float = 200.0, 
                        max_horizontal_gap: float = 300.0, max_vertical_gap: float = 50.0,
                        min_score: float = 10.0) -> List[Dict]:
    """
    Group nearby matches together to form cell/region clusters.
    Uses a better algorithm that considers horizontal/vertical alignment for form fields.
    
    Args:
        matches: List of match dictionaries with bbox coordinates
        max_distance: Maximum Euclidean distance to consider matches as part of the same group
        max_horizontal_gap: Maximum horizontal gap for items in the same row
        max_vertical_gap: Maximum vertical gap for items in the same column
        min_score: Minimum score for a match to be included in grouping (filters low-quality matches)
    
    Returns:
        List of grouped matches, each with a combined bounding box
    """
    if not matches:
        return []
    
    # Filter out low-quality matches first
    matches = [m for m in matches if m.get('score', 0) >= min_score]
    
    if not matches:
        return []
    
    # Calculate centers and bounds of each match
    match_info = []
    for match in matches:
        bbox = match['bbox']
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        match_info.append({
            'match': match,
            'center': (center_x, center_y),
            'bbox': bbox,
            'width': width,
            'height': height
        })
    
    # Improved clustering: consider both distance and alignment
    groups = []
    used = set()
    
    for i, info1 in enumerate(match_info):
        if i in used:
            continue
        
        # Start a new group
        group = [info1['match']]
        group_info = [info1]
        used.add(i)
        
        # Find all nearby matches
        changed = True
        while changed:
            changed = False
            for j, info2 in enumerate(match_info):
                if j in used or i == j:
                    continue
                
                cx1, cy1 = info1['center']
                cx2, cy2 = info2['center']
                
                # Calculate distances
                euclidean_dist = ((cx2 - cx1)**2 + (cy2 - cy1)**2)**0.5
                horizontal_gap = abs(cx2 - cx1)
                vertical_gap = abs(cy2 - cy1)
                
                # Check if they should be grouped
                # Same row: similar Y, reasonable X gap
                same_row = vertical_gap <= max_vertical_gap and horizontal_gap <= max_horizontal_gap
                # Same column: similar X, reasonable Y gap
                same_col = horizontal_gap <= max_vertical_gap and vertical_gap <= max_horizontal_gap
                # Close together: within max_distance
                close = euclidean_dist <= max_distance
                
                if same_row or same_col or close:
                    # Also check if any existing group member is close to this match
                    for existing_info in group_info:
                        ex, ey = existing_info['center']
                        dist_to_existing = ((cx2 - ex)**2 + (cy2 - ey)**2)**0.5
                        h_gap = abs(cx2 - ex)
                        v_gap = abs(cy2 - ey)
                        
                        if (v_gap <= max_vertical_gap and h_gap <= max_horizontal_gap) or \
                           (h_gap <= max_vertical_gap and v_gap <= max_horizontal_gap) or \
                           dist_to_existing <= max_distance:
                            group.append(info2['match'])
                            group_info.append(info2)
                            used.add(j)
                            changed = True
                            break
        
        # Create combined bounding box for the group
        if group:
            all_bboxes = [m['bbox'] for m in group]
            x1 = min(b[0] for b in all_bboxes)
            y1 = min(b[1] for b in all_bboxes)
            x2 = max(b[2] for b in all_bboxes)
            y2 = max(b[3] for b in all_bboxes)
            
            # Combine all texts
            combined_text = " | ".join([m['text'] for m in group])
            
            groups.append({
                'type': 'grouped',
                'text': combined_text,
                'bbox': (x1, y1, x2, y2),
                'matches': group,
                'match_count': len(group),
                'score': max(m.get('score', 0) for m in group)  # Use highest score
            })
    
    # Calculate relevance score for each group
    # Groups with higher average score and more matches are better
    for group in groups:
        if group['matches']:
            avg_score = sum(m.get('score', 0) for m in group['matches']) / len(group['matches'])
            max_score = max(m.get('score', 0) for m in group['matches'])
            # Relevance combines: match count, average score, and max score
            group['relevance'] = (group['match_count'] * 0.3) + (avg_score * 0.4) + (max_score * 0.3)
        else:
            group['relevance'] = group.get('score', 0)
    
    # Sort groups by relevance (prefer groups with good matches, not just many matches)
    groups.sort(key=lambda x: x.get('relevance', 0), reverse=True)
    
    return groups


def find_matching_areas(ocr_result: Dict, prompt: str, match_mode: str = "contains", 
                       multi_term: bool = False) -> List[Dict]:
    """
    Find areas in the document that match the prompt.
    
    Args:
        ocr_result: Result from extract_text_with_coordinates
        prompt: Text to search for (can be comma-separated for multiple terms)
        match_mode: "exact" or "contains"
        multi_term: If True, treat comma-separated terms as separate search terms
    
    Returns:
        List of matching areas with coordinates, sorted by relevance (best first)
        If multi_term is True, returns grouped matches
    """
    prompt_lower = prompt.lower().strip()
    
    # Check if prompt contains multiple terms (comma-separated)
    if multi_term and ',' in prompt:
        search_terms = [term.strip() for term in prompt.split(',')]
        print(f"Multi-term search detected: {len(search_terms)} terms")
        
        # Find matches for each term
        all_matches = []
        term_match_counts = {}  # Track how many matches per term
        for term in search_terms:
            term_matches = find_matching_areas(ocr_result, term, match_mode, multi_term=False)
            # Filter low-quality matches before adding
            term_matches = [m for m in term_matches if m.get('score', 0) >= 15]
            all_matches.extend(term_matches)
            term_match_counts[term] = len(term_matches)
        
        print(f"Matches per term: {term_match_counts}")
        
        # Group nearby matches together (will use default params, can be overridden in main)
        # Filter low-quality matches (score < 15) to avoid grouping noise
        if all_matches:
            grouped = group_nearby_matches(all_matches, max_distance=250.0, 
                                         max_horizontal_gap=400.0, max_vertical_gap=60.0,
                                         min_score=15.0)  # Only group matches with score >= 15
            return grouped
        else:
            return []
    
    # Single term search (original logic)
    prompt_words = prompt_lower.split()
    matches = []
    
    words = ocr_result['words']
    
    # First, try to find full phrase matches (highest priority)
    if len(prompt_words) > 1:
        # Try exact phrase match first
        for i in range(len(words) - len(prompt_words) + 1):
            combined_text = " ".join([w['text'].lower() for w in words[i:i+len(prompt_words)]])
            
            # Exact match
            if combined_text == prompt_lower:
                bboxes = [w['bbox'] for w in words[i:i+len(prompt_words)]]
                x1 = min(b[0] for b in bboxes)
                y1 = min(b[1] for b in bboxes)
                x2 = max(b[2] for b in bboxes)
                y2 = max(b[3] for b in bboxes)
                
                matches.append({
                    'type': 'phrase_exact',
                    'text': " ".join([w['text'] for w in words[i:i+len(prompt_words)]]),
                    'bbox': (x1, y1, x2, y2),
                    'confidence': None,
                    'score': 100,  # Highest score for exact phrase match
                    'word_indices': list(range(i, i+len(prompt_words)))
                })
            
            # Contains match (phrase contains prompt or vice versa)
            elif prompt_lower in combined_text or combined_text in prompt_lower:
                bboxes = [w['bbox'] for w in words[i:i+len(prompt_words)]]
                x1 = min(b[0] for b in bboxes)
                y1 = min(b[1] for b in bboxes)
                x2 = max(b[2] for b in bboxes)
                y2 = max(b[3] for b in bboxes)
                
                matches.append({
                    'type': 'phrase_contains',
                    'text': " ".join([w['text'] for w in words[i:i+len(prompt_words)]]),
                    'bbox': (x1, y1, x2, y2),
                    'confidence': None,
                    'score': 80,  # High score for phrase contains
                    'word_indices': list(range(i, i+len(prompt_words)))
                })
    
    # Then search for single word matches (lower priority, only if no phrase matches)
    if not matches:
        for i, word in enumerate(words):
            word_text = word['text'].lower()
            is_match = False
            score = 0
            
            if match_mode == "exact":
                is_match = word_text == prompt_lower
                score = 50 if is_match else 0
            elif match_mode == "contains":
                if prompt_lower in word_text:
                    is_match = True
                    score = 40
                elif word_text in prompt_lower and len(word_text) > 2:  # Avoid single letter matches
                    is_match = True
                    score = 30
            
            if is_match:
                matches.append({
                    'type': 'word',
                    'text': word['text'],
                    'bbox': word['bbox'],
                    'confidence': word.get('confidence'),
                    'score': score,
                    'index': i
                })
    
    # Sort by score (highest first), then by type priority
    type_priority = {'phrase_exact': 3, 'phrase_contains': 2, 'word': 0}
    matches.sort(key=lambda x: (x.get('score', 0), type_priority.get(x['type'], 0)), reverse=True)
    
    return matches


def find_nearby_checkboxes(image: np.ndarray, text_bbox: Tuple[float, float, float, float], 
                          search_radius: int = 100) -> List[Dict]:
    """
    Find checkboxes near the text area using simple image processing.
    
    Args:
        image: Image as numpy array
        text_bbox: Bounding box of the text area (x1, y1, x2, y2)
        search_radius: Radius to search for checkboxes (in pixels)
    
    Returns:
        List of detected checkbox bounding boxes
    """
    import cv2
    
    x1, y1, x2, y2 = text_bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # Expand search area
    h, w = image.shape[:2]
    search_x1 = max(0, int(center_x - search_radius))
    search_y1 = max(0, int(center_y - search_radius))
    search_x2 = min(w, int(center_x + search_radius))
    search_y2 = min(h, int(center_y + search_radius))
    
    # Extract search region
    search_region = image[search_y1:search_y2, search_x1:search_x2]
    
    if search_region.size == 0:
        return []
    
    # Convert to grayscale if needed
    if len(search_region.shape) == 3:
        gray = cv2.cvtColor(search_region, cv2.COLOR_RGB2GRAY)
    else:
        gray = search_region
    
    # Use adaptive thresholding for better detection
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    checkboxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        
        # Stricter filters for checkbox-like shapes
        if area < 15 or area > 400:  # Too small or too large
            continue
        
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.6 or aspect_ratio > 1.6:  # Not roughly square
            continue
        
        # Check if it's roughly square (width and height similar)
        size_ratio = min(w, h) / max(w, h) if max(w, h) > 0 else 0
        if size_ratio < 0.7:  # Not square enough
            continue
        
        # Check for border/edge characteristics (checkboxes usually have borders)
        # Extract the region
        roi = gray[y:y+h, x:x+w] if len(gray.shape) == 2 else gray[y:y+h, x:x+w, 0]
        if roi.size == 0:
            continue
        
        # Check edge density (checkboxes have strong edges)
        edges = cv2.Canny(roi, 50, 150)
        edge_density = np.sum(edges > 0) / (w * h)
        
        # Check if it has a border (edges around the perimeter)
        border_region = np.concatenate([
            edges[0, :],  # top
            edges[-1, :],  # bottom
            edges[:, 0],  # left
            edges[:, -1]  # right
        ])
        border_density = np.sum(border_region > 0) / len(border_region)
        
        # Checkbox should have reasonable edge density and border
        if edge_density < 0.1 or border_density < 0.3:
            continue
        
        # Convert back to full image coordinates
        abs_x1 = search_x1 + x
        abs_y1 = search_y1 + y
        abs_x2 = search_x1 + x + w
        abs_y2 = search_y1 + y + h
        
        checkboxes.append({
            'bbox': (abs_x1, abs_y1, abs_x2, abs_y2),
            'area': area,
            'aspect_ratio': aspect_ratio,
            'edge_density': edge_density,
            'border_density': border_density
        })
    
    # Sort by distance from text center (closest first)
    checkboxes.sort(key=lambda cb: (
        ((cb['bbox'][0] + cb['bbox'][2])/2 - center_x)**2 + 
        ((cb['bbox'][1] + cb['bbox'][3])/2 - center_y)**2
    ))
    
    # Limit to top 5 closest checkboxes
    return checkboxes[:5]


def crop_image_area(image_path: str, bbox: Tuple[float, float, float, float], 
                   padding: int = 20, include_checkbox: bool = False,
                   checkbox_search_radius: int = 100) -> Tuple[np.ndarray, Dict]:
    """
    Crop an area from the image based on bounding box coordinates.
    
    Args:
        image_path: Path to the image file
        bbox: Bounding box (x1, y1, x2, y2)
        padding: Padding to add around the bbox (in pixels)
        include_checkbox: Whether to search for and include nearby checkboxes
        checkbox_search_radius: Radius to search for checkboxes
    
    Returns:
        Tuple of (cropped_image, metadata_dict)
    """
    # Load image
    img = Image.open(image_path)
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    
    x1, y1, x2, y2 = bbox
    
    # Find checkboxes if requested
    checkbox_bboxes = []
    if include_checkbox:
        checkbox_bboxes = find_nearby_checkboxes(img_array, bbox, checkbox_search_radius)
    
    # Expand bbox to include checkboxes if found
    if checkbox_bboxes:
        all_x1 = [x1] + [cb['bbox'][0] for cb in checkbox_bboxes]
        all_y1 = [y1] + [cb['bbox'][1] for cb in checkbox_bboxes]
        all_x2 = [x2] + [cb['bbox'][2] for cb in checkbox_bboxes]
        all_y2 = [y2] + [cb['bbox'][3] for cb in checkbox_bboxes]
        x1, y1 = min(all_x1), min(all_y1)
        x2, y2 = max(all_x2), max(all_y2)
    
    # Add padding
    x1 = max(0, int(x1 - padding))
    y1 = max(0, int(y1 - padding))
    x2 = min(w, int(x2 + padding))
    y2 = min(h, int(y2 + padding))
    
    # Crop
    cropped = img_array[y1:y2, x1:x2]
    
    metadata = {
        'original_bbox': bbox,
        'cropped_bbox': (x1, y1, x2, y2),
        'padding': padding,
        'checkboxes_found': len(checkbox_bboxes),
        'checkbox_bboxes': checkbox_bboxes
    }
    
    return cropped, metadata


def main():
    """Main function to demonstrate the cropping workflow."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Crop document areas using doctr OCR")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument("prompt", type=str, help="Text to search for in the document")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output path for cropped image")
    parser.add_argument("--padding", "-p", type=int, default=20, help="Padding around the cropped area (pixels)")
    parser.add_argument("--include-checkbox", action="store_true", help="Include nearby checkboxes in the crop")
    parser.add_argument("--checkbox-radius", type=int, default=100, help="Radius to search for checkboxes")
    parser.add_argument("--match-mode", type=str, default="contains", choices=["exact", "contains"],
                       help="Text matching mode: 'exact' for exact matches, 'contains' for substring matches")
    parser.add_argument("--group-distance", type=float, default=250.0,
                       help="Maximum distance for grouping matches (pixels)")
    parser.add_argument("--group-horizontal-gap", type=float, default=400.0,
                       help="Maximum horizontal gap for items in same row (pixels)")
    parser.add_argument("--group-vertical-gap", type=float, default=60.0,
                       help="Maximum vertical gap for items in same column (pixels)")
    parser.add_argument("--show", action="store_true", help="Display the results")
    
    args = parser.parse_args()
    
    # Extract text with coordinates
    print(f"Processing image: {args.image_path}")
    ocr_result = extract_text_with_coordinates(args.image_path)
    
    print(f"\nExtracted {len(ocr_result['words'])} words")
    print(f"Extracted {len(ocr_result['characters'])} characters")
    print(f"\nFull text preview:\n{ocr_result['full_text'][:500]}...")
    
    # Check if multi-term search (comma-separated)
    is_multi_term = ',' in args.prompt
    
    # Find matching areas
    print(f"\nSearching for: '{args.prompt}'")
    if is_multi_term:
        print("(Multi-term search: will group nearby matches)")
    
    matches = find_matching_areas(ocr_result, args.prompt, args.match_mode, multi_term=is_multi_term)
    
    # If multi-term and we have matches, re-group with custom parameters if provided
    if is_multi_term and matches and (args.group_distance != 250.0 or 
                                      args.group_horizontal_gap != 400.0 or 
                                      args.group_vertical_gap != 60.0):
        # Extract all individual matches from groups
        all_individual_matches = []
        for group in matches:
            if 'matches' in group:
                all_individual_matches.extend(group['matches'])
            else:
                all_individual_matches.append(group)
        
        # Re-group with custom parameters
        matches = group_nearby_matches(all_individual_matches, 
                                     max_distance=args.group_distance,
                                     max_horizontal_gap=args.group_horizontal_gap,
                                     max_vertical_gap=args.group_vertical_gap,
                                     min_score=15.0)  # Filter low-quality matches
    
    if not matches:
        print(f"No matches found for '{args.prompt}'")
        return
    
    print(f"Found {len(matches)} match(es)")
    
    # Show top matches
    print("\nTop matches:")
    for i, m in enumerate(matches[:5], 1):
        match_type = m.get('type', 'unknown')
        score = m.get('score', 0)
        relevance = m.get('relevance', score)
        match_count = m.get('match_count', 1)
        if match_count > 1:
            print(f"  {i}. [{match_type}] Relevance: {relevance:.1f} (Score: {score}, {match_count} matches)")
            print(f"      Text: '{m['text'][:120]}...'")
            print(f"      BBox: {m['bbox']}")
        else:
            print(f"  {i}. [{match_type}] Score: {score} - '{m['text']}' at {m['bbox']}")
    
    # Use the first match (best match, already sorted by score)
    match = matches[0]
    match_count = match.get('match_count', 1)
    if match_count > 1:
        print(f"\nUsing best grouped match: {match_count} items grouped together")
        print(f"Texts: {match['text']}")
    else:
        print(f"\nUsing best match: '{match['text']}' (type: {match.get('type', 'unknown')}, score: {match.get('score', 0)})")
    print(f"Bounding box: {match['bbox']}")
    
    # Crop the image
    print("\nCropping image...")
    cropped, metadata = crop_image_area(
        args.image_path,
        match['bbox'],
        padding=args.padding,
        include_checkbox=args.include_checkbox,
        checkbox_search_radius=args.checkbox_radius
    )
    
    print(f"Cropped area: {metadata['cropped_bbox']}")
    if metadata['checkboxes_found'] > 0:
        print(f"Found {metadata['checkboxes_found']} nearby checkbox(es)")
    
    # Save or display
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cropped).save(output_path)
        print(f"\nSaved cropped image to: {output_path}")
    
    if args.show or not args.output:
        # Display results
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Original image with highlighted area
        original_img = Image.open(args.image_path)
        axes[0].imshow(original_img)
        axes[0].set_title("Original Image with Match Highlighted", fontsize=14)
        
        # Draw bounding box
        x1, y1, x2, y2 = match['bbox']
        from matplotlib.patches import Rectangle
        rect = Rectangle((x1, y1), x2-x1, y2-y1, linewidth=3, 
                        edgecolor='red', facecolor='none', label='Selected region')
        axes[0].add_patch(rect)
        
        # If grouped match, also show individual matches
        if match.get('match_count', 1) > 1 and 'matches' in match:
            for i, sub_match in enumerate(match['matches']):
                sx1, sy1, sx2, sy2 = sub_match['bbox']
                sub_rect = Rectangle((sx1, sy1), sx2-sx1, sy2-sy1,
                                    linewidth=1, edgecolor='orange', 
                                    facecolor='none', linestyle='--', alpha=0.7)
                axes[0].add_patch(sub_rect)
        
        # Draw checkbox bboxes if found
        if metadata['checkbox_bboxes']:
            for i, cb in enumerate(metadata['checkbox_bboxes']):
                cb_x1, cb_y1, cb_x2, cb_y2 = cb['bbox']
                cb_rect = Rectangle((cb_x1, cb_y1), cb_x2-cb_x1, cb_y2-cb_y1,
                                   linewidth=2, edgecolor='blue', facecolor='none',
                                   linestyle=':', label='Checkbox' if i == 0 else '')
                axes[0].add_patch(cb_rect)
        
        axes[0].legend(loc='upper right')
        
        axes[0].axis('off')
        
        # Cropped image
        axes[1].imshow(cropped)
        axes[1].set_title(f"Cropped Area\nMatch: '{match['text']}'", fontsize=14)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

