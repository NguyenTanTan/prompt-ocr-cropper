#!/usr/bin/env python3
"""
Hybrid Document Cropping using DocTR OCR + Qwen-VL Embeddings
Combines precise text detection from doctr with semantic understanding from Qwen-VL.

This tool implements a hybrid approach that:
1. Uses DocTR to detect text blocks (precise text localization)
2. Uses Qwen-VL embeddings to compute semantic similarity (understands meaning)
3. Groups nearby high-scoring patches (smart region clustering)
4. Crops the best matching regions (accurate extraction)

Key advantages over parent scripts:
- More accurate than grid-based cropping (text blocks vs fixed grid)
- More semantic than text matching (embeddings vs string matching)
- Flexible grouping strategies (grid, form-aware, or auto)
- Combined CLI from both parent scripts

Usage:
    python doctr_embedding_crop.py input/test.png "residential status"
    python doctr_embedding_crop.py input/test.png "VIN" --threshold 0.3 --grouping-method form
    python doctr_embedding_crop.py input/test.png "signature" --top-n 3
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# DocTR imports
try:
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor
except ImportError:
    print("Installing doctr...")
    import subprocess
    subprocess.check_call(["pip", "install", "python-doctr[torch]"])
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor


# Global model caches
_qwen_cache = {}
_doctr_cache = {}


def initialize_qwen(model_name="Qwen/Qwen2-VL-2B-Instruct"):
    """Initialize Qwen-VL model (cached per model name)."""
    global _qwen_cache
    if model_name not in _qwen_cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Qwen-VL model: {model_name} on {device}...")
        
        # Load model with appropriate settings for CPU
        if device == "cpu":
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            model = model.to(device)
        else:
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                device_map="auto"
            )
        
        processor = AutoProcessor.from_pretrained(model_name)
        _qwen_cache[model_name] = (model, processor, device)
        print("Qwen-VL model loaded successfully!")
    return _qwen_cache[model_name]


def initialize_doctr():
    """Initialize DocTR OCR model (cached)."""
    global _doctr_cache
    if 'model' not in _doctr_cache:
        print("Loading DocTR OCR model...")
        model = ocr_predictor(pretrained=True)
        _doctr_cache['model'] = model
        print("DocTR model loaded successfully!")
    return _doctr_cache['model']


# Constants
DEFAULT_PADDING = 30
DEFAULT_SCORE_THRESHOLD = 0.1
DEFAULT_MAX_MATCHES = 20
DEFAULT_GROUP_DISTANCE = 250.0
DEFAULT_GROUP_HORIZONTAL_GAP = 400.0
DEFAULT_GROUP_VERTICAL_GAP = 60.0
DEFAULT_MIN_SCORE = 0.2
DEFAULT_MAX_RIGHTWARD = 600
DEFAULT_MAX_DOWNWARD = 150
DEFAULT_SAME_ROW_TOLERANCE = 40
DEFAULT_MAX_VALUE_DISTANCE = 1200


def extract_text_blocks_with_bbox(image_path: str, model=None) -> Dict:
    """
    Extract text lines with bounding boxes using doctr OCR.
    Uses line-level detection for finer granularity than blocks.
    
    Args:
        image_path: Path to the image file
        model: Optional pre-loaded doctr model (for efficiency)
    
    Returns:
        Dictionary containing:
        - 'blocks': List of line-level detections with coordinates and text
        - 'patches': List of patch dictionaries for similarity computation
        - 'image_size': (width, height) of the image
        - 'model': The doctr model (for reuse)
    """
    if model is None:
        model = initialize_doctr()
    
    # Get image dimensions
    img = Image.open(image_path)
    img_width, img_height = img.size
    img_array = np.array(img)
    
    # Load document
    doc = DocumentFile.from_images(image_path)
    
    # Perform OCR
    print("Performing OCR to detect text blocks...")
    result = model(doc)
    
    # Extract block-level information (use lines within blocks for finer granularity)
    blocks = []
    patches = []
    
    for page in result.pages:
        for block in page.blocks:
            # Process each line within the block for finer granularity
            for line in block.lines:
                # Get line geometry
                line_geometry = line.geometry
                
                # Extract bounding box coordinates
                if isinstance(line_geometry, (list, tuple)) and len(line_geometry) > 0:
                    if isinstance(line_geometry[0], (list, tuple)) or (hasattr(line_geometry[0], '__iter__') and not isinstance(line_geometry[0], str)):
                        # Polygon format
                        xs = []
                        ys = []
                        for p in line_geometry:
                            if hasattr(p, '__iter__') and not isinstance(p, str):
                                p_list = list(p)
                                xs.append(float(p_list[0]))
                                ys.append(float(p_list[1]))
                        
                        if xs and ys:
                            # Check if normalized or pixel coordinates
                            max_x, max_y = max(xs), max(ys)
                            if max_x <= 1.0 and max_y <= 1.0:
                                # Normalized - convert to pixel
                                bbox = (min(xs) * img_width, min(ys) * img_height,
                                       max(xs) * img_width, max(ys) * img_height)
                            else:
                                bbox = (min(xs), min(ys), max(xs), max(ys))
                        else:
                            continue
                    else:
                        # Already bbox format
                        coords_list = [float(c) for c in line_geometry]
                        if len(coords_list) == 4:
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
                
                # Extract text from words in the line
                line_words = [word.value for word in line.words]
                line_text = " ".join(line_words)
                
                # Convert bbox to integers for cropping
                x1, y1, x2, y2 = bbox
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Ensure coordinates are within bounds
                x1 = max(0, min(x1, img_width - 1))
                y1 = max(0, min(y1, img_height - 1))
                x2 = max(x1 + 1, min(x2, img_width))
                y2 = max(y1 + 1, min(y2, img_height))
                
                # Crop image patch for this line
                patch_image = img_array[y1:y2, x1:x2]
                
                blocks.append({
                    'text': line_text,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': None  # DocTR lines don't have direct confidence
                })
                
                patches.append({
                    'coord': (x1, y1, x2, y2),
                    'image': patch_image,
                    'text': line_text
                })
    
    print(f"Extracted {len(blocks)} text lines (from {len(result.pages[0].blocks) if result.pages else 0} blocks)")
    
    return {
        'blocks': blocks,
        'patches': patches,
        'image_size': (img_width, img_height),
        'model': model
    }


def compute_similarity_scores(patches, prompt, model, processor, device):
    """
    Compute Qwen-VL similarity scores for all patches using vision embeddings.
    
    Args:
        patches: List of patch dictionaries with 'image' and 'coord' keys
        prompt: Text prompt to match against
        model: Qwen-VL model
        processor: Qwen-VL processor
        device: Device to run on
    
    Returns:
        scores: List of similarity scores aligned with patches
        patch_embeds: List of patch embeddings
    """
    print(f"Computing similarity scores for prompt: '{prompt}'...")
    
    # Step 1: Get text embedding by processing with a dummy image
    print("Step 1: Embedding prompt...")
    dummy_img = Image.new('RGB', (224, 224), color='white')
    
    text_messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": dummy_img},
            {"type": "text", "text": prompt}
        ]
    }]
    
    text_formatted = processor.apply_chat_template(
        text_messages, 
        tokenize=False, 
        add_generation_prompt=False
    )
    
    text_inputs = processor(
        text=[text_formatted],
        images=[dummy_img],
        padding=True,
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        # Get vision embeddings from the model
        text_outputs = model(**text_inputs, output_hidden_states=True)
        # Extract the last hidden state and pool
        if hasattr(text_outputs, 'hidden_states') and text_outputs.hidden_states:
            text_hidden = text_outputs.hidden_states[-1]
            # Mean pool across sequence
            text_emb = text_hidden.mean(dim=1)  # [1, hidden_dim]
        else:
            raise ValueError("Could not extract text embedding from model")
        
        # Normalize
        text_emb = F.normalize(text_emb, p=2, dim=-1)
    
    # Step 2: Get embeddings for each patch
    print(f"Step 2: Embedding {len(patches)} patches...")
    patch_embeds = []
    
    for i, patch_dict in enumerate(patches):
        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(patches)} patches...")
        
        # Convert patch image to PIL Image
        patch_image = patch_dict["image"]
        if isinstance(patch_image, np.ndarray):
            # Handle different image formats
            if len(patch_image.shape) == 2:
                # Grayscale
                patch_img = Image.fromarray(patch_image).convert("RGB")
            elif patch_image.shape[2] == 4:
                # RGBA
                patch_img = Image.fromarray(patch_image[:, :, :3]).convert("RGB")
            else:
                patch_img = Image.fromarray(patch_image).convert("RGB")
        else:
            patch_img = patch_image.convert("RGB")
        
        # Create message for patch
        patch_messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": patch_img},
                {"type": "text", "text": "describe"}
            ]
        }]
        
        patch_formatted = processor.apply_chat_template(
            patch_messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        try:
            patch_inputs = processor(
                text=[patch_formatted],
                images=[patch_img],
                padding=True,
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                patch_outputs = model(**patch_inputs, output_hidden_states=True)
                
                if hasattr(patch_outputs, 'hidden_states') and patch_outputs.hidden_states:
                    patch_hidden = patch_outputs.hidden_states[-1]
                    patch_emb = patch_hidden.mean(dim=1)  # [1, hidden_dim]
                else:
                    raise ValueError("Could not extract patch embedding")
                
                # Normalize
                patch_emb = F.normalize(patch_emb, p=2, dim=-1)
                patch_embeds.append(patch_emb)
        
        except Exception as e:
            print(f"Warning: Error processing patch {i}: {e}")
            # Use zero embedding as fallback
            patch_embeds.append(torch.zeros_like(text_emb))
    
    # Step 3: Compute cosine similarity
    print("Step 3: Computing similarity scores...")
    scores = []
    for patch_emb in patch_embeds:
        # Cosine similarity (already normalized)
        score = (text_emb * patch_emb).sum(dim=-1)
        scores.append(float(score.item()))
    
    print(f"Computed {len(scores)} similarity scores")
    print(f"Score range: [{min(scores):.4f}, {max(scores):.4f}]")
    
    return scores, patch_embeds


def group_nearby_patches_grid(patches, scores, max_distance=250.0):
    """
    Group patches using distance-based clustering (from grid_crop.py).
    
    Args:
        patches: List of patch dictionaries
        scores: List of scores for each patch
        max_distance: Maximum distance between patch centers to group
    
    Returns:
        List of grouped regions
    """
    if not patches:
        return []
    
    # Create patch info with scores
    patch_info = []
    for i, (patch, score) in enumerate(zip(patches, scores)):
        coord = patch['coord']
        center_x = (coord[0] + coord[2]) / 2
        center_y = (coord[1] + coord[3]) / 2
        patch_info.append({
            'index': i,
            'patch': patch,
            'score': score,
            'coord': coord,
            'center': (center_x, center_y)
        })
    
    # Group nearby patches
    groups = []
    used = set()
    
    for i, info in enumerate(patch_info):
        if i in used:
            continue
        
        # Start new group
        group = [info]
        used.add(i)
        
        # Find nearby patches
        for j, other_info in enumerate(patch_info):
            if j in used or j == i:
                continue
            
            # Check distance to any member of current group
            for member in group:
                cx1, cy1 = member['center']
                cx2, cy2 = other_info['center']
                distance = ((cx2 - cx1)**2 + (cy2 - cy1)**2)**0.5
                
                if distance <= max_distance:
                    group.append(other_info)
                    used.add(j)
                    break
        
        # Create region from group
        if group:
            all_coords = [g['coord'] for g in group]
            x1 = min(c[0] for c in all_coords)
            y1 = min(c[1] for c in all_coords)
            x2 = max(c[2] for c in all_coords)
            y2 = max(c[3] for c in all_coords)
            
            avg_score = sum(g['score'] for g in group) / len(group)
            max_score = max(g['score'] for g in group)
            
            groups.append({
                'bbox': (x1, y1, x2, y2),
                'patches': [g['patch'] for g in group],
                'patch_indices': [g['index'] for g in group],
                'patch_count': len(group),
                'avg_score': avg_score,
                'max_score': max_score,
                'text': " | ".join([g['patch']['text'] for g in group])
            })
    
    return groups


def group_nearby_patches_form(patches, scores, max_horizontal_gap=400.0, 
                               max_vertical_gap=60.0, max_distance=250.0):
    """
    Group patches using form-aware clustering (from doctr_crop.py).
    Considers horizontal/vertical alignment for form fields.
    
    Args:
        patches: List of patch dictionaries
        scores: List of scores for each patch
        max_horizontal_gap: Max horizontal gap for same row
        max_vertical_gap: Max vertical gap for same column
        max_distance: Max euclidean distance
    
    Returns:
        List of grouped regions
    """
    if not patches:
        return []
    
    # Create patch info
    patch_info = []
    for i, (patch, score) in enumerate(zip(patches, scores)):
        coord = patch['coord']
        center_x = (coord[0] + coord[2]) / 2
        center_y = (coord[1] + coord[3]) / 2
        patch_info.append({
            'index': i,
            'patch': patch,
            'score': score,
            'coord': coord,
            'center': (center_x, center_y)
        })
    
    # Group with form-aware logic
    groups = []
    used = set()
    
    for i, info1 in enumerate(patch_info):
        if i in used:
            continue
        
        # Start new group
        group = [info1]
        used.add(i)
        
        # Iteratively find nearby patches
        changed = True
        while changed:
            changed = False
            for j, info2 in enumerate(patch_info):
                if j in used:
                    continue
                
                # Check if close to any existing group member
                for member in group:
                    cx1, cy1 = member['center']
                    cx2, cy2 = info2['center']
                    
                    euclidean_dist = ((cx2 - cx1)**2 + (cy2 - cy1)**2)**0.5
                    horizontal_gap = abs(cx2 - cx1)
                    vertical_gap = abs(cy2 - cy1)
                    
                    # Same row, same column, or close
                    same_row = vertical_gap <= max_vertical_gap and horizontal_gap <= max_horizontal_gap
                    same_col = horizontal_gap <= max_vertical_gap and vertical_gap <= max_horizontal_gap
                    close = euclidean_dist <= max_distance
                    
                    if same_row or same_col or close:
                        group.append(info2)
                        used.add(j)
                        changed = True
                        break
        
        # Create region from group
        if group:
            all_coords = [g['coord'] for g in group]
            x1 = min(c[0] for c in all_coords)
            y1 = min(c[1] for c in all_coords)
            x2 = max(c[2] for c in all_coords)
            y2 = max(c[3] for c in all_coords)
            
            avg_score = sum(g['score'] for g in group) / len(group)
            max_score = max(g['score'] for g in group)
            
            groups.append({
                'bbox': (x1, y1, x2, y2),
                'patches': [g['patch'] for g in group],
                'patch_indices': [g['index'] for g in group],
                'patch_count': len(group),
                'avg_score': avg_score,
                'max_score': max_score,
                'text': " | ".join([g['patch']['text'] for g in group])
            })
    
    return groups


def group_nearby_patches(patches, scores, method='auto', **kwargs):
    """
    Group nearby high-scoring patches using specified method.
    
    Args:
        patches: List of patch dictionaries
        scores: List of similarity scores
        method: 'grid', 'form', or 'auto'
        **kwargs: Additional arguments for grouping methods
    
    Returns:
        List of grouped regions sorted by relevance
    """
    if method == 'grid':
        max_distance = kwargs.get('max_distance', DEFAULT_GROUP_DISTANCE)
        groups = group_nearby_patches_grid(patches, scores, max_distance)
    elif method == 'form':
        max_horizontal_gap = kwargs.get('max_horizontal_gap', DEFAULT_GROUP_HORIZONTAL_GAP)
        max_vertical_gap = kwargs.get('max_vertical_gap', DEFAULT_GROUP_VERTICAL_GAP)
        max_distance = kwargs.get('max_distance', DEFAULT_GROUP_DISTANCE)
        groups = group_nearby_patches_form(patches, scores, max_horizontal_gap, 
                                          max_vertical_gap, max_distance)
    else:  # auto
        # Try form-aware first
        max_horizontal_gap = kwargs.get('max_horizontal_gap', DEFAULT_GROUP_HORIZONTAL_GAP)
        max_vertical_gap = kwargs.get('max_vertical_gap', DEFAULT_GROUP_VERTICAL_GAP)
        max_distance = kwargs.get('max_distance', DEFAULT_GROUP_DISTANCE)
        groups = group_nearby_patches_form(patches, scores, max_horizontal_gap,
                                          max_vertical_gap, max_distance)
        
        # If we get too many small groups or no groups, try grid method
        if not groups or (len(groups) > 10 and all(g['patch_count'] == 1 for g in groups)):
            print("Form-aware grouping produced poor results, trying grid-based...")
            groups = group_nearby_patches_grid(patches, scores, max_distance)
    
    # Sort by average score (descending)
    groups.sort(key=lambda x: x['avg_score'], reverse=True)
    
    return groups


def filter_and_select_regions(groups, score_threshold=None, top_n=1):
    """
    Filter and select top regions based on score threshold.
    
    Args:
        groups: List of grouped regions
        score_threshold: Minimum average score threshold (None = auto)
        top_n: Number of top regions to return
    
    Returns:
        List of top N filtered regions
    """
    if not groups:
        return []
    
    # Auto threshold if not specified
    if score_threshold is None:
        max_score = max(g['avg_score'] for g in groups)
        score_threshold = max(DEFAULT_MIN_SCORE, max_score - 0.1)
    
    # Filter by threshold
    filtered = [g for g in groups if g['avg_score'] >= score_threshold]
    
    if not filtered:
        # If nothing passes threshold, take best one anyway
        filtered = [groups[0]]
    
    print(f"Filtered {len(filtered)}/{len(groups)} regions with avg_score >= {score_threshold:.4f}")
    
    # Return top N
    return filtered[:top_n]


def expand_bbox_for_values(bbox: Tuple[float, float, float, float], 
                          blocks: List[Dict],
                          max_rightward: int = DEFAULT_MAX_RIGHTWARD,
                          max_downward: int = DEFAULT_MAX_DOWNWARD,
                          same_row_tolerance: int = DEFAULT_SAME_ROW_TOLERANCE,
                          max_value_distance: int = DEFAULT_MAX_VALUE_DISTANCE,
                          image_size: Optional[Tuple[int, int]] = None) -> Tuple[float, float, float, float]:
    """
    Expand bounding box to include associated values (text to the right and below).
    
    Args:
        bbox: Original bounding box (x1, y1, x2, y2)
        blocks: List of text blocks with bbox information
        max_rightward: Maximum pixels to expand rightward
        max_downward: Maximum pixels to expand downward
        same_row_tolerance: Vertical tolerance for same-row detection
        max_value_distance: Maximum horizontal distance to search for values
        image_size: Optional (width, height) tuple to respect image boundaries
    
    Returns:
        Expanded bounding box (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    
    # Get image boundaries if provided
    img_width, img_height = image_size if image_size else (None, None)
    
    # Calculate label properties
    label_center_y = (y1 + y2) / 2
    label_right = x2
    label_bottom = y2
    
    # Find text to the right and below
    value_bboxes = []
    
    for block in blocks:
        block_bbox = block['bbox']
        bx1, by1, bx2, by2 = block_bbox
        block_center_y = (by1 + by2) / 2
        block_left = bx1
        block_top = by1
        
        # Check if block is to the right (same row)
        vertical_alignment = abs(block_center_y - label_center_y) < same_row_tolerance
        is_to_right = block_left > label_right
        horizontal_distance = block_left - label_right
        
        if vertical_alignment and is_to_right and horizontal_distance < max_value_distance * 1.5:
            value_bboxes.append(block_bbox)
        
        # Check if block is below
        is_below = block_top > label_bottom
        horizontal_overlap = not (bx2 < x1 or bx1 > x2)
        vertical_distance = block_top - label_bottom
        
        if is_below and horizontal_overlap and vertical_distance < max_downward * 2:
            value_bboxes.append(block_bbox)
    
    # Expand if we found values
    if value_bboxes:
        all_bboxes = [bbox] + value_bboxes
        expanded_x1 = min(b[0] for b in all_bboxes)
        expanded_y1 = min(b[1] for b in all_bboxes)
        expanded_x2 = max(b[2] for b in all_bboxes)
        expanded_y2 = max(b[3] for b in all_bboxes)
        
        # Respect image boundaries
        if img_width is not None:
            expanded_x2 = min(expanded_x2, img_width)
        if img_height is not None:
            expanded_y2 = min(expanded_y2, img_height)
        
        return (expanded_x1, expanded_y1, expanded_x2, expanded_y2)
    
    # Default expansion if no values found
    expanded_x2 = x2 + min(max_rightward, 400)
    expanded_y2 = y2 + min(max_downward, 50)
    
    if img_width is not None:
        expanded_x2 = min(expanded_x2, img_width)
    if img_height is not None:
        expanded_y2 = min(expanded_y2, img_height)
    
    return (x1, y1, expanded_x2, expanded_y2)


def crop_image_area(image_path: str, bbox: Tuple[float, float, float, float], 
                   padding: int = DEFAULT_PADDING) -> Tuple[np.ndarray, Dict]:
    """
    Crop an area from the image based on bounding box coordinates.
    
    Args:
        image_path: Path to the image file
        bbox: Bounding box (x1, y1, x2, y2)
        padding: Padding to add around the bbox (in pixels)
    
    Returns:
        Tuple of (cropped_image, metadata_dict)
    """
    # Load image
    img = Image.open(image_path)
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    
    x1, y1, x2, y2 = bbox
    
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
        'padding': padding
    }
    
    return cropped, metadata


def visualize_results(image_path: str, patches: List[Dict], scores: List[float],
                     top_regions: List[Dict], prompt: str, cropped_images: List[np.ndarray]):
    """
    Visualize detection results with blocks and cropped regions.
    
    Args:
        image_path: Path to original image
        patches: List of detected patches
        scores: Similarity scores for patches
        top_regions: Top selected regions
        prompt: Search prompt
        cropped_images: List of cropped result images
    """
    # Create figure
    n_crops = len(cropped_images)
    fig = plt.figure(figsize=(20, 10))
    
    # Original image with blocks
    ax1 = plt.subplot(1, 2, 1)
    img = Image.open(image_path)
    ax1.imshow(img)
    ax1.set_title(f'Detected Text Blocks\nPrompt: "{prompt}"', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # Color code patches by score
    max_score = max(scores) if scores else 1.0
    min_score = min(scores) if scores else 0.0
    
    # Show top scoring patches with labels
    sorted_patch_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
    for idx, (patch, score) in enumerate(zip(patches, scores)):
        x1, y1, x2, y2 = patch['coord']
        rank = sorted_patch_indices.index(idx) + 1
        
        # Color based on score
        if score >= max_score - 0.05:
            color = 'red'
            alpha = 0.8
            linewidth = 3
            show_label = True
        elif score >= max_score - 0.1:
            color = 'orange'
            alpha = 0.6
            linewidth = 2
            show_label = rank <= 10
        elif score >= max_score - 0.15:
            color = 'yellow'
            alpha = 0.4
            linewidth = 1.5
            show_label = False
        else:
            color = 'cyan'
            alpha = 0.2
            linewidth = 1
            show_label = False
        
        rect = Rectangle((x1, y1), x2-x1, y2-y1,
                        linewidth=linewidth, edgecolor=color, 
                        facecolor='none', alpha=alpha)
        ax1.add_patch(rect)
        
        # Show score label for top patches
        if show_label and rank <= 15:
            label_text = f'#{rank}: {score:.3f}'
            # Position label inside or above patch
            label_y = y1 + 5 if (y2 - y1) > 20 else y1 - 5
            ax1.text(x1 + 3, label_y, label_text,
                    fontsize=6, color=color, weight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
    
    # Highlight selected regions
    for i, region in enumerate(top_regions):
        rx1, ry1, rx2, ry2 = region['bbox']
        rect = Rectangle((rx1, ry1), rx2-rx1, ry2-ry1,
                        linewidth=4, edgecolor='lime', 
                        facecolor='none', linestyle='--', alpha=1.0)
        ax1.add_patch(rect)
        ax1.text(rx1, ry1-10, f"Region {i+1}\nAvg: {region['avg_score']:.3f} ({region['patch_count']} patches)",
                fontsize=10, color='lime', weight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
    
    # Add score legend
    legend_text = (f"Score Range: [{min_score:.3f}, {max_score:.3f}]\n"
                  f"Total patches: {len(patches)}\n"
                  f"Top 15 labeled")
    ax1.text(0.02, 0.98, legend_text,
            transform=ax1.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
    
    # Cropped results
    ax2 = plt.subplot(1, 2, 2)
    if len(cropped_images) == 1:
        ax2.imshow(cropped_images[0])
        region = top_regions[0]
        ax2.set_title(f'Cropped Result\nAvg Score: {region["avg_score"]:.3f} | Patches: {region["patch_count"]}',
                     fontsize=12, fontweight='bold')
    else:
        # Show multiple crops in grid
        cols = min(2, len(cropped_images))
        rows = (len(cropped_images) + cols - 1) // cols
        
        # Create composite
        max_h = max(img.shape[0] for img in cropped_images)
        max_w = max(img.shape[1] for img in cropped_images)
        composite = np.ones((rows * max_h, cols * max_w, 3), dtype=np.uint8) * 255
        
        for idx, crop_img in enumerate(cropped_images):
            row = idx // cols
            col = idx % cols
            h, w = crop_img.shape[:2]
            y_start = row * max_h
            x_start = col * max_w
            composite[y_start:y_start+h, x_start:x_start+w] = crop_img
        
        ax2.imshow(composite)
        ax2.set_title(f'Top {len(cropped_images)} Cropped Results', 
                     fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()


def process_image_hybrid(image_path: str, prompt: str,
                        score_threshold: Optional[float] = None,
                        max_matches: int = DEFAULT_MAX_MATCHES,
                        grouping_method: str = 'auto',
                        top_n: int = 1,
                        expand_bbox: bool = True,
                        padding: int = DEFAULT_PADDING,
                        show_display: bool = True,
                        save_regions: bool = True,
                        output_dir: str = "output/hybrid",
                        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
                        **grouping_kwargs) -> Dict:
    """
    Main hybrid processing function.
    
    Args:
        image_path: Path to input image
        prompt: Text prompt to search for
        score_threshold: Minimum similarity score threshold
        max_matches: Maximum number of patches to consider
        grouping_method: 'grid', 'form', or 'auto'
        top_n: Number of top regions to return
        expand_bbox: Whether to expand bboxes for values
        padding: Padding around crops
        show_display: Whether to show visualization
        save_regions: Whether to save cropped regions
        output_dir: Directory to save results
        model_name: Qwen-VL model name
        **grouping_kwargs: Additional grouping parameters
    
    Returns:
        Dictionary with results
    """
    print(f"\n{'='*60}")
    print("HYBRID DOCTR + QWEN-VL DOCUMENT CROPPING")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    # Step 1: Extract text blocks with DocTR
    print("Step 1: Extracting text blocks with DocTR...")
    ocr_start = time.time()
    ocr_result = extract_text_blocks_with_bbox(image_path)
    patches = ocr_result['patches']
    blocks = ocr_result['blocks']
    image_size = ocr_result['image_size']
    ocr_time = time.time() - ocr_start
    print(f"OCR completed in {ocr_time:.2f}s\n")
    
    if not patches:
        print("No text blocks detected!")
        return {'regions': [], 'patches': [], 'scores': []}
    
    # Step 2: Compute similarity scores with Qwen-VL
    print("Step 2: Computing similarity scores with Qwen-VL...")
    qwen_start = time.time()
    model, processor, device = initialize_qwen(model_name)
    scores, patch_embeds = compute_similarity_scores(patches, prompt, model, processor, device)
    qwen_time = time.time() - qwen_start
    print(f"Similarity computation completed in {qwen_time:.2f}s\n")
    
    # Step 3: Find top matches
    print("Step 3: Identifying top matches...")
    max_score = max(scores)
    
    # Get indices of top matches
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_indices = sorted_indices[:min(max_matches, len(sorted_indices))]
    
    # Filter by threshold
    if score_threshold is None:
        threshold = max(DEFAULT_MIN_SCORE, max_score - 0.1)
    else:
        threshold = score_threshold
    
    top_indices = [i for i in top_indices if scores[i] >= threshold]
    
    print(f"Found {len(top_indices)} patches with score >= {threshold:.4f}")
    print(f"Top 5 scores: {[f'{scores[i]:.4f}' for i in top_indices[:5]]}")
    
    # Show details of top patches
    if len(top_indices) > 0:
        print(f"\nTop 10 patches with scores:")
        for rank, idx in enumerate(top_indices[:10], 1):
            patch_text = patches[idx]['text'][:50] + "..." if len(patches[idx]['text']) > 50 else patches[idx]['text']
            print(f"  #{rank}: Score {scores[idx]:.4f} - '{patch_text}'")
    
    if not top_indices:
        print("No patches meet the threshold!")
        return {'regions': [], 'patches': patches, 'scores': scores}
    
    # Step 4: Group nearby patches
    print(f"Step 4: Grouping patches (method: {grouping_method})...")
    top_patches = [patches[i] for i in top_indices]
    top_scores = [scores[i] for i in top_indices]
    
    groups = group_nearby_patches(top_patches, top_scores, method=grouping_method, 
                                 **grouping_kwargs)
    print(f"Created {len(groups)} groups")
    
    # Show group details
    if len(groups) > 0:
        print(f"\nGroup details:")
        for i, group in enumerate(groups[:5], 1):
            print(f"  Group {i}: {group['patch_count']} patches, "
                  f"avg score {group['avg_score']:.4f}, "
                  f"bbox {group['bbox']}")
    print()
    
    # Step 5: Filter and select top regions
    print("Step 5: Selecting top regions...")
    top_regions = filter_and_select_regions(groups, score_threshold=threshold, top_n=top_n)
    print(f"Selected {len(top_regions)} region(s)\n")
    
    # Step 6: Expand bboxes and crop
    print("Step 6: Cropping regions...")
    cropped_images = []
    final_regions = []
    
    for i, region in enumerate(top_regions):
        bbox = region['bbox']
        
        # Optionally expand for values
        if expand_bbox:
            expanded_bbox = expand_bbox_for_values(bbox, blocks, image_size=image_size)
            print(f"Region {i+1}: Expanded from {bbox} to {expanded_bbox}")
        else:
            expanded_bbox = bbox
        
        # Crop
        cropped, metadata = crop_image_area(image_path, expanded_bbox, padding=padding)
        cropped_images.append(cropped)
        
        # Save if requested
        if save_regions:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"region_{i+1}_score_{region['avg_score']:.4f}.png")
            Image.fromarray(cropped).save(output_path)
            print(f"Saved to: {output_path}")
        
        final_regions.append({
            **region,
            'expanded_bbox': expanded_bbox,
            'cropped_bbox': metadata['cropped_bbox'],
            'cropped_image': cropped
        })
    
    total_time = time.time() - start_time
    print(f"\nTotal processing time: {total_time:.2f}s")
    print(f"  - OCR: {ocr_time:.2f}s")
    print(f"  - Similarity: {qwen_time:.2f}s")
    print(f"  - Other: {total_time - ocr_time - qwen_time:.2f}s")
    
    # Step 7: Visualize if requested
    if show_display:
        visualize_results(image_path, patches, scores, top_regions, prompt, cropped_images)
    
    return {
        'regions': final_regions,
        'patches': patches,
        'scores': scores,
        'blocks': blocks,
        'timing': {
            'ocr': ocr_time,
            'similarity': qwen_time,
            'total': total_time
        }
    }


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Hybrid Document Cropping using DocTR OCR + Qwen-VL Embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python doctr_embedding_crop.py input/test.png "residential status"
  
  # With custom threshold and grouping
  python doctr_embedding_crop.py input/test.png "VIN" --threshold 0.3 --grouping-method form
  
  # Return top 3 regions
  python doctr_embedding_crop.py input/test.png "signature" --top-n 3
  
  # Without bbox expansion
  python doctr_embedding_crop.py input/test.png "prompt" --no-expand-bbox
        """
    )
    
    # Core arguments
    parser.add_argument('image', type=str, help='Path to input image')
    parser.add_argument('prompt', type=str, help='Text prompt to search for in the image')
    
    # From grid_crop.py
    parser.add_argument('--threshold', type=float, default=None,
                       help='Score threshold for filtering (default: auto)')
    parser.add_argument('--max-matches', type=int, default=DEFAULT_MAX_MATCHES,
                       help=f'Maximum number of patches to consider (default: {DEFAULT_MAX_MATCHES})')
    parser.add_argument('--model', type=str, default='Qwen/Qwen2-VL-2B-Instruct',
                       help='Qwen-VL model to use (default: Qwen/Qwen2-VL-2B-Instruct)')
    parser.add_argument('--no-display', action='store_true',
                       help='Skip visualization display')
    
    # From doctr_crop.py
    parser.add_argument('--padding', '-p', type=int, default=DEFAULT_PADDING,
                       help=f'Padding around cropped area (pixels, default: {DEFAULT_PADDING})')
    parser.add_argument('--group-distance', type=float, default=DEFAULT_GROUP_DISTANCE,
                       help=f'Maximum distance for grouping patches (pixels, default: {DEFAULT_GROUP_DISTANCE})')
    parser.add_argument('--group-horizontal-gap', type=float, default=DEFAULT_GROUP_HORIZONTAL_GAP,
                       help=f'Maximum horizontal gap for items in same row (pixels, default: {DEFAULT_GROUP_HORIZONTAL_GAP})')
    parser.add_argument('--group-vertical-gap', type=float, default=DEFAULT_GROUP_VERTICAL_GAP,
                       help=f'Maximum vertical gap for items in same column (pixels, default: {DEFAULT_GROUP_VERTICAL_GAP})')
    
    # New hybrid arguments
    parser.add_argument('--grouping-method', type=str, default='auto',
                       choices=['grid', 'form', 'auto'],
                       help='Grouping method: grid (distance-based), form (alignment-aware), or auto (default: auto)')
    parser.add_argument('--top-n', type=int, default=1,
                       help='Return top N regions (default: 1)')
    parser.add_argument('--no-expand-bbox', action='store_true',
                       help='Disable bbox expansion for values')
    parser.add_argument('--output', '-o', type=str, default='output/hybrid',
                       help='Output directory for cropped regions (default: output/hybrid)')
    parser.add_argument('--no-save', action='store_true',
                       help='Skip saving cropped regions')
    
    return parser.parse_args()


def main():
    """Main CLI entry point."""
    args = parse_arguments()
    
    # Validate inputs
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)
    
    # Process image
    try:
        results = process_image_hybrid(
            image_path=args.image,
            prompt=args.prompt,
            score_threshold=args.threshold,
            max_matches=args.max_matches,
            grouping_method=args.grouping_method,
            top_n=args.top_n,
            expand_bbox=not args.no_expand_bbox,
            padding=args.padding,
            show_display=not args.no_display,
            save_regions=not args.no_save,
            output_dir=args.output,
            model_name=args.model,
            max_distance=args.group_distance,
            max_horizontal_gap=args.group_horizontal_gap,
            max_vertical_gap=args.group_vertical_gap
        )
        
        print(f"\n{'='*60}")
        print("RESULTS SUMMARY")
        print(f"{'='*60}")
        print(f"Prompt: '{args.prompt}'")
        print(f"Detected blocks: {len(results['patches'])}")
        print(f"Selected regions: {len(results['regions'])}")
        for i, region in enumerate(results['regions'], 1):
            print(f"  Region {i}: Avg score {region['avg_score']:.4f}, "
                  f"{region['patch_count']} patches, bbox: {region['bbox']}")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

