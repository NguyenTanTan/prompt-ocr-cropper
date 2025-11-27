#!/usr/bin/env python3
"""
Grid-based Image Cropping using CLIP
Crops image regions based on text prompt similarity using CLIP vision-text model.
"""

import argparse
import os
import sys
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import math


# Global CLIP model cache
_clip_cache = {}


def initialize_clip(model_name="openai/clip-vit-base-patch32"):
    """Initialize CLIP model (cached per model name)."""
    global _clip_cache
    if model_name not in _clip_cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CLIP model: {model_name} on {device}...")
        
        model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
        
        _clip_cache[model_name] = (model, processor, device)
        print("CLIP model loaded successfully!")
    return _clip_cache[model_name]


def split_into_patches(img, min_patch_size=50, max_patch_size=None):
    """
    Split image into patches with patch_size = min(width, height) / 6.
    
    Args:
        img: PIL Image or numpy array
        min_patch_size: Minimum patch size in pixels (default: 50)
        max_patch_size: Maximum patch size in pixels (default: None, no limit)
    
    Returns:
        patches: List of patch dictionaries with 'coord' and 'image' keys
        patch_size: The calculated patch size used
    """
    patches = []
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    
    # Calculate patch size = min(width, height) / 6
    smaller_dim = min(h, w)
    patch_size = smaller_dim // 6
    
    # Apply constraints
    patch_size = max(min_patch_size, patch_size)
    if max_patch_size is not None:
        patch_size = min(max_patch_size, patch_size)
    
    print(f"Image size: {w}×{h}px | Patch size (min(w,h)/6): {patch_size}px")
    print(f"Expected patches: ~{w//patch_size}×{h//patch_size} = ~{(w//patch_size)*(h//patch_size)} total")
    
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            # Handle edge cases where patch might exceed image bounds
            patch_h = min(patch_size, h - y)
            patch_w = min(patch_size, w - x)
            
            patch = img_array[y:y+patch_h, x:x+patch_w]
            patches.append({"coord": (x, y, x+patch_w, y+patch_h),
                            "image": patch})
    
    print(f"Actual patches created: {len(patches)}")
    return patches, patch_size

    
def compute_similarity_scores(patches, prompt, model, processor, device, batch_size=16):
    """
    Compute CLIP similarity scores for all patches using vision-text alignment.
    
    Args:
        patches: List of patch dictionaries
        prompt: Text prompt to match against
        model: CLIP model
        processor: CLIP processor
        device: Device to run on
        batch_size: Number of patches to process at once
    
    Returns:
        scores: List of similarity scores (normalized 0-1)
    """
    print(f"Computing CLIP similarity scores for prompt: '{prompt}'...")
    print(f"Processing {len(patches)} patches in batches of {batch_size}...")
    
    scores = []
    
    # Process patches in batches for efficiency
    for batch_start in range(0, len(patches), batch_size):
        batch_end = min(batch_start + batch_size, len(patches))
        batch_patches = patches[batch_start:batch_end]
        
        if (batch_end) % 50 == 0 or batch_end == len(patches):
            print(f"  Processed {batch_end}/{len(patches)} patches...")
        
        # Convert patches to PIL images
        batch_images = [Image.fromarray(patch["image"]).convert("RGB") 
                       for patch in batch_patches]
        
        try:
            # Process batch with CLIP
            inputs = processor(
                text=[prompt] * len(batch_images),
                images=batch_images,
                return_tensors="pt",
                padding=True
            ).to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                # Get similarity scores (logits_per_image)
                # Each image gets a similarity score with the text prompt
                batch_scores = outputs.logits_per_image[:, 0].cpu().numpy()
                scores.extend(batch_scores.tolist())
        
        except Exception as e:
            print(f"Warning: Error processing batch {batch_start}-{batch_end}: {e}")
            # Use zero scores as fallback
            scores.extend([0.0] * len(batch_images))
    
    print(f"Computed {len(scores)} similarity scores")
    print(f"Score range: {min(scores):.4f} to {max(scores):.4f}")
    return scores


def find_top_matches(patches, scores, score_threshold=None, max_matches=20):
    """
    Find patches with scores nearly matching the best score.
    
    Args:
        patches: List of patch dictionaries
        scores: List of similarity scores
        score_threshold: Minimum score threshold (default: max_score - 0.1)
        max_matches: Maximum number of matches to return
    
    Returns:
        top_matches: List of match dictionaries
        max_score: Maximum score found
        score_threshold: Threshold used
    """
    max_score = max(scores)
    if score_threshold is None:
        score_threshold = max_score - 0.1
    
    # Get indices sorted by score (descending)
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
    # Get patches nearly matching rank 1
    top_matches = []
    for idx in sorted_indices:
        score_diff = max_score - scores[idx]
        if scores[idx] >= score_threshold and len(top_matches) < max_matches:
            top_matches.append({
                'idx': idx,
                'score': scores[idx],
                'score_diff': score_diff,
                'coord': patches[idx]["coord"]
            })
        elif scores[idx] < score_threshold:
            break
    
    return top_matches, max_score, score_threshold


def group_nearby_patches(top_matches, patch_size, distance_threshold=None, 
                         score_threshold=None, use_similarity=True):
    """
    Group patches that are spatially close together with similar scores.
    
    Args:
        top_matches: List of match dictionaries with 'coord', 'score', and 'idx'
        patch_size: Size of patches
        distance_threshold: Maximum distance between patches to group (default: 2 * patch_size)
        score_threshold: Maximum score difference to group (default: 5% of max score range)
        use_similarity: Whether to consider similarity scores when grouping (default: True)
    
    Returns:
        groups: List of groups, each containing indices of patches in that group
    """
    if distance_threshold is None:
        # Use 2x patch size as default threshold
        distance_threshold = patch_size * 2
    
    if score_threshold is None and use_similarity:
        # Use 5% of score range as default threshold for similarity
        if len(top_matches) > 1:
            scores = [m['score'] for m in top_matches]
            score_range = max(scores) - min(scores)
            score_threshold = max(0.05 * score_range, 1.0)  # At least 1.0 score difference
        else:
            score_threshold = float('inf')  # Single match, ignore score threshold
    
    groups = []
    used = set()
    
    for i, match in enumerate(top_matches):
        if i in used:
            continue
        
        # Start a new group
        group = [i]
        used.add(i)
        x1_i, y1_i, x2_i, y2_i = match['coord']
        center_i = ((x1_i + x2_i) / 2, (y1_i + y2_i) / 2)
        score_i = match['score']
        
        # Find nearby patches with similar scores
        for j, other_match in enumerate(top_matches):
            if j in used or j == i:
                continue
            
            x1_j, y1_j, x2_j, y2_j = other_match['coord']
            center_j = ((x1_j + x2_j) / 2, (y1_j + y2_j) / 2)
            score_j = other_match['score']
            
            # Calculate spatial distance between centers
            spatial_distance = ((center_i[0] - center_j[0])**2 + (center_i[1] - center_j[1])**2)**0.5
            
            # Check spatial proximity
            is_spatially_close = spatial_distance <= distance_threshold
            
            # Check score similarity if enabled
            if use_similarity:
                score_diff = abs(score_i - score_j)
                is_score_similar = score_diff <= score_threshold
                should_group = is_spatially_close and is_score_similar
            else:
                should_group = is_spatially_close
            
            if should_group:
                group.append(j)
                used.add(j)
        
        groups.append(group)
    
    return groups


def create_region_from_group(group, top_matches):
    """
    Create a bounding box region from a group of patches.
    
    Args:
        group: List of indices into top_matches
        top_matches: List of match dictionaries
    
    Returns:
        region: Dictionary with 'bbox', 'patches', 'avg_score', 'patch_count'
    """
    if not group:
        return None
    
    # Get all coordinates
    all_coords = [top_matches[i]['coord'] for i in group]
    
    # Find bounding box
    min_x = min(coord[0] for coord in all_coords)
    min_y = min(coord[1] for coord in all_coords)
    max_x = max(coord[2] for coord in all_coords)
    max_y = max(coord[3] for coord in all_coords)
    
    # Calculate average score
    avg_score = sum(top_matches[i]['score'] for i in group) / len(group)
    
    return {
        'bbox': (min_x, min_y, max_x, max_y),
        'patches': group,
        'patch_count': len(group),
        'avg_score': avg_score,
        'max_score': max(top_matches[i]['score'] for i in group)
    }


def filter_regions_by_score(regions, top_matches, max_score):
    """
    Filter regions to keep only those with good average scores.
    
    Args:
        regions: List of region dictionaries
        top_matches: List of match dictionaries
        max_score: Maximum score found
    
    Returns:
        filtered_regions: Regions with avg_score above threshold
        avg_score_threshold: Threshold used
    """
    avg_score_all = sum(m['score'] for m in top_matches) / len(top_matches)
    avg_score_threshold = max(avg_score_all, max_score - 0.05)
    
    filtered_regions = [r for r in regions if r['avg_score'] >= avg_score_threshold]
    
    print(f"Filtered {len(filtered_regions)}/{len(regions)} regions with avg_score >= {avg_score_threshold:.4f}")
    return filtered_regions, avg_score_threshold


def display_results(original_img, patches, scores, top_matches, patch_size, 
                    prompt, max_score, score_threshold):
    """
    Display visualization of results in a 2x2 grid.
    
    Args:
        original_img: Original PIL Image
        patches: List of patch dictionaries
        scores: List of similarity scores
        top_matches: List of top match dictionaries
        patch_size: Size of patches
        prompt: Text prompt
        max_score: Maximum similarity score
        score_threshold: Score threshold used
    """
    n_patches = len(patches)
    image_array = np.array(original_img)
    img_h, img_w = image_array.shape[:2]
    
    # Calculate grid dimensions based on actual image size and patch size
    grid_cols = (img_w + patch_size - 1) // patch_size  # Number of patches horizontally
    grid_rows = (img_h + patch_size - 1) // patch_size  # Number of patches vertically
    
    best_idx = top_matches[0]['idx']
    best_patch = patches[best_idx]
    x1, y1, x2, y2 = best_patch["coord"]
    
    # Calculate grid position from image coordinates
    best_grid_col = x1 // patch_size  # Column is based on x position
    best_grid_row = y1 // patch_size  # Row is based on y position
    cropped = image_array[y1:y2, x1:x2]
    
    # Display Prompt
    print("="*60)
    print(f"PROMPT: \"{prompt}\"")
    print("="*60)
    print(f"Rank 1 Score: {max_score:.4f}")
    print(f"Found {len(top_matches)} patches nearly matching rank 1 (within {max_score - score_threshold:.4f})")
    print(f"Best match: Grid ({best_grid_row}, {best_grid_col}) | Similarity: {max_score:.4f}")
    print(f"Image coordinates: ({x1}, {y1}) to ({x2}, {y2})")
    print("="*60)
    
    # Create figure with 2x2 layout
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Original Image with Grid Position Mapping
    ax1 = plt.subplot(2, 2, 1)
    ax1.imshow(original_img)
    ax1.set_title(f'Original Image\nGrid Position Mapping', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Draw grid overlay
    for y in range(0, img_h, patch_size):
        ax1.axhline(y, color='cyan', linewidth=0.5, alpha=0.3)
    for x in range(0, img_w, patch_size):
        ax1.axvline(x, color='cyan', linewidth=0.5, alpha=0.3)
    
    # Highlight patches nearly matching rank 1
    for i, match in enumerate(top_matches):
        x1_m, y1_m, x2_m, y2_m = match['coord']
        # Calculate grid position from image coordinates
        grid_col = x1_m // patch_size
        grid_row = y1_m // patch_size
        
        # Rank 1 gets thick red border
        if match['score_diff'] == 0:
            linewidth = 5
            edgecolor = 'red'
            alpha = 1.0
            label = f'RANK 1: {match["score"]:.4f}'
        # Very close to rank 1 (diff < 0.005) gets orange
        elif match['score_diff'] < 0.005:
            linewidth = 3
            edgecolor = 'orange'
            alpha = 0.9
            label = f'#{i+1}: {match["score"]:.4f} (diff: {match["score_diff"]:.4f})'
        # Close to rank 1 (diff < 0.01) gets yellow
        elif match['score_diff'] < 0.01:
            linewidth = 2
            edgecolor = 'yellow'
            alpha = 0.8
            label = f'#{i+1}: {match["score"]:.4f} (diff: {match["score_diff"]:.4f})'
        # Others get lighter colors
        else:
            linewidth = 2
            edgecolor = 'cyan'
            alpha = 0.6
            label = f'#{i+1}: {match["score"]:.4f}'
        
        rect = Rectangle((x1_m, y1_m), x2_m-x1_m, y2_m-y1_m, 
                        linewidth=linewidth, edgecolor=edgecolor, facecolor='none', alpha=alpha)
        ax1.add_patch(rect)
        
        # Label top matches
        max_labels = 5 if match['score_diff'] < 0.01 else 3
        if i < max_labels:
            ax1.text(x1_m + (x2_m-x1_m)/2, y1_m - 5, 
                    label.split('(')[0].strip(),
                    ha='center', va='bottom', fontsize=7, color=edgecolor, weight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # 2. Top Cropped Results (show top 4)
    ax2 = plt.subplot(2, 2, 2)
    if len(top_matches) == 1:
        ax2.imshow(cropped)
        ax2.set_title(f'Best Match (Score: {max_score:.4f})\nPrompt: "{prompt}"', fontsize=14, fontweight='bold')
    else:
        # Show grid of top matches
        n_show = min(4, len(top_matches))
        cols = 2
        rows = (n_show + 1) // 2
        
        patch_h, patch_w = cropped.shape[:2]
        composite = np.ones((rows * patch_h, cols * patch_w, 3), dtype=np.uint8) * 255
        
        for i in range(n_show):
            match = top_matches[i]
            x1_m, y1_m, x2_m, y2_m = match['coord']
            cropped_match = image_array[y1_m:y2_m, x1_m:x2_m]
            
            # Handle different image formats
            if len(cropped_match.shape) == 2:
                cropped_match = np.stack([cropped_match] * 3, axis=-1)
            elif cropped_match.shape[2] == 4:
                cropped_match = cropped_match[:, :, :3]
            elif cropped_match.shape[2] == 1:
                cropped_match = np.repeat(cropped_match, 3, axis=2)
            
            if cropped_match.dtype != np.uint8:
                if cropped_match.max() <= 1.0:
                    cropped_match = (cropped_match * 255).astype(np.uint8)
                else:
                    cropped_match = cropped_match.astype(np.uint8)
            
            row = i // cols
            col = i % cols
            y_start = row * patch_h
            x_start = col * patch_w
            
            # Resize if needed
            if cropped_match.shape[:2] != (patch_h, patch_w):
                cropped_match = np.array(Image.fromarray(cropped_match).resize((patch_w, patch_h)))
            
            actual_h = min(patch_h, cropped_match.shape[0])
            actual_w = min(patch_w, cropped_match.shape[1])
            composite[y_start:y_start+actual_h, x_start:x_start+actual_w] = cropped_match[:actual_h, :actual_w]
        
        ax2.imshow(composite)
        ax2.set_title(f'Top {n_show} Matches (Best: {max_score:.4f})\nPrompt: "{prompt}"', 
                      fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # 3. Similarity Scores Heatmap
    ax3 = plt.subplot(2, 2, 3)
    scores_grid = np.full((grid_rows, grid_cols), np.nan)
    for patch_idx, score in enumerate(scores):
        # Calculate grid position from patch coordinates
        x1_p, y1_p, x2_p, y2_p = patches[patch_idx]['coord']
        col = x1_p // patch_size
        row = y1_p // patch_size
        if row < grid_rows and col < grid_cols:
            scores_grid[row, col] = score
    
    im = ax3.imshow(scores_grid, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    ax3.set_title('Similarity Scores Heatmap\n(Higher = Better Match)', 
                  fontsize=14, fontweight='bold')
    ax3.set_xlabel('Column (x-axis)')
    ax3.set_ylabel('Row (y-axis)')
    plt.colorbar(im, ax=ax3, label='Cosine Similarity')
    
    # Highlight patches nearly matching rank 1 in heatmap
    for i, match in enumerate(top_matches[:8]):
        x1_m, y1_m, x2_m, y2_m = match['coord']
        match_grid_col = x1_m // patch_size
        match_grid_row = y1_m // patch_size
        
        if match['score_diff'] == 0:
            ax3.add_patch(Rectangle((match_grid_col-0.5, match_grid_row-0.5), 1, 1, 
                                    linewidth=4, edgecolor='blue', facecolor='none'))
            ax3.text(match_grid_col, match_grid_row, f'R1\n{match["score"]:.3f}', 
                     ha='center', va='center', fontsize=8, color='blue', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.95))
        elif match['score_diff'] < 0.005:
            ax3.add_patch(Rectangle((match_grid_col-0.5, match_grid_row-0.5), 1, 1, 
                                    linewidth=3, edgecolor='orange', facecolor='none', alpha=0.8))
            ax3.text(match_grid_col, match_grid_row, f'#{i+1}\n{match["score"]:.3f}', 
                     ha='center', va='center', fontsize=7, color='orange', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85))
        elif match['score_diff'] < 0.01:
            ax3.add_patch(Rectangle((match_grid_col-0.5, match_grid_row-0.5), 1, 1, 
                                    linewidth=2, edgecolor='yellow', facecolor='none', alpha=0.7))
            if i < 3:
                ax3.text(match_grid_col, match_grid_row, f'#{i+1}\n{match["score"]:.3f}', 
                         ha='center', va='center', fontsize=6, color='yellow', fontweight='bold',
                         bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
        else:
            ax3.add_patch(Rectangle((match_grid_col-0.5, match_grid_row-0.5), 1, 1, 
                                    linewidth=2, edgecolor='cyan', facecolor='none', alpha=0.5))
    
    # 4. Grid Position Mapping Table
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    ax4.set_title('Grid Position → Image Coordinates Mapping', fontsize=14, fontweight='bold', pad=20)
    
    mapping_text = f"Patches Nearly Matching Rank 1\n"
    mapping_text += f"Rank 1 Score: {max_score:.4f} | Threshold: {score_threshold:.4f}\n"
    mapping_text += "="*50 + "\n"
    for i, match in enumerate(top_matches[:10], 1):
        x1_m, y1_m, x2_m, y2_m = match['coord']
        # Calculate grid position from image coordinates
        grid_col = x1_m // patch_size
        grid_row = y1_m // patch_size
        if match['score_diff'] == 0:
            marker = " ← RANK 1"
            diff_str = "0.0000"
        else:
            marker = ""
            diff_str = f"{match['score_diff']:.4f}"
        mapping_text += f"#{i} Grid(row={grid_row:2d},col={grid_col:2d}) → ({x1_m:4d},{y1_m:4d},{x2_m:4d},{y2_m:4d})\n"
        mapping_text += f"    Score: {match['score']:.4f} | Diff from Rank 1: {diff_str}{marker}\n"
    if len(top_matches) > 10:
        mapping_text += f"\n... and {len(top_matches) - 10} more patches within threshold\n"
    
    mapping_text += "\n" + "="*50
    mapping_text += f"\nTotal patches: {n_patches} | Grid: {grid_rows}×{grid_cols}"
    mapping_text += f"\nPatch size: {patch_size}×{patch_size}px (min(w,h)/6)"
    
    ax4.text(0.1, 0.5, mapping_text, fontsize=10, family='monospace', 
             verticalalignment='center', transform=ax4.transAxes)
    
    plt.tight_layout()
    plt.show()


def display_regions(original_img, regions, output_dir, save_regions=True):
    """
    Display and save grouped regions.
    
    Args:
        original_img: Original PIL Image
        regions: List of region dictionaries
        output_dir: Directory to save cropped regions
        save_regions: Whether to save regions to disk
    """
    if not regions:
        print("No regions to display.")
        return
    
    # Create output directory
    if save_regions:
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"GROUPED REGIONS (filtered by average score)")
    print(f"{'='*60}")
    
    image_array = np.array(original_img)
    
    # Display regions
    fig, axes = plt.subplots(1, len(regions), figsize=(5*len(regions), 5))
    if len(regions) == 1:
        axes = [axes]
    
    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region['bbox']
        cropped_region = image_array[y1:y2, x1:x2]
        
        # Display
        axes[i].imshow(cropped_region)
        axes[i].set_title(f'Region {i+1}\nAvg Score: {region["avg_score"]:.4f}\n'
                          f'Patches: {region["patch_count"]}', fontweight='bold')
        axes[i].axis('off')
        
        # Save
        if save_regions:
            save_path = os.path.join(output_dir, f'region_{i+1}.png')
            Image.fromarray(cropped_region).save(save_path)
            print(f"Region {i+1}: {region['patch_count']} patches | "
                  f"Avg score: {region['avg_score']:.4f} | "
                  f"Max score: {region['max_score']:.4f} | "
                  f"Saved to: {save_path}")
    
    plt.tight_layout()
    plt.show()
    print(f"{'='*60}\n")


def process_image(image_path, prompt, score_threshold=0.1, max_matches=20, 
                  min_patch_size=50, max_patch_size=None,
                  show_display=True, save_regions=True, output_dir="output/regions",
                  model_name="openai/clip-vit-base-patch32",
                  use_similarity_grouping=True, group_score_threshold=None):
    """
    Main processing function: process image and find matching regions using CLIP.
    
    Args:
        image_path: Path to input image
        prompt: Text prompt to search for
        score_threshold: Threshold relative to max score (default: 0.1)
        max_matches: Maximum number of top matches to consider
        min_patch_size: Minimum patch size (default: 50)
        max_patch_size: Maximum patch size (default: None, no limit)
        show_display: Whether to show visualization
        save_regions: Whether to save cropped regions
        output_dir: Directory to save regions
        model_name: CLIP model name (default: openai/clip-vit-base-patch32)
        use_similarity_grouping: Whether to use similarity-aware grouping (default: True)
        group_score_threshold: Max score difference for grouping (default: auto)
    
    Returns:
        dict: Results containing patches, scores, top_matches, regions, etc.
    """
    # Initialize CLIP
    model, processor, device = initialize_clip(model_name)
    
    # Load image
    print(f"\nLoading image: {image_path}")
    img = Image.open(image_path).convert("RGB")
    original_img = img.copy()
    
    # Split into patches (patch_size = min(w,h) / 6)
    patches, patch_size = split_into_patches(img, min_patch_size, max_patch_size)
    
    # Compute similarity scores using CLIP
    scores = compute_similarity_scores(patches, prompt, model, processor, device)
    
    # Calculate threshold
    max_score_temp = max(scores)
    threshold_value = max_score_temp - score_threshold if score_threshold < 1 else score_threshold
    
    # Find top matches
    top_matches, max_score, actual_threshold = find_top_matches(
        patches, scores, 
        score_threshold=threshold_value,
        max_matches=max_matches
    )
    
    # Group nearby patches with similarity-aware grouping
    if use_similarity_grouping:
        print(f"Using similarity-aware grouping (spatial + score similarity)...")
    else:
        print(f"Using spatial-only grouping...")
    
    groups = group_nearby_patches(
        top_matches, 
        patch_size, 
        use_similarity=use_similarity_grouping,
        score_threshold=group_score_threshold
    )
    
    print(f"Created {len(groups)} groups from {len(top_matches)} top matches")
    
    # Create regions from groups
    all_regions = [create_region_from_group(g, top_matches) for g in groups]
    all_regions = [r for r in all_regions if r is not None]
    
    # Filter regions by average score
    regions, avg_threshold = filter_regions_by_score(all_regions, top_matches, max_score)
    
    # Display results
    if show_display:
        display_results(original_img, patches, scores, top_matches, 
                       patch_size, prompt, max_score, actual_threshold)
        display_regions(original_img, regions, output_dir, save_regions)
    
    return {
        'patches': patches,
        'scores': scores,
        'top_matches': top_matches,
        'regions': regions,
        'max_score': max_score,
        'patch_size': patch_size
    }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Grid-based Image Cropping using CLIP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (patch size = min(w,h)/6)
  python grid_crop.py input/test.png "residential status"
  
  # With custom threshold and output directory
  python grid_crop.py input/test.png "vehicle identification number" --threshold 0.05 --output output/cropped
  
  # Without display (for batch processing)
  python grid_crop.py input/test.png "prompt" --no-display
  
  # Use different CLIP model
  python grid_crop.py input/test.png "prompt" --model openai/clip-vit-large-patch14
        """
    )
    
    parser.add_argument('image', type=str,
                       help='Path to input image')
    parser.add_argument('prompt', type=str,
                       help='Text prompt to search for in the image')
    parser.add_argument('--threshold', type=float, default=0.1,
                       help='Score threshold relative to max score (default: 0.1)')
    parser.add_argument('--max-matches', type=int, default=20,
                       help='Maximum number of top matches to consider (default: 20)')
    parser.add_argument('--min-patch-size', type=int, default=50,
                       help='Minimum patch size in pixels (default: 50)')
    parser.add_argument('--max-patch-size', type=int, default=None,
                       help='Maximum patch size in pixels (default: None, no limit)')
    parser.add_argument('--output', type=str, default='output/regions',
                       help='Output directory for cropped regions (default: output/regions)')
    parser.add_argument('--no-display', action='store_true',
                       help='Skip visualization display')
    parser.add_argument('--no-save', action='store_true',
                       help='Skip saving cropped regions')
    parser.add_argument('--model', type=str, default='openai/clip-vit-base-patch32',
                       help='CLIP model to use (default: openai/clip-vit-base-patch32)')
    parser.add_argument('--no-similarity-grouping', action='store_true',
                       help='Disable similarity-aware grouping (only use spatial proximity)')
    parser.add_argument('--group-score-threshold', type=float, default=None,
                       help='Max score difference for grouping patches (default: auto, 5%% of score range)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)
    
    # Process image
    try:
        results = process_image(
            image_path=args.image,
            prompt=args.prompt,
            score_threshold=args.threshold,
            max_matches=args.max_matches,
            min_patch_size=args.min_patch_size,
            max_patch_size=args.max_patch_size,
            show_display=not args.no_display,
            save_regions=not args.no_save,
            output_dir=args.output,
            model_name=args.model,
            use_similarity_grouping=not args.no_similarity_grouping,
            group_score_threshold=args.group_score_threshold
        )
        
        print(f"\n✓ Processing complete!")
        print(f"  - Found {len(results['top_matches'])} top matches")
        print(f"  - Created {len(results['regions'])} regions")
        print(f"  - Best score: {results['max_score']:.4f}")
        
    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
