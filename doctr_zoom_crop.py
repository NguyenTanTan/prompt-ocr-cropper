"""
Document cropping with zoom-based OCR enhancement.
First finds matching areas like doctr_crop.py, then zooms into those areas
to extract text with higher accuracy.
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import time

try:
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor
except ImportError:
    print("Installing doctr...")
    import subprocess
    subprocess.check_call(["pip", "install", "python-doctr[torch]"])
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor

# Import functions from doctr_crop
from doctr_crop import (
    extract_text_with_coordinates,
    find_matching_areas,
    group_nearby_matches,
    crop_image_area,
    expand_bbox_for_values,
    calculate_group_relevance
)


def crop_and_zoom_area(image_path: str, bbox: Tuple[float, float, float, float], 
                       padding: int = 20, zoom_factor: float = 2.0) -> Tuple[np.ndarray, Dict]:
    """
    Crop an area from the image and zoom it for better OCR.
    
    Args:
        image_path: Path to the image file
        bbox: Bounding box (x1, y1, x2, y2)
        padding: Padding to add around the bbox (in pixels)
        zoom_factor: Factor to scale up the cropped area (default: 2.0 = 200%)
    
    Returns:
        Tuple of (zoomed_cropped_image, metadata_dict)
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
    cropped_img = Image.fromarray(cropped)
    
    # Zoom the cropped area
    original_size = cropped_img.size
    new_size = (int(original_size[0] * zoom_factor), int(original_size[1] * zoom_factor))
    zoomed_img = cropped_img.resize(new_size, Image.Resampling.LANCZOS)
    zoomed_array = np.array(zoomed_img)
    
    metadata = {
        'original_bbox': bbox,
        'cropped_bbox': (x1, y1, x2, y2),
        'padding': padding,
        'zoom_factor': zoom_factor,
        'original_size': original_size,
        'zoomed_size': new_size
    }
    
    return zoomed_array, metadata


def extract_text_from_zoomed_area(zoomed_image: np.ndarray, model=None) -> Dict:
    """
    Extract text from a zoomed image array.
    
    Args:
        zoomed_image: Zoomed image array
        model: Optional pre-loaded doctr model
    
    Returns:
        Dictionary with OCR results
    """
    if model is None:
        print("Loading doctr OCR model...")
        model = ocr_predictor(pretrained=True)
        print("Model loaded!")
    
    # Convert numpy array to PIL Image
    pil_img = Image.fromarray(zoomed_image)
    
    # Save temporarily to process with doctr
    import tempfile
    import os
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        pil_img.save(tmp_path)
    
    try:
        # Perform OCR on zoomed image
        doc = DocumentFile.from_images(tmp_path)
        result = model(doc)
        
        # Extract text
        words = []
        full_text_parts = []
        
        # Get zoomed image dimensions
        img_height, img_width = zoomed_image.shape[:2]
        
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    line_text = ""
                    for word in line.words:
                        word_text = word.value
                        word_geometry = word.geometry
                        
                        # Get word bounding box coordinates
                        coords = word_geometry
                        if isinstance(coords, (list, tuple)) and len(coords) > 0:
                            if isinstance(coords[0], (list, tuple)) or (hasattr(coords[0], '__iter__') and not isinstance(coords[0], str)):
                                # Polygon format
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
                                    # Check if normalized
                                    max_x, max_y = max(xs), max(ys)
                                    if max_x <= 1.0 and max_y <= 1.0:
                                        bbox = (min(xs) * img_width, min(ys) * img_height, 
                                               max(xs) * img_width, max(ys) * img_height)
                                    else:
                                        bbox = (min(xs), min(ys), max(xs), max(ys))
                                else:
                                    continue
                            else:
                                # Bbox format
                                coords_list = [float(c) for c in coords]
                                if len(coords_list) == 4:
                                    if max(coords_list) <= 1.0:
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
                    
                    full_text_parts.append(line_text.strip())
        
        full_text = "\n".join(full_text_parts)
        
        return {
            'words': words,
            'full_text': full_text,
            'image_size': (img_width, img_height),
            'model': model
        }
    
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def compare_ocr_results(original_text: str, zoomed_text: str) -> Dict:
    """
    Compare OCR results from original and zoomed images.
    
    Args:
        original_text: Text extracted from original image
        zoomed_text: Text extracted from zoomed image
    
    Returns:
        Dictionary with comparison metrics
    """
    orig_words = original_text.split()
    zoom_words = zoomed_text.split()
    
    orig_chars = len(original_text)
    zoom_chars = len(zoomed_text)
    
    orig_word_count = len(orig_words)
    zoom_word_count = len(zoom_words)
    
    # Calculate difference
    word_diff = zoom_word_count - orig_word_count
    char_diff = zoom_chars - orig_chars
    
    # Calculate improvement percentage
    if orig_word_count > 0:
        word_improvement = (word_diff / orig_word_count) * 100
    else:
        word_improvement = 0
    
    if orig_chars > 0:
        char_improvement = (char_diff / orig_chars) * 100
    else:
        char_improvement = 0
    
    return {
        'original_words': orig_word_count,
        'zoomed_words': zoom_word_count,
        'word_difference': word_diff,
        'word_improvement_pct': word_improvement,
        'original_chars': orig_chars,
        'zoomed_chars': zoom_chars,
        'char_difference': char_diff,
        'char_improvement_pct': char_improvement
    }


def visualize_comparison(image_path: str, match: Dict, 
                        original_cropped: np.ndarray, zoomed_cropped: np.ndarray,
                        original_text: str, zoomed_text: str,
                        metadata: Dict, comparison: Dict, 
                        args, timing_info: Dict):
    """
    Visualize comparison between original and zoomed OCR results.
    
    Args:
        image_path: Path to original image
        match: Match information
        original_cropped: Original cropped area
        zoomed_cropped: Zoomed cropped area
        original_text: Text from original crop
        zoomed_text: Text from zoomed crop
        metadata: Metadata dict
        comparison: Comparison metrics
        args: Command line arguments
        timing_info: Timing information
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Original image with bbox
    original_img = Image.open(image_path)
    axes[0, 0].imshow(original_img)
    title = f"Original Image\nSearch: '{args.prompt[:40]}{'...' if len(args.prompt) > 40 else ''}'"
    axes[0, 0].set_title(title, fontsize=12, pad=10)
    
    from matplotlib.patches import Rectangle
    
    # Draw expanded bbox
    expanded_bbox = metadata['expanded_bbox']
    ex1, ey1, ex2, ey2 = expanded_bbox
    expanded_rect = Rectangle((ex1, ey1), ex2-ex1, ey2-ey1, linewidth=3, 
                             edgecolor='green', facecolor='none', 
                             label='Crop area', linestyle='-', alpha=0.8)
    axes[0, 0].add_patch(expanded_rect)
    
    # Draw original match bbox
    original_bbox = metadata.get('original_match_bbox', match['bbox'])
    x1, y1, x2, y2 = original_bbox
    original_rect = Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, 
                             edgecolor='red', facecolor='none', 
                             label='Label match', linestyle='--', alpha=0.7)
    axes[0, 0].add_patch(original_rect)
    axes[0, 0].legend(loc='upper right')
    axes[0, 0].axis('off')
    
    # Original cropped (1x)
    axes[0, 1].imshow(original_cropped)
    orig_title = f"Original Crop (1x)\nSize: {original_cropped.shape[1]}x{original_cropped.shape[0]}"
    orig_title += f"\nWords: {comparison['original_words']}, Chars: {comparison['original_chars']}"
    axes[0, 1].set_title(orig_title, fontsize=10, pad=10)
    axes[0, 1].axis('off')
    
    # Zoomed cropped
    axes[1, 0].imshow(zoomed_cropped)
    zoom_title = f"Zoomed Crop ({metadata['zoom_factor']}x)\nSize: {zoomed_cropped.shape[1]}x{zoomed_cropped.shape[0]}"
    zoom_title += f"\nWords: {comparison['zoomed_words']} ({comparison['word_difference']:+d}, {comparison['word_improvement_pct']:+.1f}%)"
    zoom_title += f"\nChars: {comparison['zoomed_chars']} ({comparison['char_difference']:+d}, {comparison['char_improvement_pct']:+.1f}%)"
    axes[1, 0].set_title(zoom_title, fontsize=10, pad=10)
    axes[1, 0].axis('off')
    
    # Text comparison
    axes[1, 1].axis('off')
    comparison_text = "=== TEXT COMPARISON ===\n\n"
    comparison_text += "ORIGINAL (1x):\n"
    comparison_text += "-" * 50 + "\n"
    comparison_text += original_text[:300] + ("..." if len(original_text) > 300 else "") + "\n\n"
    comparison_text += "ZOOMED ({}x):\n".format(metadata['zoom_factor'])
    comparison_text += "-" * 50 + "\n"
    comparison_text += zoomed_text[:300] + ("..." if len(zoomed_text) > 300 else "") + "\n\n"
    comparison_text += "=" * 50 + "\n"
    comparison_text += f"Improvement: {comparison['word_difference']:+d} words ({comparison['word_improvement_pct']:+.1f}%)\n"
    comparison_text += f"Char diff: {comparison['char_difference']:+d} chars ({comparison['char_improvement_pct']:+.1f}%)\n"
    comparison_text += "=" * 50 + "\n"
    comparison_text += f"Total processing time: {timing_info['total_time']:.2f}s\n"
    comparison_text += f"  - Match finding: {timing_info['match_time']:.2f}s\n"
    comparison_text += f"  - Original OCR: {timing_info['original_ocr_time']:.2f}s\n"
    comparison_text += f"  - Zoomed OCR: {timing_info['zoomed_ocr_time']:.2f}s\n"
    
    axes[1, 1].text(0.05, 0.95, comparison_text, 
                   transform=axes[1, 1].transAxes,
                   fontsize=9, verticalalignment='top',
                   fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()


def process_image_with_zoom(image_path: str, prompt: str, args) -> Dict:
    """
    Main processing function that finds areas and extracts text with zoom.
    
    Args:
        image_path: Path to image file
        prompt: Search prompt
        args: Command line arguments
    
    Returns:
        Dictionary with all results
    """
    results = {}
    timing = {}
    
    # STEP 1: Extract text from original image to find matching areas
    print(f"\n{'='*60}")
    print("STEP 1: EXTRACTING TEXT FROM ORIGINAL IMAGE")
    print(f"{'='*60}")
    print(f"Processing: {image_path}")
    
    ocr_start = time.time()
    ocr_result = extract_text_with_coordinates(image_path)
    timing['initial_ocr_time'] = time.time() - ocr_start
    
    print(f"Extracted {len(ocr_result['words'])} words")
    print(f"OCR time: {timing['initial_ocr_time']:.2f}s")
    
    results['ocr_result'] = ocr_result
    
    # STEP 2: Find matching areas
    print(f"\n{'='*60}")
    print("STEP 2: FINDING MATCHING AREAS")
    print(f"{'='*60}")
    print(f"Searching for: '{prompt}'")
    
    is_multi_term = ',' in prompt
    if is_multi_term:
        print("(Multi-term search: will group nearby matches)")
    
    match_start = time.time()
    matches = find_matching_areas(ocr_result, prompt, args.match_mode, multi_term=is_multi_term)
    timing['match_time'] = time.time() - match_start
    
    if not matches:
        print(f"\nNo matches found for '{prompt}'")
        return None
    
    # Calculate relevance for sorting
    for match in matches:
        if 'relevance' not in match or match.get('relevance', 0) == 0:
            match['relevance'] = calculate_group_relevance(match) if 'matches' in match else match.get('score', 0)
    
    matches.sort(key=lambda x: (x.get('relevance', x.get('score', 0)), x.get('score', 0)), reverse=True)
    
    print(f"Found {len(matches)} match(es)")
    print(f"Match time: {timing['match_time']:.2f}s")
    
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
        else:
            print(f"  {i}. [{match_type}] Score: {score} - '{m['text']}'")
    
    # Use best match
    match = matches[0]
    match_count = match.get('match_count', 1)
    if match_count > 1:
        print(f"\nUsing best grouped match: {match_count} items grouped together")
    else:
        print(f"\nUsing best match: '{match['text']}'")
    
    results['match'] = match
    results['all_matches'] = matches
    
    # STEP 3: Expand bbox for values
    print(f"\n{'='*60}")
    print("STEP 3: EXPANDING BBOX FOR VALUES")
    print(f"{'='*60}")
    
    original_bbox = match['bbox']
    image_size = ocr_result.get('image_size', (None, None))
    
    expanded_bbox = expand_bbox_for_values(
        original_bbox, ocr_result,
        max_rightward=600,
        max_downward=150,
        same_row_tolerance=40,
        max_value_distance=1200,
        image_size=image_size
    )
    
    if expanded_bbox != original_bbox:
        expansion_x = expanded_bbox[2] - original_bbox[2]
        expansion_y = expanded_bbox[3] - original_bbox[3]
        print(f"Expanded: +{expansion_x:.0f}px right, +{expansion_y:.0f}px down")
    else:
        print("No expansion needed")
    
    print(f"Final bbox: {expanded_bbox}")
    results['expanded_bbox'] = expanded_bbox
    results['original_bbox'] = original_bbox
    
    # STEP 4: Crop original area and extract text
    print(f"\n{'='*60}")
    print("STEP 4: EXTRACTING TEXT FROM ORIGINAL CROP (1x)")
    print(f"{'='*60}")
    
    original_cropped, crop_metadata = crop_image_area(image_path, expanded_bbox, padding=args.padding)
    results['original_cropped'] = original_cropped
    
    print(f"Cropped size: {original_cropped.shape[1]}x{original_cropped.shape[0]}")
    
    # Extract text from original crop
    orig_ocr_start = time.time()
    orig_crop_ocr = extract_text_from_zoomed_area(original_cropped, model=ocr_result.get('model'))
    timing['original_ocr_time'] = time.time() - orig_ocr_start
    
    original_text = orig_crop_ocr['full_text']
    print(f"Extracted text ({len(original_text)} chars, {len(original_text.split())} words):")
    print(f"OCR time: {timing['original_ocr_time']:.2f}s")
    print("-" * 60)
    print(original_text[:500] + ("..." if len(original_text) > 500 else ""))
    print("-" * 60)
    
    results['original_text'] = original_text
    results['original_ocr'] = orig_crop_ocr
    
    # STEP 5: Crop with zoom and extract text
    print(f"\n{'='*60}")
    print(f"STEP 5: EXTRACTING TEXT FROM ZOOMED CROP ({args.zoom_factor}x)")
    print(f"{'='*60}")
    
    zoom_start = time.time()
    zoomed_cropped, zoom_metadata = crop_and_zoom_area(
        image_path, expanded_bbox, 
        padding=args.padding, 
        zoom_factor=args.zoom_factor
    )
    timing['zoom_time'] = time.time() - zoom_start
    
    results['zoomed_cropped'] = zoomed_cropped
    print(f"Zoomed from {zoom_metadata['original_size']} to {zoom_metadata['zoomed_size']}")
    print(f"Zoom time: {timing['zoom_time']:.2f}s")
    
    # Extract text from zoomed crop
    zoom_ocr_start = time.time()
    zoom_crop_ocr = extract_text_from_zoomed_area(zoomed_cropped, model=ocr_result.get('model'))
    timing['zoomed_ocr_time'] = time.time() - zoom_ocr_start
    
    zoomed_text = zoom_crop_ocr['full_text']
    print(f"Extracted text ({len(zoomed_text)} chars, {len(zoomed_text.split())} words):")
    print(f"OCR time: {timing['zoomed_ocr_time']:.2f}s")
    print("-" * 60)
    print(zoomed_text[:500] + ("..." if len(zoomed_text) > 500 else ""))
    print("-" * 60)
    
    results['zoomed_text'] = zoomed_text
    results['zoomed_ocr'] = zoom_crop_ocr
    
    # STEP 6: Compare results
    print(f"\n{'='*60}")
    print("STEP 6: COMPARING RESULTS")
    print(f"{'='*60}")
    
    comparison = compare_ocr_results(original_text, zoomed_text)
    results['comparison'] = comparison
    
    print(f"Original: {comparison['original_words']} words, {comparison['original_chars']} chars")
    print(f"Zoomed:   {comparison['zoomed_words']} words, {comparison['zoomed_chars']} chars")
    print(f"Difference: {comparison['word_difference']:+d} words ({comparison['word_improvement_pct']:+.1f}%)")
    print(f"            {comparison['char_difference']:+d} chars ({comparison['char_improvement_pct']:+.1f}%)")
    
    if comparison['word_improvement_pct'] > 0:
        print("\n✓ Zooming improved text extraction!")
    elif comparison['word_improvement_pct'] < 0:
        print("\n✗ Zooming reduced text extraction (may indicate over-scaling)")
    else:
        print("\n= Zooming had no significant effect")
    
    # Store metadata
    crop_metadata['original_match_bbox'] = original_bbox
    crop_metadata['expanded_bbox'] = expanded_bbox
    crop_metadata['zoom_factor'] = args.zoom_factor
    results['metadata'] = crop_metadata
    
    # Calculate total time
    timing['total_time'] = (timing['initial_ocr_time'] + timing['match_time'] + 
                           timing['original_ocr_time'] + timing['zoom_time'] + 
                           timing['zoomed_ocr_time'])
    results['timing'] = timing
    
    return results


def parse_arguments():
    """Parse command-line arguments."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Crop document areas with zoom-enhanced OCR"
    )
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument("prompt", type=str, help="Text to search for in the document")
    parser.add_argument("--output", "-o", type=str, default=None, 
                       help="Output path for zoomed cropped image")
    parser.add_argument("--output-original", type=str, default=None,
                       help="Output path for original cropped image")
    parser.add_argument("--padding", "-p", type=int, default=30, 
                       help="Padding around the cropped area (pixels, default: 30)")
    parser.add_argument("--zoom-factor", "-z", type=float, default=2.0,
                       help="Zoom factor for crop (default: 2.0 = 200%%)")
    parser.add_argument("--match-mode", type=str, default="contains", 
                       choices=["exact", "contains"],
                       help="Text matching mode")
    parser.add_argument("--show", action="store_true", 
                       help="Display comparison visualization")
    parser.add_argument("--output-comparison", type=str, default=None,
                       help="Save comparison visualization to file")
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_arguments()
    
    print("="*60)
    print("DOCTR ZOOM CROP - Enhanced OCR with Zooming")
    print("="*60)
    
    # Process image
    results = process_image_with_zoom(args.image_path, args.prompt, args)
    
    if results is None:
        return
    
    # Print summary
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Search prompt: '{args.prompt}'")
    print(f"Match type: {results['match'].get('type', 'unknown')}")
    print(f"Relevance score: {results['match'].get('relevance', results['match'].get('score', 0)):.1f}")
    print(f"\nText Extraction:")
    print(f"  Original (1x):  {results['comparison']['original_words']} words, {results['comparison']['original_chars']} chars")
    print(f"  Zoomed ({args.zoom_factor}x): {results['comparison']['zoomed_words']} words, {results['comparison']['zoomed_chars']} chars")
    print(f"  Improvement:    {results['comparison']['word_difference']:+d} words ({results['comparison']['word_improvement_pct']:+.1f}%)")
    print(f"\nProcessing Times:")
    print(f"  Initial OCR:    {results['timing']['initial_ocr_time']:.2f}s")
    print(f"  Matching:       {results['timing']['match_time']:.2f}s")
    print(f"  Original crop:  {results['timing']['original_ocr_time']:.2f}s")
    print(f"  Zoomed crop:    {results['timing']['zoomed_ocr_time']:.2f}s")
    print(f"  Total:          {results['timing']['total_time']:.2f}s")
    print(f"{'='*60}")
    
    # Save outputs
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save zoomed cropped image
    if args.output:
        zoom_output = Path(args.output)
    else:
        clean_prompt = "".join(c for c in args.prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        clean_prompt = clean_prompt.replace(' ', '_')[:50]
        zoom_output = output_dir / f"zoomed_{clean_prompt}.png"
    
    zoom_output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(results['zoomed_cropped']).save(zoom_output)
    print(f"\nSaved zoomed crop to: {zoom_output}")
    
    # Save original cropped image
    if args.output_original:
        orig_output = Path(args.output_original)
    else:
        clean_prompt = "".join(c for c in args.prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        clean_prompt = clean_prompt.replace(' ', '_')[:50]
        orig_output = output_dir / f"original_{clean_prompt}.png"
    
    orig_output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(results['original_cropped']).save(orig_output)
    print(f"Saved original crop to: {orig_output}")
    
    # Save text files
    text_output = zoom_output.with_suffix('.txt')
    with open(text_output, 'w', encoding='utf-8') as f:
        f.write("=== ORIGINAL (1x) ===\n")
        f.write(results['original_text'])
        f.write("\n\n")
        f.write(f"=== ZOOMED ({args.zoom_factor}x) ===\n")
        f.write(results['zoomed_text'])
        f.write("\n\n")
        f.write("=== COMPARISON ===\n")
        comp = results['comparison']
        f.write(f"Original: {comp['original_words']} words, {comp['original_chars']} chars\n")
        f.write(f"Zoomed:   {comp['zoomed_words']} words, {comp['zoomed_chars']} chars\n")
        f.write(f"Difference: {comp['word_difference']:+d} words ({comp['word_improvement_pct']:+.1f}%)\n")
        f.write(f"            {comp['char_difference']:+d} chars ({comp['char_improvement_pct']:+.1f}%)\n")
    
    print(f"Saved text comparison to: {text_output}")
    
    # Display or save comparison visualization
    if args.show or args.output_comparison:
        visualize_comparison(
            args.image_path, 
            results['match'],
            results['original_cropped'],
            results['zoomed_cropped'],
            results['original_text'],
            results['zoomed_text'],
            results['metadata'],
            results['comparison'],
            args,
            results['timing']
        )
        
        if args.output_comparison:
            plt.savefig(args.output_comparison, dpi=150, bbox_inches='tight')
            print(f"Saved comparison visualization to: {args.output_comparison}")


if __name__ == "__main__":
    main()

