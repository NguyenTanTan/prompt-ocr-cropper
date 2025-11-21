"""
Document cropping using Mindee's doctr library.
Extracts text with character-level coordinates, finds areas matching a prompt,
and crops the image area.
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


def calculate_group_relevance(group: Dict) -> float:
    """
    Calculate relevance score for a group of matches.
    
    Args:
        group: Group dictionary with 'matches' list
    
    Returns:
        Relevance score (higher is better)
    """
    if not group.get('matches'):
        return group.get('score', 0)
    
    matches = group['matches']
    avg_score = sum(m.get('score', 0) for m in matches) / len(matches)
    max_score = max(m.get('score', 0) for m in matches)
    
    # Calculate how many unique search terms were matched
    # Check both 'search_term' (from multi-term search) and 'matched_prompt_word' (from single word matching)
    unique_search_terms = set()
    unique_prompt_words = set()
    
    for m in matches:
        # For multi-term searches, use the search_term tag
        if 'search_term' in m:
            unique_search_terms.add(m['search_term'])
        # For single word matches within phrases, use matched_prompt_word
        elif 'matched_prompt_word' in m:
            unique_prompt_words.add(m['matched_prompt_word'])
    
    # Count unique terms matched (prefer search_term if available)
    if unique_search_terms:
        unique_terms_matched = len(unique_search_terms)
    else:
        unique_terms_matched = len(unique_prompt_words)
    
    # Quality ratio: unique terms matched / total matches
    # Higher is better (means fewer false positives)
    match_count = group.get('match_count', len(matches))
    if match_count > 0:
        quality_ratio = unique_terms_matched / match_count if unique_terms_matched > 0 else 0
    else:
        quality_ratio = 0
    
    # Relevance calculation:
    # 1. Number of unique terms matched (most important) - 50 points per term
    # 2. Quality ratio (fewer false positives) - up to 30 points
    # 3. Average score - up to 15 points
    # 4. Max score - up to 5 points
    relevance = (unique_terms_matched * 50) + (quality_ratio * 30) + (avg_score * 0.15) + (max_score * 0.05)
    
    # Boost relevance if we matched all or most unique search terms
    if unique_terms_matched >= 2:
        relevance += 20
        # Extra boost if matched 3+ terms
        if unique_terms_matched >= 3:
            relevance += 30
        # Maximum boost if matched 4+ terms
        if unique_terms_matched >= 4:
            relevance += 40
    
    return relevance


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
    # Groups with higher average score and better match quality are better
    # For multi-term searches, prioritize groups that match more unique search terms
    for group in groups:
        group['relevance'] = calculate_group_relevance(group)
    
    # Sort groups by relevance (prefer groups that match more unique search terms)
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
            # Tag each match with which search term it came from
            for match in term_matches:
                match['search_term'] = term.lower()
            all_matches.extend(term_matches)
            term_match_counts[term] = len(term_matches)
        
        print(f"Matches per term: {term_match_counts}")
        
        # Group nearby matches together (will use default params, can be overridden in main)
        # Filter low-quality matches (score < 15) to avoid grouping noise
        if all_matches:
            # First, try with stricter grouping
            grouped = group_nearby_matches(all_matches, max_distance=250.0, 
                                         max_horizontal_gap=400.0, max_vertical_gap=60.0,
                                         min_score=15.0)  # Only group matches with score >= 15
            
            # If we have multiple groups, try to merge groups that are close together
            # and contain different search terms (to capture all terms in one region)
            if len(grouped) > 1:
                # Check if any groups should be merged (they're close and have different terms)
                merged_groups = []
                used = set()
                
                for i, group1 in enumerate(grouped):
                    if i in used:
                        continue
                    
                    current_group = group1.copy()
                    used.add(i)
                    
                    # Try to merge with other groups
                    for j, group2 in enumerate(grouped):
                        if j in used or i == j:
                            continue
                        
                        # Check if groups are close together
                        bbox1 = group1['bbox']
                        bbox2 = group2['bbox']
                        center1_x = (bbox1[0] + bbox1[2]) / 2
                        center1_y = (bbox1[1] + bbox1[3]) / 2
                        center2_x = (bbox2[0] + bbox2[2]) / 2
                        center2_y = (bbox2[1] + bbox2[3]) / 2
                        
                        distance = ((center2_x - center1_x)**2 + (center2_y - center1_y)**2)**0.5
                        
                        # If groups are within 300 pixels and have different terms, merge them
                        # Also check if they're on the same row (similar Y coordinates)
                        same_row = abs(center1_y - center2_y) < 50  # Within 50 pixels vertically
                        
                        if distance < 300 or (same_row and abs(center1_x - center2_x) < 800):
                            # Get unique terms from each group
                            terms1 = set()
                            terms2 = set()
                            for m in group1.get('matches', []):
                                if 'search_term' in m:
                                    terms1.add(m['search_term'])
                                elif 'matched_prompt_word' in m:
                                    terms1.add(m['matched_prompt_word'])
                            for m in group2.get('matches', []):
                                if 'search_term' in m:
                                    terms2.add(m['search_term'])
                                elif 'matched_prompt_word' in m:
                                    terms2.add(m['matched_prompt_word'])
                            
                            # Merge if they have different terms (or if on same row)
                            if terms1 != terms2 or same_row:
                                # Merge the groups
                                all_matches_merged = current_group.get('matches', []) + group2.get('matches', [])
                                all_bboxes = [current_group['bbox'], group2['bbox']]
                                x1 = min(b[0] for b in all_bboxes)
                                y1 = min(b[1] for b in all_bboxes)
                                x2 = max(b[2] for b in all_bboxes)
                                y2 = max(b[3] for b in all_bboxes)
                                
                                combined_text = current_group.get('text', '') + ' | ' + group2.get('text', '')
                                
                                current_group = {
                                    'type': 'grouped_merged',
                                    'text': combined_text,
                                    'bbox': (x1, y1, x2, y2),
                                    'matches': all_matches_merged,
                                    'match_count': len(all_matches_merged),
                                    'score': max(current_group.get('score', 0), group2.get('score', 0))
                                }
                                used.add(j)
                    
                    merged_groups.append(current_group)
                
                # Use merged groups if they're better, otherwise use original
                if merged_groups:
                    # Recalculate relevance for merged groups
                    for group in merged_groups:
                        group['relevance'] = calculate_group_relevance(group)
                    
                    merged_groups.sort(key=lambda x: x.get('relevance', 0), reverse=True)
                    return merged_groups
            
            return grouped
        else:
            return []
    
    # Single term search (original logic)
    prompt_words = prompt_lower.split()
    matches = []
    
    words = ocr_result['words']
    
    # First, try to find full phrase matches (highest priority)
    if len(prompt_words) > 1:
        # Try exact phrase match first (consecutive words)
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
        
        # Try to find phrase with gaps (words may not be consecutive)
        # Look for all words from the phrase within a window
        max_gap = 5  # Allow up to 5 words between phrase words
        for i in range(len(words) - len(prompt_words) + 1):
            window_size = min(len(prompt_words) + max_gap, len(words) - i)
            window_words = words[i:i+window_size]
            window_texts = [w['text'].lower() for w in window_words]
            
            # Check if all prompt words appear in the window in order
            prompt_idx = 0
            matched_indices = []
            for j, w_text in enumerate(window_texts):
                if prompt_idx < len(prompt_words) and prompt_words[prompt_idx] in w_text:
                    matched_indices.append(i + j)
                    prompt_idx += 1
            
            # If all words found in order
            if prompt_idx == len(prompt_words) and len(matched_indices) == len(prompt_words):
                matched_words = [words[idx] for idx in matched_indices]
                bboxes = [w['bbox'] for w in matched_words]
                x1 = min(b[0] for b in bboxes)
                y1 = min(b[1] for b in bboxes)
                x2 = max(b[2] for b in bboxes)
                y2 = max(b[3] for b in bboxes)
                
                # Check if this is already found as exact/consecutive match
                is_duplicate = False
                for existing in matches:
                    if existing.get('word_indices') == matched_indices:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    matches.append({
                        'type': 'phrase_gapped',
                        'text': " ".join([w['text'] for w in matched_words]),
                        'bbox': (x1, y1, x2, y2),
                        'confidence': None,
                        'score': 70,  # Good score for phrase with gaps
                        'word_indices': matched_indices
                    })
    
    # If we found phrase matches, try to group nearby single words from the phrase
    # This helps when words are found separately but should be grouped
    if len(prompt_words) > 1 and not matches:
        # Common short words to exclude (likely false positives)
        excluded_words = {'a', 'an', 'the', 'be', 'is', 'are', 'was', 'were', 'on', 'in', 'at', 
                         'to', 'for', 'of', 'and', 'or', 'but', 'if', 'it', 'as', 'by', 'so'}
        
        # Find all words that match any word in the prompt
        # Use stricter matching to avoid false positives
        word_matches = []
        for i, word in enumerate(words):
            word_text = word['text'].lower().strip()
            # Skip very short words and excluded common words
            if len(word_text) < 2 or word_text in excluded_words:
                continue
            
            for pw in prompt_words:
                pw_lower = pw.lower().strip()
                # Skip if prompt word is in excluded list (shouldn't happen but safety check)
                if pw_lower in excluded_words:
                    continue
                
                # Only match if:
                # 1. Exact match (case-insensitive) - always allow
                # 2. Word contains the prompt word AND prompt word is substantial (>= 4 chars)
                # 3. Prompt word contains the word AND word is substantial (>= 4 chars)
                is_match = False
                if word_text == pw_lower:
                    is_match = True
                elif len(pw_lower) >= 4 and pw_lower in word_text:
                    # Check if it's a whole word match (not substring in middle)
                    # Allow if word starts/ends with prompt word
                    if word_text.startswith(pw_lower) or word_text.endswith(pw_lower):
                        is_match = True
                elif len(word_text) >= 4 and word_text in pw_lower:
                    is_match = True
                
                if is_match:
                    word_matches.append({
                        'type': 'word',
                        'text': word['text'],
                        'bbox': word['bbox'],
                        'confidence': word.get('confidence'),
                        'score': 30,
                        'index': i,
                        'matched_prompt_word': pw_lower
                    })
                    break  # Only match once per word
        
        # If we found multiple words from the phrase, group them
        if len(word_matches) >= 2:
            # Group nearby matches with stricter parameters
            grouped = group_nearby_matches(word_matches, max_distance=250.0,
                                         max_horizontal_gap=400.0, max_vertical_gap=60.0,
                                         min_score=0.0)
            
            # Only use groups that contain at least 2 different prompt words
            for group in grouped:
                if group.get('match_count', 0) >= 2:
                    # Check if group contains multiple different prompt words
                    matched_words = set()
                    for m in group.get('matches', []):
                        if 'matched_prompt_word' in m:
                            matched_words.add(m['matched_prompt_word'])
                    
                    # Require at least 2 different prompt words to be matched
                    if len(matched_words) >= 2:
                        # Also check that we're not matching too many words (likely false positives)
                        # If we have more than 3x the number of prompt words, it's probably wrong
                        if group.get('match_count', 0) <= len(prompt_words) * 3:
                            group['type'] = 'phrase_grouped'
                            group['score'] = 60  # Good score for grouped phrase words
                            # Boost score if we matched all or most prompt words
                            if len(matched_words) == len(prompt_words):
                                group['score'] = 70
                            matches.append(group)
    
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
                # Stricter matching for contains mode
                if prompt_lower in word_text:
                    # Only match if prompt is substantial (>= 3 chars) or exact match
                    if len(prompt_lower) >= 3 or word_text == prompt_lower:
                        is_match = True
                        score = 40
                elif word_text in prompt_lower and len(word_text) >= 3:  # Require at least 3 chars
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
    type_priority = {'phrase_exact': 4, 'phrase_contains': 3, 'phrase_gapped': 2, 'phrase_grouped': 2, 'word': 0}
    matches.sort(key=lambda x: (x.get('score', 0), type_priority.get(x['type'], 0)), reverse=True)
    
    return matches


def visualize_ocr_results(image_path: str, ocr_result: Dict, save_path: str = None):
    """
    Visualize all OCR results with bounding boxes on the image.
    
    Args:
        image_path: Path to the image file
        ocr_result: Result from extract_text_with_coordinates
        save_path: Optional path to save the visualization
    """
    import matplotlib.patches as patches
    from matplotlib.patches import Rectangle
    
    # Load image
    img = Image.open(image_path)
    img_array = np.array(img)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(20, 15))
    ax.imshow(img_array)
    ax.set_title(f"OCR Results - {len(ocr_result['words'])} words detected", fontsize=16, pad=20)
    ax.axis('off')
    
    # Draw bounding boxes for all words
    words = ocr_result['words']
    for i, word in enumerate(words):
        bbox = word['bbox']
        x1, y1, x2, y2 = bbox
        
        # Draw rectangle
        rect = Rectangle((x1, y1), x2-x1, y2-y1,
                        linewidth=1, edgecolor='red', facecolor='none', alpha=0.5)
        ax.add_patch(rect)
        
        # Add text label (only for first 500 words to avoid clutter)
        if i < 500:
            # Position text above the box
            text_y = max(0, y1 - 2)
            ax.text(x1, text_y, word['text'], 
                   fontsize=6, color='red', weight='bold',
                   verticalalignment='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"OCR visualization saved to: {save_path}")
    
    plt.show()
    
    # Also print text statistics
    print(f"\nOCR Statistics:")
    print(f"Total words: {len(words)}")
    print(f"Total characters: {len(ocr_result['characters'])}")
    print(f"\nFirst 50 words:")
    for i, word in enumerate(words[:50], 1):
        print(f"  {i}. '{word['text']}' at {word['bbox']}")
    if len(words) > 50:
        print(f"  ... and {len(words) - 50} more words")


def crop_image_area(image_path: str, bbox: Tuple[float, float, float, float], 
                   padding: int = 20) -> Tuple[np.ndarray, Dict]:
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


def main():
    """Main function to demonstrate the cropping workflow."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Crop document areas using doctr OCR")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument("prompt", type=str, nargs='?', default=None,
                       help="Text to search for in the document (optional if --show-ocr is used)")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output path for cropped image")
    parser.add_argument("--padding", "-p", type=int, default=30, help="Padding around the cropped area (pixels)")
    parser.add_argument("--match-mode", type=str, default="contains", choices=["exact", "contains"],
                       help="Text matching mode: 'exact' for exact matches, 'contains' for substring matches")
    parser.add_argument("--group-distance", type=float, default=250.0,
                       help="Maximum distance for grouping matches (pixels)")
    parser.add_argument("--group-horizontal-gap", type=float, default=400.0,
                       help="Maximum horizontal gap for items in same row (pixels)")
    parser.add_argument("--group-vertical-gap", type=float, default=60.0,
                       help="Maximum vertical gap for items in same column (pixels)")
    parser.add_argument("--show", action="store_true", help="Display the results")
    parser.add_argument("--show-ocr", action="store_true", 
                       help="Display all OCR results with bounding boxes on the image")
    parser.add_argument("--save-ocr", type=str, default=None,
                       help="Save OCR visualization to file")
    
    args = parser.parse_args()
    
    # Extract text with coordinates
    print(f"Processing image: {args.image_path}")
    ocr_start = time.time()
    ocr_result = extract_text_with_coordinates(args.image_path)
    ocr_time = time.time() - ocr_start
    
    print(f"\nExtracted {len(ocr_result['words'])} words")
    print(f"Extracted {len(ocr_result['characters'])} characters")
    print(f"\nFull text preview:\n{ocr_result['full_text'][:500]}...")
    
    # Display OCR results if requested
    if args.show_ocr or args.save_ocr:
        print("\n" + "="*60)
        print("DISPLAYING OCR RESULTS")
        print("="*60)
        visualize_ocr_results(args.image_path, ocr_result, save_path=args.save_ocr)
        
        # If only showing OCR (no prompt), exit here
        if not args.prompt:
            print("\nNo search prompt provided. Use --show-ocr to view OCR results only.")
            return
    
    # Check if multi-term search (comma-separated)
    if not args.prompt:
        print("\nError: No search prompt provided. Please provide a prompt to search for.")
        return
    
    is_multi_term = ',' in args.prompt
    
    # Find matching areas
    print(f"\nSearching for: '{args.prompt}'")
    if is_multi_term:
        print("(Multi-term search: will group nearby matches)")
    
    match_start = time.time()
    matches = find_matching_areas(ocr_result, args.prompt, args.match_mode, multi_term=is_multi_term)
    match_time = time.time() - match_start
    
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
    crop_start = time.time()
    cropped, metadata = crop_image_area(
        args.image_path,
        match['bbox'],
        padding=args.padding
    )
    crop_time = time.time() - crop_start
    
    print(f"Cropped area: {metadata['cropped_bbox']}")
    
    # Print processing times and search info
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Search prompt: '{args.prompt}'")
    print(f"Match type: {match.get('type', 'unknown')}")
    if match_count > 1:
        print(f"Items grouped: {match_count}")
    print(f"Relevance score: {match.get('relevance', match.get('score', 0)):.1f}")
    print(f"Bounding box: {match['bbox']}")
    print(f"Cropped area: {metadata['cropped_bbox']}")
    print(f"\nProcessing Times:")
    print(f"  OCR: {ocr_time:.2f}s")
    print(f"  Matching: {match_time:.2f}s")
    print(f"  Cropping: {crop_time:.2f}s")
    print(f"  Total: {ocr_time + match_time + crop_time:.2f}s")
    print(f"{'='*60}")
    
    # Save or display
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cropped).save(output_path)
        print(f"\nSaved cropped image to: {output_path}")
    else:
        # Auto-generate filename with prompt if no output specified
        # Clean prompt for filename (remove special characters)
        clean_prompt = "".join(c for c in args.prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        clean_prompt = clean_prompt.replace(' ', '_')[:50]  # Limit length
        auto_filename = f"cropped_{clean_prompt}.png"
        output_path = Path("output") / auto_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cropped).save(output_path)
        print(f"\nAuto-saved cropped image to: {output_path}")
    
    if args.show or not args.output:
        # Display results
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Original image with highlighted area
        original_img = Image.open(args.image_path)
        axes[0].imshow(original_img)
        # Include prompt in title
        title = f"Search: '{args.prompt[:50]}{'...' if len(args.prompt) > 50 else ''}'"
        axes[0].set_title(title, fontsize=12)
        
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
        
        axes[0].legend(loc='upper right')
        
        axes[0].axis('off')
        
        # Cropped image
        axes[1].imshow(cropped)
        crop_title = f"Cropped Result\n"
        if match_count > 1:
            crop_title += f"{match_count} items grouped"
        else:
            crop_title += f"Match: '{match['text'][:40]}{'...' if len(match['text']) > 40 else ''}'"
        
        # Add processing times and relevance info
        total_time = ocr_time + match_time + crop_time
        crop_title += f"\nRelevance: {match.get('relevance', match.get('score', 0)):.1f}"
        crop_title += f"\nTotal: {total_time:.2f}s (OCR: {ocr_time:.2f}s, Match: {match_time:.2f}s, Crop: {crop_time:.2f}s)"
        axes[1].set_title(crop_title, fontsize=10)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

