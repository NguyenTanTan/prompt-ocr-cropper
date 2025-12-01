"""
Document cropping using Mindee's doctr library.
Extracts text with character-level coordinates, finds areas matching a prompt,
and crops the image area.

Enhanced with semantic similarity scoring using sentence-transformers.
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

# Optional: sentence-transformers for semantic similarity
_sentence_transformers_available = False
try:
    from sentence_transformers import SentenceTransformer
    _sentence_transformers_available = True
except ImportError:
    SentenceTransformer = None

# Constants
DEFAULT_PADDING = 30
DEFAULT_GROUP_DISTANCE = 250.0
DEFAULT_GROUP_HORIZONTAL_GAP = 400.0
DEFAULT_GROUP_VERTICAL_GAP = 60.0
DEFAULT_MIN_SCORE = 15.0
DEFAULT_SECTION_HEIGHT = 500
DEFAULT_MIN_SECTION_HEIGHT = 200
DEFAULT_WHITESPACE_THRESHOLD = 50
DEFAULT_LINE_MERGE_THRESHOLD = 40

# Expansion parameters
DEFAULT_MAX_RIGHTWARD = 600
DEFAULT_MAX_DOWNWARD = 150
DEFAULT_SAME_ROW_TOLERANCE = 40
DEFAULT_MAX_VALUE_DISTANCE = 1200

# Semantic similarity parameters
DEFAULT_TEXT_WEIGHT = 0.5
DEFAULT_SEMANTIC_WEIGHT = 0.5
DEFAULT_EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2' #try bert model like bert-base-uncased, bert-base-uncased-finetuned-sst-2-english, bert-base-uncased-finetuned-sst-2-english-v2, bert-base-uncased-finetuned-sst-2-english-v3, bert-base-uncased-finetuned-sst-2-english-v4, bert-base-uncased-finetuned-sst-2-english-v5, bert-base-uncased-finetuned-sst-2-english-v6, bert-base-uncased-finetuned-sst-2-english-v7, bert-base-uncased-finetuned-sst-2-english-v8, bert-base-uncased-finetuned-sst-2-english-v9, bert-base-uncased-finetuned-sst-2-english-v10

# Global cache for embedding model
_embedding_model_cache = None


def extract_text_with_coordinates(image_path: str, model=None) -> Dict:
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
    
    img = Image.open(image_path)
    img_width, img_height = img.size
    doc = DocumentFile.from_images(image_path)
    print("Performing OCR...")
    result = model(doc)
    
    words, characters, full_text_parts = [], [], []
    
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                line_text = ""
                for word in line.words:
                    word_text = word.value
                    word_geometry = word.geometry
                    # Handle word bbox extraction
                    bbox = _extract_bbox(word_geometry, img_width, img_height)
                    if not bbox:
                        continue
                    
                    words.append({
                        'text': word_text,
                        'bbox': bbox,
                        'confidence': getattr(word, 'confidence', None)
                    })
                    line_text += word_text + " "
                    # Extract char boxes if possible
                    chars = getattr(word, 'chars', None) or getattr(word, 'characters', None)
                    if chars:
                        _append_chars_with_bbox(characters, chars)
                full_text_parts.append(line_text.strip())
    
    full_text = "\n".join(full_text_parts)
    return {
        'words': words,
        'characters': characters,
        'full_text': full_text,
        'image_size': (img_width, img_height),
        'model': model
    }

def _extract_bbox(geometry, img_width, img_height):
    """Extract and convert bounding box from geometry info."""
    if isinstance(geometry, (list, tuple)) and geometry:
        if isinstance(geometry[0], (list, tuple)) or (hasattr(geometry[0], '__iter__') and not isinstance(geometry[0], str)):
            xs, ys = [], []
            for p in geometry:
                if hasattr(p, '__iter__') and not isinstance(p, str):
                    px, py = float(p[0]), float(p[1])
                    xs.append(px)
                    ys.append(py)
                else:
                    break
            if xs and ys:
                max_x, max_y = max(xs), max(ys)
                if max_x <= 1.0 and max_y <= 1.0:
                    return (min(xs) * img_width, min(ys) * img_height,
                            max(xs) * img_width, max(ys) * img_height)
                else:
                    return (min(xs), min(ys), max(xs), max(ys))
        else:
            coords_list = [float(c) for c in geometry]
            if len(coords_list) == 4:
                if max(coords_list) <= 1.0:
                    return (coords_list[0] * img_width, coords_list[1] * img_height,
                            coords_list[2] * img_width, coords_list[3] * img_height)
                else:
                    return tuple(coords_list)
    return None

def _append_chars_with_bbox(char_list, chars):
    for char in chars:
        cg = getattr(char, 'geometry', None)
        if cg is not None:
            if hasattr(cg, 'bbox'):
                char_bbox = cg.bbox
            else:
                coords = cg
                if isinstance(coords, (list, tuple)) and coords:
                    if isinstance(coords[0], (list, tuple)):
                        xs = [p[0] for p in coords]
                        ys = [p[1] for p in coords]
                        char_bbox = (min(xs), min(ys), max(xs), max(ys))
                    else:
                        char_bbox = tuple(coords)
                else:
                    continue
            char_list.append({
                'text': getattr(char, 'value', str(char)),
                'bbox': char_bbox,
                'confidence': getattr(char, 'confidence', None)
            })


# ============================================================================
# HELPER FUNCTIONS FOR REDUCING CODE DUPLICATION
# ============================================================================

def _merge_bboxes(bboxes: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    """
    Merge multiple bounding boxes into a single bounding box that encompasses all.
    
    Args:
        bboxes: List of bounding boxes in format (x1, y1, x2, y2)
    
    Returns:
        Merged bounding box (x1, y1, x2, y2)
    """
    if not bboxes:
        return (0, 0, 0, 0)
    
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[2] for b in bboxes)
    y2 = max(b[3] for b in bboxes)
    
    return (x1, y1, x2, y2)


def _get_phrase_bbox(words: List[Dict], start_idx: int, count: int) -> Tuple[float, float, float, float]:
    """
    Get bounding box for a phrase consisting of consecutive words.
    
    Args:
        words: List of word dictionaries with 'bbox' keys
        start_idx: Starting index in the words list
        count: Number of consecutive words to include
    
    Returns:
        Bounding box (x1, y1, x2, y2) encompassing all words in the phrase
    """
    bboxes = [w['bbox'] for w in words[start_idx:start_idx + count]]
    return _merge_bboxes(bboxes)


def _extract_unique_search_terms(matches: List[Dict]) -> set:
    """
    Extract unique search terms from a list of matches.
    
    Args:
        matches: List of match dictionaries
    
    Returns:
        Set of unique search terms found in the matches
    """
    unique_terms = set()
    for m in matches:
        if 'search_term' in m:
            unique_terms.add(m['search_term'])
        elif 'matched_prompt_word' in m:
            unique_terms.add(m['matched_prompt_word'])
    return unique_terms


def _merge_group_pair(group1: Dict, group2: Dict) -> Dict:
    """
    Merge two match groups into a single group.
    
    Args:
        group1: First match group dictionary
        group2: Second match group dictionary
    
    Returns:
        Merged group dictionary
    """
    all_matches = group1.get('matches', []) + group2.get('matches', [])
    all_bboxes = [group1['bbox'], group2['bbox']]
    merged_bbox = _merge_bboxes(all_bboxes)
    combined_text = group1.get('text', '') + ' | ' + group2.get('text', '')
    
    return {
        'type': 'grouped_merged',
        'text': combined_text,
        'bbox': merged_bbox,
        'matches': all_matches,
        'match_count': len(all_matches),
        'score': max(group1.get('score', 0), group2.get('score', 0))
    }


def _recalculate_relevance(groups: List[Dict]) -> None:
    """
    Recalculate relevance scores for all groups in-place.
    
    Args:
        groups: List of group dictionaries to update
    """
    for group in groups:
        group['relevance'] = calculate_group_relevance(group)


def _adjust_match_coordinates(match: Dict, offset: Tuple[int, int]) -> None:
    """
    Adjust match coordinates from section space to original image space in-place.
    
    Args:
        match: Match dictionary with 'bbox' key
        offset: (offset_x, offset_y) from the section crop operation
    """
    match['bbox'] = adjust_section_coordinates(match['bbox'], offset)
    if 'matches' in match:
        for sub_match in match['matches']:
            if 'bbox' in sub_match:
                sub_match['bbox'] = adjust_section_coordinates(sub_match['bbox'], offset)


def _get_ocr_result_for_expansion(args, ocr_result: Optional[Dict], image_path: str) -> Dict:
    """
    Get OCR result for bbox expansion, loading if necessary.
    
    Args:
        args: Arguments object with 'no_split' flag
        ocr_result: Existing OCR result (if available)
        image_path: Path to the image file
    
    Returns:
        OCR result dictionary
    """
    if not args.no_split:
        print("Performing OCR on full image for value expansion...")
        return extract_text_with_coordinates(image_path)
    else:
        return ocr_result if ocr_result else extract_text_with_coordinates(image_path)


def initialize_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """
    Initialize sentence embedding model (cached globally).
    
    Args:
        model_name: Name of the sentence-transformers model to load
    
    Returns:
        SentenceTransformer model instance or None if not available
    """
    global _embedding_model_cache
    
    if not _sentence_transformers_available:
        print("Warning: sentence-transformers not available. Install with: pip install sentence-transformers")
        return None
    
    if _embedding_model_cache is None:
        print(f"Loading sentence embedding model: {model_name}...")
        _embedding_model_cache = SentenceTransformer(model_name)
        print("Embedding model loaded!")
    
    return _embedding_model_cache


def calculate_semantic_similarity(text1: str, text2: str, model=None) -> float:
    """
    Calculate semantic similarity between two texts using sentence embeddings.
    
    Args:
        text1: First text (e.g., prompt)
        text2: Second text (e.g., extracted text)
        model: Optional pre-loaded SentenceTransformer model
    
    Returns:
        Similarity score between 0 and 1 (higher is better)
    """
    if not _sentence_transformers_available:
        return 0.0
    
    if model is None:
        model = initialize_embedding_model()
        if model is None:
            return 0.0
    
    try:
        # Encode both texts
        embeddings = model.encode([text1, text2], convert_to_numpy=True)
        
        # Calculate cosine similarity
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        
        return float(similarity)
    except Exception as e:
        print(f"Warning: Error calculating semantic similarity: {e}")
        return 0.0


def calculate_hybrid_score(match: Dict, prompt: str,
                          text_weight: float = DEFAULT_TEXT_WEIGHT,
                          semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
                          embedding_model=None) -> Tuple[float, float]:
    """
    Calculate hybrid score combining text matching and semantic similarity.
    
    Args:
        match: Match dictionary with 'text' and 'score' keys
        prompt: Original search prompt
        text_weight: Weight for text matching score (0-1)
        semantic_weight: Weight for semantic similarity score (0-1)
        embedding_model: Optional pre-loaded embedding model
    
    Returns:
        Tuple of (hybrid_score, semantic_score_percentage)
        - hybrid_score: Weighted combination (0-100 range)
        - semantic_score_percentage: Raw semantic similarity (0-100 range)
    """
    # Get original text matching score (already 0-100 range)
    text_score = match.get('score', 0)
    
    # Calculate semantic similarity (0-1 range)
    matched_text = match.get('text', '')
    semantic_sim = calculate_semantic_similarity(
        prompt.lower(), 
        matched_text.lower(), 
        embedding_model
    )
    
    # Convert semantic similarity to 0-100 range
    semantic_score = semantic_sim * 100
    
    # Weighted combination
    hybrid_score = (text_weight * text_score) + (semantic_weight * semantic_score)
    
    return hybrid_score, semantic_score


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
            merged_bbox = _merge_bboxes(all_bboxes)
            
            # Combine all texts
            combined_text = " | ".join([m['text'] for m in group])
            
            groups.append({
                'type': 'grouped',
                'text': combined_text,
                'bbox': merged_bbox,
                'matches': group,
                'match_count': len(group),
                'score': max(m.get('score', 0) for m in group)  # Use highest score
            })
    
    # Calculate relevance score for each group
    # Groups with higher average score and better match quality are better
    # For multi-term searches, prioritize groups that match more unique search terms
    _recalculate_relevance(groups)
    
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
                            terms1 = _extract_unique_search_terms(group1.get('matches', []))
                            terms2 = _extract_unique_search_terms(group2.get('matches', []))
                            
                            # Merge if they have different terms (or if on same row)
                            if terms1 != terms2 or same_row:
                                # Merge the groups
                                current_group = _merge_group_pair(current_group, group2)
                                used.add(j)
                    
                    merged_groups.append(current_group)
                
                # Use merged groups if they're better, otherwise use original
                if merged_groups:
                    # Recalculate relevance for merged groups
                    _recalculate_relevance(merged_groups)
                    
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
                bbox = _get_phrase_bbox(words, i, len(prompt_words))
                
                matches.append({
                    'type': 'phrase_exact',
                    'text': " ".join([w['text'] for w in words[i:i+len(prompt_words)]]),
                    'bbox': bbox,
                    'confidence': None,
                    'score': 100,  # Highest score for exact phrase match
                    'word_indices': list(range(i, i+len(prompt_words)))
                })
            
            # Contains match (phrase contains prompt or vice versa)
            elif prompt_lower in combined_text or combined_text in prompt_lower:
                bbox = _get_phrase_bbox(words, i, len(prompt_words))
                
                matches.append({
                    'type': 'phrase_contains',
                    'text': " ".join([w['text'] for w in words[i:i+len(prompt_words)]]),
                    'bbox': bbox,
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
                bbox = _merge_bboxes([w['bbox'] for w in matched_words])
                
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
                        'bbox': bbox,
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


def find_matching_areas_with_semantic(ocr_result: Dict, prompt: str,
                                     match_mode: str = "contains",
                                     multi_term: bool = False,
                                     use_semantic: bool = True,
                                     text_weight: float = DEFAULT_TEXT_WEIGHT,
                                     semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT) -> List[Dict]:
    """
    Enhanced version of find_matching_areas with semantic similarity scoring.
    
    Combines traditional OCR text matching with semantic similarity using sentence embeddings.
    This provides more robust matching by considering both exact text matches AND semantic meaning.
    
    Args:
        ocr_result: Result from extract_text_with_coordinates
        prompt: Text to search for (can be comma-separated for multiple terms)
        match_mode: "exact" or "contains"
        multi_term: If True, treat comma-separated terms as separate search terms
        use_semantic: Whether to use semantic similarity scoring
        text_weight: Weight for text matching score (0-1, default: 0.5)
        semantic_weight: Weight for semantic similarity score (0-1, default: 0.5)
    
    Returns:
        List of matching areas with hybrid scores (sorted by score, highest first)
    """
    # First, use existing text matching logic to find candidates
    matches = find_matching_areas(ocr_result, prompt, match_mode, multi_term)
    
    if not matches or not use_semantic or not _sentence_transformers_available:
        if not matches:
            return matches
        if not use_semantic:
            print("Semantic scoring disabled, using text matching only")
            return matches
        if not _sentence_transformers_available:
            print("Warning: sentence-transformers not available, using text matching only")
            return matches
    
    # Initialize embedding model once
    print(f"Computing semantic similarity (text_weight={text_weight:.2f}, semantic_weight={semantic_weight:.2f})...")
    embedding_model = initialize_embedding_model()
    
    if embedding_model is None:
        print("Warning: Could not load embedding model, using text matching only")
        return matches
    
    # Calculate hybrid scores for all matches
    for match in matches:
        # Get text to compare
        matched_text = match.get('text', '')
        
        # For grouped matches, use combined text from all sub-matches
        if 'matches' in match and match.get('match_count', 0) > 1:
            # Combine all texts from sub-matches
            all_texts = ' '.join([m.get('text', '') for m in match['matches']])
            matched_text = all_texts if all_texts else matched_text
        
        # Calculate hybrid score
        hybrid_score, semantic_score = calculate_hybrid_score(
            match, prompt, text_weight, semantic_weight, embedding_model
        )
        
        # Store all scores for transparency
        match['original_score'] = match.get('score', 0)  # Original text matching score
        match['semantic_score'] = semantic_score  # Semantic similarity (0-100)
        match['hybrid_score'] = hybrid_score  # Combined score
        match['score'] = hybrid_score  # Update main score with hybrid
    
    # Re-sort by new hybrid scores
    type_priority = {'phrase_exact': 4, 'phrase_contains': 3, 'phrase_gapped': 2,
                     'phrase_grouped': 2, 'word': 0}
    matches.sort(key=lambda x: (x.get('score', 0), type_priority.get(x['type'], 0)),
                 reverse=True)
    
    # Print top matches with scores
    print(f"\nTop matches with hybrid scoring:")
    for i, m in enumerate(matches[:5], 1):
        text_preview = m['text'][:50] + '...' if len(m['text']) > 50 else m['text']
        print(f"  {i}. '{text_preview}'")
        print(f"     Text: {m.get('original_score', 0):.1f} | Semantic: {m.get('semantic_score', 0):.1f} | Hybrid: {m.get('hybrid_score', 0):.1f}")
    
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


def split_image_by_ocr_lines(img_array: np.ndarray, model, image_path: str = None,
                             line_merge_threshold: int = 10) -> List[Tuple[int, int, int, int]]:
    """
    Use doctr lines to create bands based on OCR-detected text lines.
    
    Args:
        img_array: Image array (numpy ndarray)
        model: Pre-loaded doctr OCR model
        image_path: Optional path to image file (if None, will save temp file)
        line_merge_threshold: Maximum vertical gap to merge adjacent lines (pixels)
    
    Returns:
        List of bounding boxes (x1, y1, x2, y2) for each band
    """
    # Use existing extract_text_with_coordinates to get line-level boxes
    if image_path is None:
        # Create a temp file for the image
        pil = Image.fromarray(img_array)
        import tempfile
        tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        pil.save(tf.name)
        tmp_path = tf.name
    else:
        tmp_path = image_path
    
    ocr_res = extract_text_with_coordinates(tmp_path, model=model)
    words = ocr_res['words']
    
    # Group words by approximate y-center to form lines
    lines = {}
    for w in words:
        x1, y1, x2, y2 = w['bbox']
        cy = (y1 + y2) / 2
        key = int(cy // 10)  # bucket by 10px
        lines.setdefault(key, []).append(w)
    
    # For each line bucket compute bbox
    bands = []
    h, w = img_array.shape[:2]
    
    for key, items in lines.items():
        xs = [i['bbox'][0] for i in items] + [i['bbox'][2] for i in items]
        ys = [i['bbox'][1] for i in items] + [i['bbox'][3] for i in items]
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        
        # Expand horizontally to full width with margin to capture values at right
        pad_x = min(40, w // 20)
        pad_y = min(20, h // 40)
        x1 = max(0, x1 - pad_x)
        x2 = min(w, x2 + pad_x)
        y1 = max(0, y1 - pad_y)
        y2 = min(h, y2 + pad_y)
        
        bands.append((x1, y1, x2, y2))
    
    # Sort bands by y-coordinate
    bands_sorted = sorted(bands, key=lambda b: b[1])
    
    # Merge overlapping bands (lines close together)
    merged = []
    for b in bands_sorted:
        if not merged:
            merged.append(b)
            continue
        
        prev = merged[-1]
        # Check if bands overlap or are near each other
        if b[1] <= prev[3] + line_merge_threshold:  # overlap or near
            # Merge
            nx1 = min(prev[0], b[0])
            ny1 = min(prev[1], b[1])
            nx2 = max(prev[2], b[2])
            ny2 = max(prev[3], b[3])
            merged[-1] = (nx1, ny1, nx2, ny2)
        else:
            merged.append(b)
    
    # Clean up temp file if created
    if image_path is None:
        import os
        try:
            os.unlink(tmp_path)
        except:
            pass
    
    return merged


def detect_horizontal_sections(image_path: str, 
                               method: str = "whitespace",
                               min_section_height: int = 50,
                               whitespace_threshold: int = 50,
                               section_height: int = 150,
                               line_merge_threshold: int = 10) -> List[Tuple[int, int, int, int]]:
    """
    Detect horizontal sections in an image based on layout.
    
    Args:
        image_path: Path to the image file
        method: Detection method - "whitespace", "lines", or "fixed"
        min_section_height: Minimum height for a valid section (pixels)
        whitespace_threshold: Threshold for whitespace detection (pixels)
        section_height: Height for fixed-height method (pixels)
    
    Returns:
        List of bounding boxes (x1, y1, x2, y2) for each horizontal section
    """
    # Load image
    img = Image.open(image_path)
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    
    sections = []
    
    if method == "fixed":
        # Split into equal-height chunks
        y = 0
        while y < h:
            y2 = min(y + section_height, h)
            section_h = y2 - y
            
            # Always include the section if:
            # 1. It meets the minimum height requirement, OR
            # 2. It's the last section (to ensure full image coverage)
            if section_h >= min_section_height or y2 >= h:
                sections.append((0, y, w, y2))
                y = y2
            else:
                # If the last section is too small, merge it with the previous section
                # or include it anyway to ensure full coverage
                if sections:
                    # Merge with previous section
                    prev_x1, prev_y1, prev_x2, prev_y2 = sections[-1]
                    sections[-1] = (prev_x1, prev_y1, prev_x2, h)  # Extend to end of image
                else:
                    # If this is the first (and only) section, include it anyway
                    sections.append((0, y, w, h))
                break  # We've covered the full image height
    
    elif method == "ocr_lines":
        # Use OCR to detect text lines and create bands
        print("Loading doctr OCR model for line detection...")
        model = ocr_predictor(pretrained=True)
        print("Model loaded!")
        
        # Get bands based on OCR lines
        bands = split_image_by_ocr_lines(img_array, model, image_path, line_merge_threshold)
        print(f"Found {len(bands)} bands")
        # Filter by minimum section height
        for band in bands:
            x1, y1, x2, y2 = band
            section_h = y2 - y1
            if section_h >= min_section_height:
                sections.append(band)
        
        # If no sections found, use the whole image
        if not sections:
            print("Warning: No OCR lines detected. Using full image as single section.")
            sections.append((0, 0, w, h))
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'fixed', or 'ocr_lines'")
    
    return sections


def crop_horizontal_sections(image_path: str, 
                             sections: List[Tuple[int, int, int, int]],
                             output_dir: str = "output/sections") -> List[Tuple[str, Tuple[int, int]]]:
    """
    Crop each horizontal section and save temporarily.
    
    Args:
        image_path: Path to the original image
        sections: List of section bounding boxes (x1, y1, x2, y2)
        output_dir: Directory to save section images
    
    Returns:
        List of tuples (section_path, (offset_x, offset_y)) for coordinate adjustment
    """
    import os
    from pathlib import Path
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load image
    img = Image.open(image_path)
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    
    section_paths = []
    base_name = Path(image_path).stem
    
    for i, (x1, y1, x2, y2) in enumerate(sections):
        # Ensure coordinates are within image bounds
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(w, int(x2))
        y2 = min(h, int(y2))
        
        # Crop section
        section_array = img_array[y1:y2, x1:x2]
        
        # Save section
        section_path = os.path.join(output_dir, f"{base_name}_section_{i}.png")
        Image.fromarray(section_array).save(section_path)
        
        # Store path and offset
        section_paths.append((section_path, (x1, y1)))
    
    return section_paths


def adjust_section_coordinates(bbox: Tuple[float, float, float, float],
                               section_offset: Tuple[int, int]) -> Tuple[float, float, float, float]:
    """
    Convert bbox coordinates from section space to original image space.
    
    Args:
        bbox: Bounding box in section coordinates (x1, y1, x2, y2)
        section_offset: (offset_x, offset_y) from the section crop operation
    
    Returns:
        Adjusted bounding box in original image coordinates
    """
    x1, y1, x2, y2 = bbox
    offset_x, offset_y = section_offset
    
    return (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)


def expand_bbox_for_values(bbox: Tuple[float, float, float, float], 
                          ocr_result: Dict,
                          max_rightward: int = 600,
                          max_downward: int = 150,
                          same_row_tolerance: int = 30,
                          max_value_distance: int = 800,
                          image_size: Optional[Tuple[int, int]] = None) -> Tuple[float, float, float, float]:
    """
    Expand bounding box to include associated values (text to the right and below).
    
    This function implements smart expansion to capture label-value pairs:
    - Looks for text to the right of the label (same row)
    - Looks for text below the label (adjacent rows)
    - Stops at next label or document boundaries
    
    Args:
        bbox: Original bounding box (x1, y1, x2, y2)
        ocr_result: OCR result dictionary with 'words' list
        max_rightward: Maximum pixels to expand rightward (default: 600)
        max_downward: Maximum pixels to expand downward (default: 150)
        same_row_tolerance: Vertical tolerance for same-row detection (default: 30px)
        max_value_distance: Maximum horizontal distance to search for values (default: 800px)
        image_size: Optional (width, height) tuple to respect image boundaries
    
    Returns:
        Expanded bounding box (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    words = ocr_result['words']
    
    # Get image boundaries if provided
    img_width, img_height = image_size if image_size else (None, None)
    
    # Calculate label center and dimensions
    label_center_y = (y1 + y2) / 2
    label_right = x2
    label_bottom = y2
    label_height = y2 - y1
    
    # Find text to the right (same row) and below (adjacent rows)
    value_bboxes = []
    
    for word in words:
        word_bbox = word['bbox']
        wx1, wy1, wx2, wy2 = word_bbox
        word_center_y = (wy1 + wy2) / 2
        word_left = wx1
        word_top = wy1
        
        # Check if word is to the right of the label (same row)
        # Same row: vertical center within tolerance
        vertical_alignment = abs(word_center_y - label_center_y) < same_row_tolerance
        is_to_right = word_left > label_right
        horizontal_distance = word_left - label_right
        
        # For same-row values, use max_value_distance as a guide but be more lenient
        # to capture all related content on the same row
        if vertical_alignment and is_to_right:
            # Allow larger distances for same-row values (up to max_value_distance * 1.5)
            if horizontal_distance < max_value_distance * 1.5:
                value_bboxes.append(word_bbox)
        
        # Check if word is below the label (adjacent rows)
        # Below: starts below label bottom, horizontally aligned
        is_below = word_top > label_bottom
        horizontal_overlap = not (wx2 < x1 or wx1 > x2)  # Overlaps horizontally
        vertical_distance = word_top - label_bottom
        
        # For values below, be more lenient to capture multi-line content
        if is_below and horizontal_overlap:
            # Allow larger vertical distances (up to max_downward * 2) to capture full content
            if vertical_distance < max_downward * 2:
                value_bboxes.append(word_bbox)
        
        # Also check for text slightly to the right and below (diagonal)
        if (is_below and is_to_right):
            # More lenient diagonal matching
            if (vertical_distance < max_downward * 2 and 
                horizontal_distance < max_value_distance * 1.5 and
                abs(word_center_y - (label_center_y + vertical_distance/2)) < same_row_tolerance * 3):
                value_bboxes.append(word_bbox)
    
    # If we found value text, expand bbox to include it
    if value_bboxes:
        # Merge all value bboxes with original bbox
        all_bboxes = [bbox] + value_bboxes
        expanded_x1, expanded_y1, expanded_x2, expanded_y2 = _merge_bboxes(all_bboxes)
        
        # If we found actual values, include them fully - don't cut them off with limits
        # Only respect image boundaries to prevent out-of-bounds errors
        if img_width is not None:
            expanded_x2 = min(expanded_x2, img_width)
        if img_height is not None:
            expanded_y2 = min(expanded_y2, img_height)
        
        return (expanded_x1, expanded_y1, expanded_x2, expanded_y2)
    
    # If no values found, apply default expansion
    # Expand rightward by default (common for label-value pairs)
    expanded_x2 = x2 + min(max_rightward, 400)  # Default 400px rightward
    expanded_y2 = y2 + min(max_downward, 50)    # Default 50px downward
    
    # Respect image boundaries if provided
    if img_width is not None:
        expanded_x2 = min(expanded_x2, img_width)
    if img_height is not None:
        expanded_y2 = min(expanded_y2, img_height)
    
    return (x1, y1, expanded_x2, expanded_y2)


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


def process_with_sections(image_path: str, prompt: str, args, is_multi_term: bool) -> Tuple[List[Dict], Dict, List[Dict]]:
    """
    Process image with horizontal section splitting.
    
    Returns:
        Tuple of (all_matches, timing_info, section_info)
    """
    timing_info = {
        'section_time': 0,
        'crop_sections_time': 0,
        'ocr_time_total': 0,
        'match_time_total': 0
    }
    all_matches = []
    section_info = []
    
    # STEP 1: Detect horizontal sections
    print(f"\n{'='*60}")
    print("STEP 1: DETECTING HORIZONTAL SECTIONS")
    print(f"{'='*60}")
    print(f"Processing image: {image_path}")
    print(f"Split method: {args.split_method}")
    
    section_start = time.time()
    sections = detect_horizontal_sections(
        image_path,
        method=args.split_method,
        min_section_height=args.min_section_height,
        whitespace_threshold=args.whitespace_threshold,
        section_height=args.section_height,
        line_merge_threshold=args.line_merge_threshold
    )
    timing_info['section_time'] = time.time() - section_start
    
    print(f"Detected {len(sections)} horizontal section(s)")
    for i, (x1, y1, x2, y2) in enumerate(sections):
        print(f"  Section {i+1}: ({x1}, {y1}) to ({x2}, {y2}) - Height: {y2-y1}px")
    print(f"Section detection time: {timing_info['section_time']:.2f}s")
    
    # STEP 2: Crop sections
    print(f"\n{'='*60}")
    print("STEP 2: CROPPING HORIZONTAL SECTIONS")
    print(f"{'='*60}")
    
    crop_sections_start = time.time()
    section_paths = crop_horizontal_sections(image_path, sections)
    timing_info['crop_sections_time'] = time.time() - crop_sections_start
    
    print(f"Cropped {len(section_paths)} section(s)")
    print(f"Section cropping time: {timing_info['crop_sections_time']:.2f}s")
    
    # STEP 3: OCR each section
    print(f"\n{'='*60}")
    print("STEP 3: OCR ON HORIZONTAL SECTIONS")
    print(f"{'='*60}")
    
    print("Loading doctr OCR model...")
    model = ocr_predictor(pretrained=True)
    print("Model loaded!")
    
    ocr_results_by_section = []
    for i, (section_path, offset) in enumerate(section_paths):
        print(f"\nOCR on section {i+1}/{len(section_paths)}...")
        ocr_start = time.time()
        ocr_result = extract_text_with_coordinates(section_path, model=model)
        ocr_time = time.time() - ocr_start
        timing_info['ocr_time_total'] += ocr_time
        
        print(f"  Extracted {len(ocr_result['words'])} words")
        print(f"  OCR time: {ocr_time:.2f}s")
        
        ocr_results_by_section.append({
            'ocr_result': ocr_result,
            'offset': offset,
            'section_index': i,
            'section_path': section_path
        })
    
    # STEP 4: Match text in sections
    if prompt:
        print(f"\n{'='*60}")
        print("STEP 4: MATCHING TEXT IN SECTIONS")
        print(f"{'='*60}")
        print(f"Searching for: '{prompt}'")
        if is_multi_term:
            print("(Multi-term search: will group nearby matches)")
        
        for i, section_data in enumerate(ocr_results_by_section):
            ocr_result = section_data['ocr_result']
            offset = section_data['offset']
            
            print(f"\nMatching in section {i+1}/{len(ocr_results_by_section)}...")
            match_start = time.time()
            
            # Use semantic scoring if enabled
            if hasattr(args, 'use_semantic') and args.use_semantic:
                section_matches = find_matching_areas_with_semantic(
                    ocr_result, prompt, args.match_mode, 
                    multi_term=is_multi_term,
                    use_semantic=True,
                    text_weight=args.text_weight,
                    semantic_weight=args.semantic_weight
                )
            else:
                section_matches = find_matching_areas(
                    ocr_result, prompt, args.match_mode, multi_term=is_multi_term
                )
            
            match_time = time.time() - match_start
            timing_info['match_time_total'] += match_time
            
            if section_matches:
                print(f"  Found {len(section_matches)} match(es) in section {i+1}")
                for match in section_matches:
                    _adjust_match_coordinates(match, offset)
                    match['section_index'] = i
                    all_matches.append(match)
            else:
                print(f"  No matches found in section {i+1}")
    
    # Store section info for visualization
    section_info = [{
        'bbox': section,
        'path': path,
        'offset': offset
    } for section, (path, offset) in zip(sections, section_paths)]
    
    return all_matches, timing_info, section_info


def process_without_sections(image_path: str, prompt: str, args, is_multi_term: bool) -> Tuple[List[Dict], Dict, Optional[Dict]]:
    """
    Process image without section splitting (full image OCR).
    
    Returns:
        Tuple of (all_matches, timing_info, ocr_result)
    """
    timing_info = {
        'ocr_time_total': 0,
        'match_time_total': 0
    }
    
    print(f"Processing image: {image_path}")
    print("(Horizontal splitting disabled)")
    ocr_start = time.time()
    ocr_result = extract_text_with_coordinates(image_path)
    timing_info['ocr_time_total'] = time.time() - ocr_start
    
    print(f"\nExtracted {len(ocr_result['words'])} words")
    print(f"Extracted {len(ocr_result['characters'])} characters")
    print(f"\nFull text preview:\n{ocr_result['full_text'][:500]}...")
    
    all_matches = []
    if prompt:
        print(f"\nSearching for: '{prompt}'")
        if is_multi_term:
            print("(Multi-term search: will group nearby matches)")
        
        match_start = time.time()
        
        # Use semantic scoring if enabled
        if hasattr(args, 'use_semantic') and args.use_semantic:
            all_matches = find_matching_areas_with_semantic(
                ocr_result, prompt, args.match_mode,
                multi_term=is_multi_term,
                use_semantic=True,
                text_weight=args.text_weight,
                semantic_weight=args.semantic_weight
            )
        else:
            all_matches = find_matching_areas(ocr_result, prompt, args.match_mode, multi_term=is_multi_term)
        
        timing_info['match_time_total'] = time.time() - match_start
    
    return all_matches, timing_info, ocr_result


def group_and_select_matches(all_matches: List[Dict], args, is_multi_term: bool) -> List[Dict]:
    """Group matches and select the best one."""
    if not all_matches:
        return []
    
    print(f"\n{'='*60}")
    print("STEP 5: GROUPING MATCHES ACROSS SECTIONS")
    print(f"{'='*60}")
    print(f"Total matches found: {len(all_matches)}")
    
    # Group matches if needed
    if is_multi_term and all_matches and (args.group_distance != DEFAULT_GROUP_DISTANCE or 
                                          args.group_horizontal_gap != DEFAULT_GROUP_HORIZONTAL_GAP or 
                                          args.group_vertical_gap != DEFAULT_GROUP_VERTICAL_GAP):
        all_individual_matches = []
        for match in all_matches:
            if 'matches' in match:
                all_individual_matches.extend(match['matches'])
            else:
                all_individual_matches.append(match)
        
        matches = group_nearby_matches(all_individual_matches, 
                                     max_distance=args.group_distance,
                                     max_horizontal_gap=args.group_horizontal_gap,
                                     max_vertical_gap=args.group_vertical_gap,
                                     min_score=DEFAULT_MIN_SCORE)
        # Recalculate relevance for matches that don't have it or have zero relevance
        for match in matches:
            if 'relevance' not in match or match.get('relevance', 0) == 0:
                _recalculate_relevance([match])
    else:
        if all_matches and 'matches' not in all_matches[0]:
            matches = group_nearby_matches(all_matches,
                                         max_distance=args.group_distance,
                                         max_horizontal_gap=args.group_horizontal_gap,
                                         max_vertical_gap=args.group_vertical_gap,
                                         min_score=DEFAULT_MIN_SCORE)
            # Recalculate relevance for matches that don't have it or have zero relevance
            for match in matches:
                if 'relevance' not in match or match.get('relevance', 0) == 0:
                    _recalculate_relevance([match])
        else:
            matches = all_matches
            # Recalculate relevance for matches that don't have it or have zero relevance
            for match in matches:
                if 'relevance' not in match or match.get('relevance', 0) == 0:
                    if 'matches' in match:
                        _recalculate_relevance([match])
                    else:
                        match['relevance'] = match.get('score', 0)
    
    print(f"After grouping: {len(matches)} match group(s)")
    matches.sort(key=lambda x: (x.get('relevance', x.get('score', 0)), x.get('score', 0)), reverse=True)
    
    return matches


def expand_and_crop(image_path: str, match: Dict, args, ocr_result_for_expansion: Dict) -> Tuple[np.ndarray, Dict, float]:
    """
    Expand bbox for values and crop the image.
    
    Returns:
        Tuple of (cropped_image, metadata, crop_time)
    """
    print(f"\n{'='*60}")
    print("STEP 7: EXPANDING BBOX FOR VALUES")
    print(f"{'='*60}")
    
    original_bbox = match['bbox']
    image_size = ocr_result_for_expansion.get('image_size', (None, None))
    
    expanded_bbox = expand_bbox_for_values(
        original_bbox, ocr_result_for_expansion, 
        max_rightward=DEFAULT_MAX_RIGHTWARD,
        max_downward=DEFAULT_MAX_DOWNWARD,
        same_row_tolerance=DEFAULT_SAME_ROW_TOLERANCE,
        max_value_distance=DEFAULT_MAX_VALUE_DISTANCE,
        image_size=image_size
    )
    
    # Validate expanded bbox
    if expanded_bbox != original_bbox:
        expansion_x = expanded_bbox[2] - original_bbox[2]
        expansion_y = expanded_bbox[3] - original_bbox[3]
        
        x1, y1, x2, y2 = expanded_bbox
        if x2 <= x1 or y2 <= y1:
            print(f"  Warning: Invalid expanded bbox detected: {expanded_bbox}")
            print(f"  Using original bbox instead")
            expanded_bbox = original_bbox
        else:
            print(f"  Expanded: +{expansion_x:.0f}px right, +{expansion_y:.0f}px down")
            print(f"  Expanded bbox: {expanded_bbox}")
    else:
        print(f"  No additional values found, using original bbox")
    
    print("\nCropping image...")
    crop_start = time.time()
    cropped, metadata = crop_image_area(image_path, expanded_bbox, padding=args.padding)
    metadata['original_match_bbox'] = original_bbox
    metadata['expanded_bbox'] = expanded_bbox
    crop_time = time.time() - crop_start
    
    print(f"Cropped area: {metadata['cropped_bbox']}")
    
    return cropped, metadata, crop_time


def display_results(image_path: str, match: Dict, expanded_bbox: Tuple, original_bbox: Tuple,
                   cropped: np.ndarray, section_info: List[Dict], args, timing_info: Dict):
    """Display visualization of results."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    original_img = Image.open(image_path)
    axes[0].imshow(original_img)
    title = f"Search: '{args.prompt[:50]}{'...' if len(args.prompt) > 50 else ''}'"
    axes[0].set_title(title, fontsize=12)
    
    from matplotlib.patches import Rectangle
    
    # Draw expanded bbox (crop area)
    ex1, ey1, ex2, ey2 = expanded_bbox
    expanded_rect = Rectangle((ex1, ey1), ex2-ex1, ey2-ey1, linewidth=3, 
                             edgecolor='green', facecolor='none', 
                             label='Crop area (with values)', linestyle='-', alpha=0.8)
    axes[0].add_patch(expanded_rect)
    
    # Draw original match bbox (label)
    x1, y1, x2, y2 = original_bbox
    original_rect = Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, 
                             edgecolor='red', facecolor='none', 
                             label='Label match', linestyle='--', alpha=0.7)
    axes[0].add_patch(original_rect)
    
    # Draw section boundaries if available
    if not args.no_split and section_info:
        for i, section_data in enumerate(section_info):
            sx1, sy1, sx2, sy2 = section_data['bbox']
            section_rect = Rectangle((sx1, sy1), sx2-sx1, sy2-sy1,
                                    linewidth=1, edgecolor='blue', 
                                    facecolor='none', linestyle=':', alpha=0.4,
                                    label='Section' if i == 0 else '')
            axes[0].add_patch(section_rect)
    
    # Draw individual matches if grouped
    if match.get('match_count', 1) > 1 and 'matches' in match:
        for sub_match in match['matches']:
            sx1, sy1, sx2, sy2 = sub_match['bbox']
            sub_rect = Rectangle((sx1, sy1), sx2-sx1, sy2-sy1,
                                linewidth=1, edgecolor='orange', 
                                facecolor='none', linestyle=':', alpha=0.5)
            axes[0].add_patch(sub_rect)
    
    axes[0].legend(loc='upper right')
    axes[0].axis('off')
    
    # Cropped image
    axes[1].imshow(cropped)
    match_count = match.get('match_count', 1)
    crop_title = f"Cropped Result\n"
    if match_count > 1:
        crop_title += f"{match_count} items grouped"
    else:
        crop_title += f"Match: '{match['text'][:40]}{'...' if len(match['text']) > 40 else ''}'"
    
    total_time = timing_info['ocr_time_total'] + timing_info['match_time_total'] + timing_info.get('crop_time', 0)
    if not args.no_split:
        total_time += timing_info.get('section_time', 0) + timing_info.get('crop_sections_time', 0)
    
    crop_title += f"\nRelevance: {match.get('relevance', match.get('score', 0)):.1f}"
    crop_title += f"\nTotal: {total_time:.2f}s (OCR: {timing_info['ocr_time_total']:.2f}s, Match: {timing_info['match_time_total']:.2f}s, Crop: {timing_info.get('crop_time', 0):.2f}s)"
    axes[1].set_title(crop_title, fontsize=10)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()


def save_cropped_image(cropped: np.ndarray, output_path: Optional[str], prompt: str) -> Path:
    """Save cropped image to file."""
    if output_path:
        output = Path(output_path)
    else:
        clean_prompt = "".join(c for c in prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        clean_prompt = clean_prompt.replace(' ', '_')[:50]
        auto_filename = f"cropped_{clean_prompt}.png"
        output = Path("output") / auto_filename
    
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cropped).save(output)
    return output


def print_summary(match: Dict, args, metadata: Dict, timing_info: Dict):
    """Print processing summary."""
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Search prompt: '{args.prompt}'")
    print(f"Match type: {match.get('type', 'unknown')}")
    match_count = match.get('match_count', 1)
    if match_count > 1:
        print(f"Items grouped: {match_count}")
    print(f"Relevance score: {match.get('relevance', match.get('score', 0)):.1f}")
    print(f"Bounding box: {match['bbox']}")
    print(f"Cropped area: {metadata['cropped_bbox']}")
    print(f"\nProcessing Times:")
    if not args.no_split:
        print(f"  Section detection: {timing_info.get('section_time', 0):.2f}s")
        print(f"  Section cropping: {timing_info.get('crop_sections_time', 0):.2f}s")
    print(f"  OCR: {timing_info['ocr_time_total']:.2f}s")
    print(f"  Matching: {timing_info['match_time_total']:.2f}s")
    print(f"  Final cropping: {timing_info.get('crop_time', 0):.2f}s")
    total_time = timing_info['ocr_time_total'] + timing_info['match_time_total'] + timing_info.get('crop_time', 0)
    if not args.no_split:
        total_time += timing_info.get('section_time', 0) + timing_info.get('crop_sections_time', 0)
    print(f"  Total: {total_time:.2f}s")
    print(f"{'='*60}")


def print_top_matches(matches: List[Dict], args):
    """Print top matches information."""
    print(f"\n{'='*60}")
    print("STEP 6: SELECTING BEST MATCH")
    print(f"{'='*60}")
    
    print("\nTop matches:")
    for i, m in enumerate(matches[:5], 1):
        match_type = m.get('type', 'unknown')
        score = m.get('score', 0)
        relevance = m.get('relevance', score)
        match_count = m.get('match_count', 1)
        section_idx = m.get('section_index')
        no_split = getattr(args, 'no_split', False)
        section_str = f"Section: {section_idx+1}" if section_idx is not None and not no_split else ""
        if match_count > 1:
            print(f"  {i}. [{match_type}] Relevance: {relevance:.1f} (Score: {score}, {match_count} matches{', ' + section_str if section_str else ''})")
            print(f"      Text: '{m['text'][:120]}...'")
            print(f"      BBox: {m['bbox']}")
        else:
            print(f"  {i}. [{match_type}] Score: {score} - '{m['text']}' at {m['bbox']}{' (' + section_str + ')' if section_str else ''}")
    
    match = matches[0]
    match_count = match.get('match_count', 1)
    if match_count > 1:
        print(f"\nUsing best grouped match: {match_count} items grouped together")
        print(f"Texts: {match['text']}")
    else:
        print(f"\nUsing best match: '{match['text']}' (type: {match.get('type', 'unknown')}, score: {match.get('score', 0)})")
    print(f"Bounding box: {match['bbox']}")

def parse_arguments():
    """Parse command-line arguments."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Crop document areas using doctr OCR")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument("prompt", type=str, nargs='?', default=None,
                       help="Text to search for in the document (optional if --show-ocr is used)")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output path for cropped image")
    parser.add_argument("--padding", "-p", type=int, default=DEFAULT_PADDING, 
                       help=f"Padding around the cropped area (pixels, default: {DEFAULT_PADDING})")
    parser.add_argument("--match-mode", type=str, default="contains", choices=["exact", "contains"],
                       help="Text matching mode: 'exact' for exact matches, 'contains' for substring matches")
    parser.add_argument("--group-distance", type=float, default=DEFAULT_GROUP_DISTANCE,
                       help=f"Maximum distance for grouping matches (pixels, default: {DEFAULT_GROUP_DISTANCE})")
    parser.add_argument("--group-horizontal-gap", type=float, default=DEFAULT_GROUP_HORIZONTAL_GAP,
                       help=f"Maximum horizontal gap for items in same row (pixels, default: {DEFAULT_GROUP_HORIZONTAL_GAP})")
    parser.add_argument("--group-vertical-gap", type=float, default=DEFAULT_GROUP_VERTICAL_GAP,
                       help=f"Maximum vertical gap for items in same column (pixels, default: {DEFAULT_GROUP_VERTICAL_GAP})")
    parser.add_argument("--show", action="store_true", help="Display the results")
    parser.add_argument("--show-ocr", action="store_true", 
                       help="Display all OCR results with bounding boxes on the image")
    parser.add_argument("--save-ocr", type=str, default=None,
                       help="Save OCR visualization to file")
    parser.add_argument("--split-method", type=str, default="fixed",
                       choices=["fixed", "ocr_lines"],
                       help="Method for horizontal splitting: 'fixed' (equal-height chunks), 'ocr_lines' (OCR-based line detection)")
    parser.add_argument("--section-height", type=int, default=DEFAULT_SECTION_HEIGHT,
                       help=f"Height for fixed-height splitting method (pixels, default: {DEFAULT_SECTION_HEIGHT})")
    parser.add_argument("--min-section-height", type=int, default=DEFAULT_MIN_SECTION_HEIGHT,
                       help=f"Minimum height for a valid section (pixels, default: {DEFAULT_MIN_SECTION_HEIGHT})")
    parser.add_argument("--whitespace-threshold", type=int, default=DEFAULT_WHITESPACE_THRESHOLD,
                       help=f"Threshold for whitespace detection (pixels, default: {DEFAULT_WHITESPACE_THRESHOLD})")
    parser.add_argument("--line-merge-threshold", type=int, default=DEFAULT_LINE_MERGE_THRESHOLD,
                       help=f"Threshold for merging adjacent OCR lines in ocr_lines method (pixels, default: {DEFAULT_LINE_MERGE_THRESHOLD})")
    parser.add_argument("--no-split", action="store_true",
                       help="Disable horizontal splitting and use original full-image OCR")
    parser.add_argument("--use-semantic", action="store_true",
                       help="Enable semantic similarity scoring using sentence-transformers (requires sentence-transformers library)")
    parser.add_argument("--text-weight", type=float, default=DEFAULT_TEXT_WEIGHT,
                       help=f"Weight for text matching score when using semantic scoring (0-1, default: {DEFAULT_TEXT_WEIGHT})")
    parser.add_argument("--semantic-weight", type=float, default=DEFAULT_SEMANTIC_WEIGHT,
                       help=f"Weight for semantic similarity when using semantic scoring (0-1, default: {DEFAULT_SEMANTIC_WEIGHT})")
    
    return parser.parse_args()


def main():
    """Main function to demonstrate the cropping workflow."""
    import argparse
    
    args = parse_arguments()
    
    # Validate arguments
    if not args.prompt and not args.show_ocr:
        print("\nError: No search prompt provided. Please provide a prompt to search for.")
        return
    
    is_multi_term = ',' in args.prompt if args.prompt else False
    
    # Process image (with or without sections)
    if not args.no_split:
        all_matches, timing_info, section_info = process_with_sections(
            args.image_path, args.prompt, args, is_multi_term
        )
        ocr_result = None
    else:
        all_matches, timing_info, ocr_result = process_without_sections(
            args.image_path, args.prompt, args, is_multi_term
        )
        section_info = []
    
    # Handle OCR visualization
    if args.show_ocr or args.save_ocr:
        print("\n" + "="*60)
        print("DISPLAYING OCR RESULTS")
        print("="*60)
        if args.no_split and ocr_result:
            visualize_ocr_results(args.image_path, ocr_result, save_path=args.save_ocr)
        else:
            print("Performing OCR on full image for visualization...")
            full_ocr = extract_text_with_coordinates(args.image_path)
            visualize_ocr_results(args.image_path, full_ocr, save_path=args.save_ocr)
        
        if not args.prompt:
            print("\nNo search prompt provided. Use --show-ocr to view OCR results only.")
            return
    
    if not args.prompt:
        return
    
    # Group and select best match
    matches = group_and_select_matches(all_matches, args, is_multi_term)
    if not matches:
        print(f"\nNo matches found for '{args.prompt}'")
        return
    
    print_top_matches(matches, args)
    match = matches[0]
    
    # Get OCR result for expansion (always use full image)
    ocr_result_for_expansion = _get_ocr_result_for_expansion(args, ocr_result, args.image_path)
    
    # Expand bbox and crop
    cropped, metadata, crop_time = expand_and_crop(
        args.image_path, match, args, ocr_result_for_expansion
    )
    timing_info['crop_time'] = crop_time
    
    # Print summary
    print_summary(match, args, metadata, timing_info)
    
    # Save cropped image
    output_path = save_cropped_image(cropped, args.output, args.prompt)
    print(f"\nSaved cropped image to: {output_path}")
    
    # Display results if requested
    if args.show or not args.output:
        display_results(
            args.image_path, match, metadata['expanded_bbox'], 
            metadata['original_match_bbox'], cropped, section_info, args, timing_info
        )


if __name__ == "__main__":
    main()

