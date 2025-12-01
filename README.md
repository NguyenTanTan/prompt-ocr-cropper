# Document Cropping with Mindee's doctr

A powerful document cropping tool that uses [Mindee's doctr](https://github.com/mindee/doctr) library to extract text with precise coordinates, find areas matching a search prompt, and intelligently crop document regions.

## Features

- **OCR with Precise Coordinates**: Extracts text with character-level and word-level bounding box coordinates
- **Semantic Similarity Scoring**: Optional hybrid scoring combining text matching and semantic similarity using sentence-transformers
- **Intelligent Text Matching**: Multiple matching strategies (exact, contains) with phrase detection
- **Multi-term Search**: Search for multiple comma-separated terms and automatically group nearby matches
- **Smart Grouping**: Groups nearby matches together to form complete regions (useful for form fields, tables, etc.)
- **Relevance Scoring**: Advanced scoring system to rank matches by quality and relevance
- **Horizontal Section Splitting**: Multiple methods to split large documents into sections for better OCR accuracy
- **Bbox Expansion**: Automatically expands bounding boxes to include associated values
- **Visualization**: Visualize OCR results and cropping regions with bounding boxes
- **Flexible Cropping**: Configurable padding and automatic region detection
- **Refactored Codebase**: Clean, maintainable code with helper functions to reduce duplication

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

The script will automatically install `python-doctr[torch]` if not already installed, but it's recommended to install from requirements.txt for consistency.

2. (Optional) Install sentence-transformers for semantic similarity scoring:
```bash
pip install sentence-transformers
```

## Usage

### Basic Usage

```bash
python doctr_crop.py <image_path> <prompt> [options]
```

**Simple example:**
```bash
python doctr_crop.py input/test.png "invoice number" --output output/cropped.png
```

**Display results:**
```bash
python doctr_crop.py input/test.png "total amount" --show
```

### Semantic Similarity Scoring

Use semantic scoring for better matching when exact text isn't known:

```bash
python doctr_crop.py input/test.png "customer information" --use-semantic --show
```

**Adjust scoring weights:**
```bash
# Favor semantic similarity over exact text matching
python doctr_crop.py input/test.png "billing address" \
  --use-semantic \
  --text-weight 0.3 \
  --semantic-weight 0.7 \
  --output output/address.png
```

This feature is particularly useful when:
- Search terms don't exactly match the document text
- Looking for conceptually similar content
- Dealing with variations in wording or phrasing

### Multi-term Search

Search for multiple terms and automatically group nearby matches:

```bash
python doctr_crop.py input/test.png "name, address, phone" --output output/cropped.png
```

**Real-world example:**
```bash
python doctr_crop.py form.png "Individual Credit, Joint credit, community property state, business application" --output output/cropped.png
```

This will:
1. Find all occurrences of each term independently
2. Filter low-quality matches (score < 15)
3. Group nearby matches together using spatial clustering
4. Rank groups by relevance score
5. Crop the region containing the best grouped matches

**Example output:**
```
Searching for: 'Individual Credit, Joint credit, community property state, business application'
(Multi-term search: will group nearby matches)
Multi-term search detected: 4 terms
Matches per term: {'Individual Credit': 2, 'Joint credit': 3, 'community property state': 1, 'business application': 1}
Found 2 match(es)

Top matches:
  1. [grouped] Relevance: 47.0 (Score: 100, 2 matches)
      Text: 'joint credit. | Business Application...'
      BBox: (935.25, 193.33984375, 1195.75, 284.921875)
  2. [grouped] Relevance: 46.4 (Score: 100, 5 matches)
      Text: 'Individual Credit | individual creditiny | Joint Credit | joint credit | Community | State...'
      BBox: (296.2109375, 193.33984375, 990.19921875, 284.921875)

Using best grouped match: 2 items grouped together
Texts: joint credit. | Business Application
Bounding box: (935.25, 193.33984375, 1195.75, 284.921875)
Cropping image...
Cropped area: (915, 173, 1215, 304)
```

### Command-line Options

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| `--output` | `-o` | Output path for cropped image | None (auto-generated) |
| `--padding` | `-p` | Padding around the cropped area (pixels) | 30 |
| `--match-mode` | | Text matching mode: `exact` or `contains` | `contains` |
| `--group-distance` | | Maximum distance for grouping matches (pixels) | 250.0 |
| `--group-horizontal-gap` | | Maximum horizontal gap for items in same row (pixels) | 400.0 |
| `--group-vertical-gap` | | Maximum vertical gap for items in same column (pixels) | 60.0 |
| `--show` | | Display the results with matplotlib | False |
| `--show-ocr` | | Display all OCR results with bounding boxes | False |
| `--save-ocr` | | Save OCR visualization to file | None |
| `--split-method` | | Section splitting method: `fixed` or `ocr_lines` | `fixed` |
| `--section-height` | | Height for fixed-height splitting (pixels) | 500 |
| `--min-section-height` | | Minimum height for a valid section (pixels) | 200 |
| `--line-merge-threshold` | | Threshold for merging adjacent OCR lines (pixels) | 40 |
| `--no-split` | | Disable horizontal splitting and use full-image OCR | False |
| `--use-semantic` | | Enable semantic similarity scoring (requires sentence-transformers) | False |
| `--text-weight` | | Weight for text matching score when using semantic scoring (0-1) | 0.5 |
| `--semantic-weight` | | Weight for semantic similarity score when using semantic scoring (0-1) | 0.5 |

### Examples

**Exact match:**
```bash
python doctr_crop.py document.png "Invoice #12345" --match-mode exact --output invoice.png
```

**Multi-term with custom grouping:**
```bash
python doctr_crop.py form.png "first name, last name, email" \
  --group-distance 300 \
  --group-horizontal-gap 500 \
  --output form_fields.png
```

**Complex form field extraction:**
```bash
python doctr_crop.py input/test.png "Individual Credit, Joint credit, community property state, business application" \
  --group-distance 250 \
  --group-horizontal-gap 400 \
  --group-vertical-gap 60 \
  --padding 30 \
  --output output/credit_fields.png \
  --show
```

**Using section splitting for large documents:**
```bash
# Fixed-height sections (good for forms)
python doctr_crop.py input/test.png "residential status, homeowner, rent, family, other" \
  --show --split-method fixed --section-height 500

# OCR-based line detection (best accuracy)
python doctr_crop.py input/test.png "search term" \
  --split-method ocr_lines --line-merge-threshold 10

# Disable splitting for small documents
python doctr_crop.py input/test.png "signature" --no-split --show
```

**Using semantic similarity:**
```bash
# Find conceptually similar content
python doctr_crop.py input/test.png "customer details" \
  --use-semantic \
  --show

# Prioritize semantic similarity
python doctr_crop.py input/test.png "payment information" \
  --use-semantic \
  --text-weight 0.3 \
  --semantic-weight 0.7 \
  --output output/payment.png
```

**View OCR results:**
```bash
python doctr_crop.py document.png --show-ocr --save-ocr ocr_visualization.png
```

**Search and display:**
```bash
python doctr_crop.py input/test.png "payment terms" --show --output output/terms.png
```

## How It Works

### 1. Section Splitting (Optional)

For large documents, the tool can split the image into horizontal sections:

- **Fixed method**: Splits into equal-height chunks (default)
- **OCR lines method**: Uses OCR to detect text lines and create bands

This improves OCR accuracy on large documents by processing smaller regions.

### 2. OCR Processing

- Loads the image (or section) and runs doctr OCR model
- Extracts words with bounding box coordinates
- Handles both normalized (0-1) and pixel coordinates automatically
- Extracts character-level coordinates when available
- Adjusts coordinates back to original image space if using sections

### 3. Text Matching

The matching algorithm uses a multi-tier approach:

1. **Phrase Matching** (highest priority):
   - Exact phrase matches (consecutive words)
   - Phrase contains matches
   - Phrase with gaps (words may not be consecutive)

2. **Grouped Word Matching**:
   - Finds individual words from the prompt
   - Groups nearby words together
   - Filters out common words to reduce false positives

3. **Single Word Matching** (lowest priority):
   - Only used if no phrase matches found
   - Supports exact or contains matching

### 4. Semantic Similarity Scoring (Optional)

When enabled with `--use-semantic`, the tool uses sentence-transformers to:

1. Calculate semantic similarity between search prompt and detected text
2. Combine text matching scores with semantic similarity scores
3. Re-rank matches using hybrid scores

**Hybrid scoring formula:**
```
hybrid_score = (text_weight × text_score) + (semantic_weight × semantic_score)
```

Both scores are in 0-100 range. Default weights are 0.5 each (equal balance).

**Benefits:**
- Finds matches even when exact wording differs
- More robust to variations in phrasing
- Better handles synonyms and related concepts

**Example output:**
```
Top matches with hybrid scoring:
  1. 'Customer Information Section'
     Text: 42.0 | Semantic: 87.3 | Hybrid: 64.7
  2. 'Client Details'
     Text: 35.0 | Semantic: 82.1 | Hybrid: 58.6
```

### 5. Multi-term Search

When multiple comma-separated terms are provided:

1. Finds matches for each term independently
2. Filters low-quality matches (score < 15)
3. Groups nearby matches using spatial clustering:
   - Considers horizontal alignment (same row)
   - Considers vertical alignment (same column)
   - Uses Euclidean distance for proximity
4. Calculates relevance scores based on:
   - Quality ratio (unique prompt words matched)
   - Average and maximum match scores
   - Number of matches in group

### 6. Bounding Box Expansion

For the best match, the tool intelligently expands the bounding box:

- Looks for text to the right of the label (same row) - captures values
- Looks for text below the label (adjacent rows) - captures multi-line content
- Respects image boundaries
- Uses configurable tolerance and distance parameters

### 7. Cropping

- Uses the expanded bounding box of the best match (or grouped matches)
- Adds configurable padding around the region
- Ensures coordinates stay within image bounds
- Returns both the cropped image and metadata

## Match Types and Scores

The script assigns different scores based on match quality:

| Match Type | Score | Description |
|------------|-------|-------------|
| `phrase_exact` | 100 | Exact phrase match (consecutive words) |
| `phrase_contains` | 80 | Phrase contains prompt or vice versa |
| `phrase_gapped` | 70 | All prompt words found in order with gaps |
| `phrase_grouped` | 60-70 | Multiple prompt words grouped together |
| `word` (exact) | 50 | Exact single word match |
| `word` (contains) | 30-40 | Single word contains prompt |

### Relevance Scoring (Multi-term Search)

For multi-term searches, groups are ranked by a relevance score calculated as:

```
relevance = (unique_terms_matched × 50) + (quality_ratio × 30) + (avg_score × 0.15) + (max_score × 0.05)
```

**Components:**
- **Unique terms matched** (50 points per term): Most important factor - prioritizes groups that match more unique search terms
- **Quality ratio** (up to 30 points): Ratio of unique prompt words to total matches (fewer false positives = higher score)
- **Average score** (up to 15 points): Average match quality in the group
- **Maximum score** (up to 5 points): Best individual match score in the group

**Bonuses:**
- +20 points if 2+ unique terms matched
- +30 additional points if 3+ unique terms matched
- +40 additional points if 4+ unique terms matched

**Example:** A group matching 2 unique terms with high quality will score around 120-150, while a group matching 4 unique terms can score 250+.

## Output

The script provides detailed console output and optional visualizations:

### Console Output

**OCR Statistics:**
```
Processing image: input/test.png
Loading doctr OCR model...
Model loaded!
Performing OCR...

Extracted 245 words
Extracted 1234 characters

Full text preview:
[First 500 characters of extracted text]...
```

**Match Results:**
- For single-term searches: Shows match type, score, text, and bounding box
- For multi-term searches: Shows:
  - Number of terms detected
  - Matches per term
  - Top matches with relevance scores, match counts, and combined text
  - Selected match details
- For semantic searches: Shows text score, semantic score, and hybrid score for top matches

**Cropping Information:**
```
Using best grouped match: 2 items grouped together
Texts: joint credit. | Business Application
Bounding box: (935.25, 193.33984375, 1195.75, 284.921875)
Cropping image...
Cropped area: (915, 173, 1215, 304)

============================================================
Processing Times:
  OCR: 2.45s
  Matching: 0.12s
  Cropping: 0.01s
  Total: 2.58s
============================================================

Saved cropped image to: output/cropped.png
```

### Cropped Image

- Saved as PNG image (if `--output` specified)
- Contains the matched region with configurable padding
- Preserves original image quality

### Visualization

When using `--show` or `--show-ocr`:
- **Original image** with highlighted regions (red box for selected match, orange boxes for grouped matches)
- **Cropped result** showing the extracted region
- **OCR bounding boxes** (if `--show-ocr`) showing all detected words

## Tips for Best Results

1. **Use specific prompts**: More specific text yields better matches
   - Good: "Invoice Number", "Total Amount Due"
   - Less ideal: "number", "amount"

2. **Multi-term for forms**: Use comma-separated terms for form fields
   - Example: "first name, last name, date of birth"

3. **Try semantic scoring for fuzzy matches**: When exact text isn't known
   ```bash
   --use-semantic --semantic-weight 0.7
   ```

4. **Choose the right split method**:
   - **`--split-method fixed`**: Best for structured forms with regular layout (default)
   - **`--split-method ocr_lines`**: Best accuracy, uses OCR to detect text lines
   - **`--no-split`**: Use for small documents or single-section pages

5. **Adjust grouping parameters**: For documents with:
   - Wide spacing: Increase `--group-horizontal-gap`
   - Tall forms: Increase `--group-vertical-gap`
   - Scattered fields: Increase `--group-distance`

6. **Use exact mode for precise matches**: When you know the exact text format
   ```bash
   --match-mode exact
   ```

7. **Visualize OCR first**: Use `--show-ocr` to understand how text is detected
   ```bash
   python doctr_crop.py input/test.png --show-ocr
   ```

8. **Adjust semantic weights**: For different matching priorities
   - Exact text priority: `--text-weight 0.8 --semantic-weight 0.2`
   - Semantic priority: `--text-weight 0.3 --semantic-weight 0.7`
   - Balanced (default): `--text-weight 0.5 --semantic-weight 0.5`

## Limitations

- OCR quality depends on image quality and text clarity
- Very small text or poor contrast may not be detected accurately
- Grouping parameters may need tuning for different document layouts
- The script uses the best match (highest score) - you may need to adjust if multiple regions match
- Semantic similarity requires `sentence-transformers` library (optional dependency)

## Code Architecture

The codebase has been refactored for maintainability and reduced duplication:

### Helper Functions

The following helper functions reduce code duplication and improve testability:

- **`_merge_bboxes(bboxes)`**: Merges multiple bounding boxes into one encompassing box
- **`_get_phrase_bbox(words, start_idx, count)`**: Gets bbox for consecutive words  
- **`_extract_unique_search_terms(matches)`**: Extracts unique search terms from matches
- **`_merge_group_pair(group1, group2)`**: Merges two match groups into one
- **`_recalculate_relevance(groups)`**: Recalculates relevance scores for groups
- **`_adjust_match_coordinates(match, offset)`**: Adjusts coordinates from section to image space
- **`_get_ocr_result_for_expansion(args, ocr_result, image_path)`**: Gets OCR result for bbox expansion

### Main Processing Functions

- **`extract_text_with_coordinates()`**: OCR processing with coordinate extraction
- **`find_matching_areas()`**: Text matching with multiple strategies
- **`find_matching_areas_with_semantic()`**: Enhanced matching with semantic similarity
- **`calculate_semantic_similarity()`**: Computes semantic similarity between texts
- **`calculate_hybrid_score()`**: Combines text and semantic scores
- **`group_nearby_matches()`**: Spatial clustering of matches
- **`detect_horizontal_sections()`**: Section splitting with multiple methods
- **`expand_bbox_for_values()`**: Intelligent bbox expansion for labels and values
- **`crop_image_area()`**: Image cropping with padding

## Requirements

- Python 3.7+
- Pillow (PIL)
- NumPy
- Matplotlib
- python-doctr[torch] (auto-installed if missing)
- sentence-transformers (optional, for semantic similarity)

## Project Structure

```
crop-image/
├── doctr_crop.py          # Main script
├── requirements.txt       # Dependencies
├── input/                 # Sample/test images
└── output/                # Generated output (gitignored)
```

### Directory Details

- **`doctr_crop.py`**: The main document cropping tool with full CLI support
- **`input/`**: Contains sample and test images (test.png, test2.png, test3.png)
- **`output/`**: Generated output files (cropped images, OCR visualizations, etc.)

