# Document Cropping with Mindee's doctr

A powerful document cropping tool that uses [Mindee's doctr](https://github.com/mindee/doctr) library to extract text with precise coordinates, find areas matching a search prompt, and intelligently crop document regions.

## Features

- **OCR with Precise Coordinates**: Extracts text with character-level and word-level bounding box coordinates
- **Intelligent Text Matching**: Multiple matching strategies (exact, contains) with phrase detection
- **Multi-term Search**: Search for multiple comma-separated terms and automatically group nearby matches
- **Smart Grouping**: Groups nearby matches together to form complete regions (useful for form fields, tables, etc.)
- **Relevance Scoring**: Advanced scoring system to rank matches by quality and relevance
- **Visualization**: Visualize OCR results and cropping regions with bounding boxes
- **Flexible Cropping**: Configurable padding and automatic region detection

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd crop-image
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

The script will automatically install `python-doctr[torch]` if not already installed, but it's recommended to install from requirements.txt for consistency.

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
| `--output` | `-o` | Output path for cropped image | None (display only) |
| `--padding` | `-p` | Padding around the cropped area (pixels) | 30 |
| `--match-mode` | | Text matching mode: `exact` or `contains` | `contains` |
| `--group-distance` | | Maximum distance for grouping matches (pixels) | 250.0 |
| `--group-horizontal-gap` | | Maximum horizontal gap for items in same row (pixels) | 400.0 |
| `--group-vertical-gap` | | Maximum vertical gap for items in same column (pixels) | 60.0 |
| `--show` | | Display the results with matplotlib | False |
| `--show-ocr` | | Display all OCR results with bounding boxes | False |
| `--save-ocr` | | Save OCR visualization to file | None |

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

**View OCR results:**
```bash
python doctr_crop.py document.png --show-ocr --save-ocr ocr_visualization.png
```

**Search and display:**
```bash
python doctr_crop.py input/test.png "payment terms" --show --output output/terms.png
```

## How It Works

### 1. OCR Processing

- Loads the image and runs doctr OCR model
- Extracts words with bounding box coordinates
- Handles both normalized (0-1) and pixel coordinates automatically
- Extracts character-level coordinates when available

### 2. Text Matching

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

### 3. Multi-term Search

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

### 4. Cropping

- Uses the bounding box of the best match (or grouped matches)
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

3. **Adjust grouping parameters**: For documents with:
   - Wide spacing: Increase `--group-horizontal-gap`
   - Tall forms: Increase `--group-vertical-gap`
   - Scattered fields: Increase `--group-distance`

4. **Use exact mode for precise matches**: When you know the exact text format
   ```bash
   --match-mode exact
   ```

5. **Visualize OCR first**: Use `--show-ocr` to understand how text is detected
   ```bash
   python doctr_crop.py input/test.png --show-ocr
   ```

## Limitations

- OCR quality depends on image quality and text clarity
- Very small text or poor contrast may not be detected accurately
- Grouping parameters may need tuning for different document layouts
- The script uses the best match (highest score) - you may need to adjust if multiple regions match

## Requirements

- Python 3.7+
- Pillow (PIL)
- NumPy
- Matplotlib
- python-doctr[torch] (auto-installed if missing)

## Project Structure

```
crop-image/
├── doctr_crop.py          # Main script
├── requirements.txt       # Dependencies
├── input/                 # Sample/test images
├── examples/              # Example scripts
└── output/                # Generated output (gitignored)
```

### Directory Details

- **`doctr_crop.py`**: The main document cropping tool with full CLI support
- **`input/`**: Contains sample and test images (test.png, test2.png, test3.png)
- **`examples/`**: Example scripts demonstrating different document processing approaches
  - `doctr_example.py` - Simple doctr usage example
  - `a.py` - Deepdoctection example
  - `doclayout_yolo_demo.py` - YOLO layout detection demo
  - `archive/` - Old versions of scripts
- **`output/`**: Generated output files (cropped images, OCR visualizations, etc.)

## Additional Examples

Example scripts demonstrating different document processing approaches are available in the `examples/` directory:

- **`examples/doctr_example.py`** - Simple doctr OCR usage example
- **`examples/a.py`** - Deepdoctection library example (requires `deepdoctection` package)
- **`examples/doclayout_yolo_demo.py`** - YOLO-based layout detection demo (requires `doclayout-yolo` package)

See `examples/README.md` for more details on running these examples.

## License

This script uses Mindee's doctr library. Please refer to their license for usage terms.

