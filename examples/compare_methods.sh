#!/bin/bash

echo "=========================================="
echo "COMPARISON: Different Split/Match Methods"
echo "=========================================="
echo ""

# Test 1: Fixed split + Section-based OCR (OLD - WRONG RESULT)
echo "1. FIXED SPLIT + SECTION OCR (original behavior)"
echo "   - Splits image into 4 fixed sections"
echo "   - Runs OCR on each section separately"
echo "   - Problem: Text gets fragmented"
echo ""
python doctr_crop.py input/test5.png "Sales and use tax computation" --split-method fixed 2>&1 | grep -E "(Section|match|Score|Relevance|Total:)"
echo ""

# Test 2: OCR Lines split + Full OCR (SLOW)
echo "2. OCR_LINES SPLIT + FULL OCR (slow but accurate)"
echo "   - Uses OCR to detect lines (1 section)"
echo "   - Runs OCR on full image"
echo "   - Result: Accurate but slow (18s)"
echo ""
python doctr_crop.py input/test5.png "Sales and use tax computation" --split-method ocr_lines 2>&1 | grep -E "(Section|match|Score|Relevance|Total:)"
echo ""

# Test 3: Fixed split + Full-image OCR (NEW - BEST)
echo "3. FIXED SPLIT + FULL-IMAGE OCR (NEW - best of both worlds)"
echo "   - Splits image into 4 fixed sections (for visualization)"
echo "   - Runs OCR on FULL image (avoids fragmentation)"
echo "   - Result: Accurate AND fast (8.8s)"
echo ""
python doctr_crop.py input/test5.png "Sales and use tax computation" --split-method fixed --full-image-ocr 2>&1 | grep -E "(Section|match|Score|Relevance|Total:)"
echo ""

echo "=========================================="
echo "SUMMARY:"
echo "  Method 1 (fixed + section OCR):    WRONG RESULT (TAX | USE)"
echo "  Method 2 (ocr_lines + full OCR):   CORRECT (18s)"
echo "  Method 3 (fixed + full-image-ocr): CORRECT (8.8s) ✓ BEST"
echo "=========================================="
