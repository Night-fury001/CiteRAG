"""Structure-aware chunking for PDFs and source code.

PDF chunks never cross a page boundary, so every chunk carries exactly
one 1-indexed page number. Code chunks use a 60-line sliding window with
12 lines of overlap and 1-indexed inclusive line ranges.
"""

PDF_CHUNK_CHARS = 1200
PDF_OVERLAP_CHARS = 200
CODE_CHUNK_LINES = 60
CODE_OVERLAP_LINES = 12


def chunk_pdf_page(page_text, page_number):
    """Split one PDF page into overlapping chunks tagged with its page."""
    chunks = []
    start = 0
    while start < len(page_text):
        piece = page_text[start:start + PDF_CHUNK_CHARS].strip()
        if piece:
            chunks.append({"content": piece, "page_number": page_number})
        if start + PDF_CHUNK_CHARS >= len(page_text):
            break
        start += PDF_CHUNK_CHARS - PDF_OVERLAP_CHARS
    return chunks


def chunk_code_file(lines, file_path):
    """Split a code file into 60-line windows with exact line ranges."""
    chunks = []
    step = CODE_CHUNK_LINES - CODE_OVERLAP_LINES
    start = 0
    while start < len(lines):
        end = min(start + CODE_CHUNK_LINES, len(lines))
        chunks.append({
            "content": "\n".join(lines[start:end]),
            "file_path": file_path,
            "start_line": start + 1,
            "end_line": end,
        })
        if end >= len(lines):
            break
        start += step
    return chunks
