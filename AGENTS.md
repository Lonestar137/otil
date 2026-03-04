# Agent Guidelines for otil

This document provides guidelines for AI coding agents working on the `otil` codebase.

## Project Overview

**otil** is a Python CLI application that formats and organizes notes using Ollama and Langchain. It has two main modes:

1. **Note-taking mode**: Opens an editor, processes notes with an LLM, and saves them in structured formats (YAML, JSON, Markdown, TXT) with intelligent file management.
2. **Question-answering mode**: Uses `--ask` flag to query your existing notes. The LLM selects relevant files, reads them, determines if additional files are needed, and provides an answer based on the content.

## Build & Development Commands

### Setup
```bash
# Create virtual environment
uv venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

# Install in editable mode
uv pip install -e .

# Verify installation
otil --help
python3 -m py_compile src/otil/cli.py
```

### Running
```bash
# Run CLI (create/edit notes)
otil

# Run directly with Python
python -m otil.cli

# Ask questions about your notes
otil --ask "How do I enable OpenCL?"
```

### Testing
```bash
# No formal test suite yet - manual testing required
# Test basic functionality
echo "test note" | otil --no-editor -m llama3.2

# Test with different models
otil -m gemma3:4b

# Test different formats
otil -f md "test markdown note"

# Test editing existing notes
otil --edit test-note.yaml

# Test question-answering
otil --ask "What GPU configuration do I have?" -m llama3.2
```

### Linting/Type Checking
```bash
# No formal linting configured - verify Python syntax
python3 -m py_compile src/otil/cli.py
python3 -m py_compile src/otil/__init__.py

# Check imports
python -c "from otil.cli import main"
```

## Code Style Guidelines

### Imports
- Group imports: stdlib → third-party → local
- Use absolute imports from package root
- Order alphabetically within groups
- Example from `cli.py`:
```python
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import click
import yaml
from langchain_ollama import ChatOllama
from platformdirs import user_data_dir
from rich.console import Console
```

### Formatting
- **Indentation**: 4 spaces (no tabs)
- **Line length**: Pragmatic (most lines < 100 chars, some longer prompts acceptable)
- **Strings**: Double quotes `"` preferred
- **Function spacing**: Two blank lines between top-level functions

### Type Hints
- Use type hints for function signatures (required for Python 3.14+)
- Use `Optional[T]` for nullable values
- Use `list[dict]` (modern syntax, not `List[Dict]`)
- Example:
```python
def determine_filename(model: ChatOllama, user_text: str, existing_files: list[dict]) -> tuple[Optional[str], Optional[str]]:
```

### Naming Conventions
- **Functions/variables**: `snake_case` (e.g., `format_notes`, `user_text`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `DEFAULT_FORMAT`, `NOTES_DIR`)
- **Classes**: `PascalCase` (not used yet in this codebase)
- **Booleans**: Use question form (e.g., `is_flag`, `no_editor`)

### Error Handling
- Use try/except blocks for I/O operations
- Fail gracefully with user-friendly messages
- Example from `open_editor()`:
```python
try:
    os.unlink(temp_path)
except FileNotFoundError:
    pass
```
- Use `sys.exit(0)` for graceful exits, `sys.exit(1)` for errors
- Display error messages with `click.echo()` before exiting

### CLI Conventions
- Use Click library for CLI interface
- Support both interactive (editor) and non-interactive (stdin/args) modes
- Provide clear help text for all options
- Echo important info to user (editor, model, notes directory)

## Architecture & Patterns

### Core Flow (Note-taking Mode)
```
open_editor() → format_notes() → determine_filename() → save_note()
                    ↓                   ↓
            build_format_prompt()   check_relevance() + generate_filename()
```

### Question-Answering Flow
```
ask_question() → select_relevant_files() → read files → check_need_more_files() 
                                                              ↓
                                                    (optionally read more files)
                                                              ↓
                                                       answer_question()
```

### LLM Interaction
- Use template-based prompts with explicit structure examples
- Strip code blocks (` ```yaml `) from LLM responses
- Use `HumanMessage` from langchain_core for prompts
- Keep prompts strict and unambiguous to reduce hallucination

### File Management
- Use `platformdirs.user_data_dir()` for cross-platform storage
- Store in `~/.local/share/otil` (Linux), `~/Library/Application Support/otil` (macOS)
- Support multiple formats: `.yaml`, `.yml`, `.json`, `.md`, `.txt`
- Use `Path` objects from `pathlib` for file operations

### Merging Strategy
- Check relevance first with strict topic matching
- Only merge if notes are about the EXACT same topic
- Use namespaces in YAML to separate distinct subtopics
- Avoid duplicate sections when merging

## Important Notes

### Dependencies
- **Python**: Requires 3.14+ (per pyproject.toml)
- **Build**: Uses `uv_build` as build backend
- **Key packages**: click, langchain, langchain-ollama, platformdirs, pyyaml, rich

### External Requirements
- **Ollama**: Must be running with appropriate model (llama3.2, gemma3:4b, etc.)
- **Editor**: Respects `$EDITOR` or `$VISUAL` environment variables (defaults to nano)

### Known Limitations
- No formal test suite - manual testing required
- No validation of YAML syntax before saving
- No token limit handling for large merges
- Models may occasionally not follow format templates perfectly

## When Making Changes

1. **Always test manually** after changes (no automated tests)
2. **Verify with multiple models** (llama3.2 and gemma3:4b minimum)
3. **Test both interactive and non-interactive modes**
4. **Check YAML validity** if modifying format prompts
5. **Ensure cross-platform compatibility** (use Path, platformdirs)

## Future Improvements to Consider

- Add pytest test suite
- Add YAML validation before saving
- Implement note search/list functionality
- Add configuration file support
- Better error handling for Ollama connection issues
- Progress indicators for long AI operations
- Diff view when merging notes
