import os
import sys
import tempfile
import subprocess
from pathlib import Path
from typing import Optional

import click
import yaml
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from platformdirs import user_data_dir
from rich.console import Console
from rich.syntax import Syntax

DEFAULT_FORMAT = "yaml"
NOTES_DIR = user_data_dir("otil", "otil")
console = Console()


def get_editor() -> str:
    return os.environ.get("EDITOR", os.environ.get("VISUAL", "nano"))


def open_editor(content: str = "", file_format: str = "txt") -> Optional[str]:
    editor = get_editor()
    
    ext = file_format if file_format in ["yaml", "yml", "json", "md", "txt"] else "txt"
    suffix = f".{ext}"
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
        f.write(content)
        temp_path = f.name
    
    try:
        subprocess.call([editor, temp_path])
        
        with open(temp_path, "r") as f:
            return f.read()
    except KeyboardInterrupt:
        return None
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass


def get_notes_dir() -> Path:
    notes_dir = Path(NOTES_DIR)
    notes_dir.mkdir(parents=True, exist_ok=True)
    return notes_dir


def list_existing_files(notes_dir: Path) -> list[dict]:
    files = []
    if notes_dir.exists():
        for f in notes_dir.iterdir():
            if f.is_file() and f.suffix in [".yaml", ".yml", ".json", ".md", ".txt"]:
                files.append({
                    "name": f.stem,
                    "path": str(f),
                    "extension": f.suffix
                })
    return files


def get_model(model_name: str = "llama3.2") -> ChatOllama:
    return ChatOllama(model=model_name)


def build_format_prompt(user_text: str, file_format: str, existing_files: list[dict], 
                        existing_content: Optional[str] = None) -> str:
    yaml_template = """```yaml
# Example YAML format - BE CONCISE
topic: Main Topic
description: 3-5 word summary
keywords:
  - keyword1
  - keyword2
notes: Key action or verification step
code_snippet: |
  hardware.amdgpu.opencl.enable = true;
```"""
    
    prompt = f"""Format these notes into {file_format.upper()}.

CRITICAL RULES:
- BE EXTREMELY CONCISE - no full sentences unless absolutely necessary
- description: 3-5 words maximum (e.g., "Enable OpenCL via ROCM")
- keywords: 2-4 relevant technical terms
- notes: Only essential action items or verification steps (1 short line)
- code_snippet: Preserve code/commands/config using literal block syntax (|)
- Include ONLY fields that add value - omit concepts field unless defining technical terms
- Do NOT use backticks in YAML - use plain text only
- Output ONLY the formatted YAML - no explanations, no markdown code blocks

"""
    
    if file_format.lower() in ["yaml", "yml"]:
        prompt += f"""YAML FORMAT EXAMPLE:
{yaml_template}

"""
    
    if existing_content:
        prompt += f"""EXISTING CONTENT (merge with new notes, keep the same structure):
{existing_content}

"""

    prompt += f"""NOTES TO FORMAT:
{user_text}

{file_format.upper()} OUTPUT:"""
    
    return prompt


def check_relevance(model: ChatOllama, user_text: str, existing_files: list[dict]) -> tuple[Optional[str], Optional[str]]:
    """Check if new notes should be merged with an existing file based on content similarity."""
    if not existing_files:
        return None, None
    
    # Read first 500 chars of each file to understand content
    files_with_content = []
    for f in existing_files:
        try:
            with open(f["path"], "r") as file:
                preview = file.read(500)  # First 500 chars
                files_with_content.append(f"- {f['name']}: {preview[:200]}...")
        except Exception:
            files_with_content.append(f"- {f['name']}: (unable to read)")
    
    files_description = "\n".join(files_with_content)
    
    prompt = f"""Check if these new notes should be merged with ANY existing file.

EXISTING FILES (with content preview):
{files_description}

NEW NOTES:
{user_text}

STRICT RULES:
- Only say RELEVANT if notes are about THE EXACT SAME specific topic
- Dual monitor setup is NOT relevant to OpenCL/ROCM
- Docker Compose is NOT relevant to GPU/graphics
- NixOS display config is NOT relevant to Docker containers
- When in doubt, say NO (better to create new file than merge incorrectly)

Respond with EXACTLY ONE line:
RELEVANT:<exact-filename> - if about the SAME specific topic
NO - if different topic or unsure
"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()
    
    if content.startswith("RELEVANT:"):
        filename = content.split(":", 1)[1].strip()
        filename = Path(filename).stem
        for f in existing_files:
            if f["name"] == filename or filename in f["name"] or f["name"] in filename:
                return f["name"], f["path"]
    
    return None, None


def generate_filename(model: ChatOllama, user_text: str) -> str:
    prompt = f"""Create a short descriptive filename for these notes.

NOTES:
{user_text}

Rules:
- Use 2-4 words that capture the main topic
- Use kebab-case (lowercase with hyphens)
- Be specific and descriptive

Respond with EXACTLY ONE line in this format:
NEW:<your-filename-here>
"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()
    
    if content.startswith("NEW:"):
        filename = content.split(":", 1)[1].strip()
        filename = filename.lower().replace(" ", "-")
        filename = "".join(c if c.isalnum() or c == "-" else "_" for c in filename)
        return filename
    
    return extract_keywords_filename(user_text)


def determine_filename(model: ChatOllama, user_text: str, existing_files: list[dict]) -> tuple[Optional[str], Optional[str]]:
    if not user_text.strip():
        return "notes", None
    
    relevant_file, relevant_path = check_relevance(model, user_text, existing_files)
    if relevant_path:
        return relevant_file, relevant_path
    
    new_filename = generate_filename(model, user_text)
    return new_filename, None


def extract_keywords_filename(text: str) -> str:
    """Fallback function to extract filename from text when LLM fails."""
    import re
    text = text.strip()
    lines = text.split("\n")
    first_line = lines[0] if lines else text
    
    # Only look for Python/code function definitions
    code_patterns = [
        r'def\s+(\w+)',
        r'class\s+(\w+)',
        r'async\s+def\s+(\w+)',
    ]
    
    keywords = []
    for pattern in code_patterns:
        matches = re.findall(pattern, first_line, re.IGNORECASE)
        keywords.extend(matches)
    
    # If no code patterns found, extract meaningful words from first line
    if not keywords:
        # Filter out common words
        words = re.findall(r'\b[a-zA-Z]{4,}\b', first_line)  # 4+ chars
        stopwords = {'this', 'that', 'with', 'from', 'have', 'were', 'been', 'have', 'does'}
        keywords = [w for w in words if w.lower() not in stopwords][:3]
    
    if not keywords:
        return "notes"
    
    filename = "-".join(keywords[:3]).lower()
    return filename


def read_existing_content(filepath: str) -> str:
    try:
        with open(filepath, "r") as f:
            return f.read()
    except Exception:
        return ""


def format_notes(model: ChatOllama, user_text: str, file_format: str, 
                 existing_files: list[dict], existing_content: Optional[str] = None,
                 original_filename: Optional[str] = None) -> tuple[str, str]:
    prompt = build_format_prompt(user_text, file_format, existing_files, existing_content)
    
    response = model.invoke([HumanMessage(content=prompt)])
    formatted_content = response.content.strip()
    
    if file_format.lower() in ["yaml", "yml"]:
        if "```yaml" in formatted_content:
            formatted_content = formatted_content.split("```yaml")[1].split("```")[0]
        elif "```yml" in formatted_content:
            formatted_content = formatted_content.split("```yml")[1].split("```")[0]
        elif "```" in formatted_content:
            formatted_content = formatted_content.split("```")[1].split("```")[0]
        formatted_content = formatted_content.strip()
    
    if original_filename:
        filename = original_filename
        relevant_path = str(Path(NOTES_DIR) / f"{original_filename}.{file_format}")
    else:
        filename, relevant_path = determine_filename(model, user_text, existing_files)
        if not filename:
            filename = extract_keywords_filename(user_text)
    
    if relevant_path:
        existing_content = read_existing_content(relevant_path)
        if existing_content:
            merge_prompt = f"""Merge these two sets of notes into ONE coherent {file_format.upper()} document.

CRITICAL RULES FOR MERGING:
1. Do NOT duplicate sections - merge them properly
2. If topics are related: merge keywords, concepts, and code_snippets into single sections
3. If topics are distinct: use namespaces to separate them (e.g., graphics_acceleration, opencl_setup)
4. Combine related keywords into one keywords list
5. Combine related concepts into one concepts list
6. Keep code_snippets organized by subtopic
7. Output ONLY the merged YAML - no explanations

EXISTING NOTES:
{existing_content}

NEW NOTES:
{formatted_content}

MERGED OUTPUT (single YAML document):"""
            response = model.invoke([HumanMessage(content=merge_prompt)])
            formatted_content = response.content.strip()
            
            if file_format.lower() in ["yaml", "yml"]:
                if "```yaml" in formatted_content:
                    formatted_content = formatted_content.split("```yaml")[1].split("```")[0]
                elif "```yml" in formatted_content:
                    formatted_content = formatted_content.split("```yml")[1].split("```")[0]
                elif "```" in formatted_content:
                    formatted_content = formatted_content.split("```")[1].split("```")[0]
                formatted_content = formatted_content.strip()
    
    return filename, formatted_content


def save_note(filename: str, content: str, file_format: str, notes_dir: Path) -> Path:
    if not filename.endswith(f".{file_format}"):
        filename = f"{filename}.{file_format}"
    
    filepath = notes_dir / filename
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, "w") as f:
        f.write(content)
    
    return filepath


def select_relevant_files(model: ChatOllama, question: str, existing_files: list[dict]) -> list[str]:
    """Select files relevant to the question based on filenames."""
    if not existing_files:
        return []
    
    files_list = "\n".join([f"- {f['name']}" for f in existing_files])
    
    prompt = f"""Given this question, which files might contain relevant information?

QUESTION:
{question}

AVAILABLE FILES:
{files_list}

Select ALL files that might be relevant to answering this question.
Respond with filenames only, one per line, or "NONE" if no files are relevant.

Example response:
opencl-amdgpu-support
dual-monitor-setup
"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()
    
    if content.upper() == "NONE":
        return []
    
    # Parse filenames from response
    selected = []
    for line in content.split("\n"):
        line = line.strip().strip("-").strip()
        if line and line.upper() != "NONE":
            # Match against existing files
            for f in existing_files:
                if f["name"] in line or line in f["name"]:
                    if f["name"] not in selected:
                        selected.append(f["name"])
                    break
    
    return selected


def check_need_more_files(model: ChatOllama, question: str, read_files: dict[str, str], 
                           remaining_files: list[dict]) -> list[str]:
    """Ask LLM if it needs more files after reading initial set."""
    if not remaining_files:
        return []
    
    files_content = "\n\n".join([f"=== {name} ===\n{content}" for name, content in read_files.items()])
    remaining_list = "\n".join([f"- {f['name']}" for f in remaining_files])
    
    prompt = f"""Based on the files you've read, do you need any additional files to answer this question?

QUESTION:
{question}

FILES ALREADY READ:
{files_content}

REMAINING AVAILABLE FILES:
{remaining_list}

If you need more files to give a complete answer, list their names (one per line).
If you have enough information, respond with "NONE".

Response:"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()
    
    if content.upper() == "NONE":
        return []
    
    # Parse additional filenames
    additional = []
    for line in content.split("\n"):
        line = line.strip().strip("-").strip()
        if line and line.upper() != "NONE":
            for f in remaining_files:
                if f["name"] in line or line in f["name"]:
                    if f["name"] not in additional:
                        additional.append(f["name"])
                    break
    
    return additional


def answer_question(model: ChatOllama, question: str, files_content: dict[str, str]) -> str:
    """Generate answer based on question and file contents."""
    if not files_content:
        return "No relevant notes found to answer your question."
    
    files_text = "\n\n".join([f"=== {name} ===\n{content}" for name, content in files_content.items()])
    
    prompt = f"""Answer this question based on the notes provided.

QUESTION:
{question}

RELEVANT NOTES:
{files_text}

Provide a clear, concise answer. If the notes don't contain enough information, say so.

ANSWER:"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


def ask_question(model_name: str, question: str):
    """Main function to handle question-answering workflow."""
    notes_dir = get_notes_dir()
    existing_files = list_existing_files(notes_dir)
    
    if not existing_files:
        click.echo("No notes found in your notes directory.")
        return
    
    model = get_model(model_name)
    
    # Step 1: Select relevant files
    click.echo("Analyzing available notes...")
    selected_filenames = select_relevant_files(model, question, existing_files)
    
    if not selected_filenames:
        click.echo("No relevant notes found for your question.")
        return
    
    click.echo(f"Found {len(selected_filenames)} potentially relevant file(s):")
    for name in selected_filenames:
        click.echo(f"  - {name}")
    click.echo()
    
    # Step 2: Read selected files
    read_files = {}
    selected_paths = {f["name"]: f["path"] for f in existing_files if f["name"] in selected_filenames}
    
    for name, path in selected_paths.items():
        try:
            with open(path, "r") as f:
                read_files[name] = f.read()
        except Exception as e:
            click.echo(f"Warning: Could not read {name}: {e}")
    
    # Step 3: Check if more files are needed
    remaining_files = [f for f in existing_files if f["name"] not in selected_filenames]
    if remaining_files:
        click.echo("Checking if additional files are needed...")
        additional_filenames = check_need_more_files(model, question, read_files, remaining_files)
        
        if additional_filenames:
            click.echo(f"Reading {len(additional_filenames)} additional file(s):")
            for name in additional_filenames:
                click.echo(f"  - {name}")
                # Find and read additional files
                for f in remaining_files:
                    if f["name"] == name:
                        try:
                            with open(f["path"], "r") as file:
                                read_files[name] = file.read()
                        except Exception as e:
                            click.echo(f"Warning: Could not read {name}: {e}")
                        break
            click.echo()
    
    # Step 4: Generate answer
    click.echo("Generating answer...\n")
    answer = answer_question(model, question, read_files)
    
    # Display answer with formatting
    console.print(f"[bold cyan]Question:[/bold cyan] {question}\n")
    console.print(f"[bold green]Answer:[/bold green]\n{answer}")
    console.print(f"\n[dim]Based on {len(read_files)} note(s)[/dim]")


@click.command()
@click.option("--model", "-m", default="llama3.2", help="Ollama model to use")
@click.option("--format", "-f", "file_format", default=DEFAULT_FORMAT, help="Output format (yaml, json, md, txt)")
@click.option("--edit", "-e", is_flag=True, help="Edit existing notes instead of creating new ones")
@click.option("--no-editor", is_flag=True, help="Skip editor, read from stdin or use arguments")
@click.option("--ask", "-a", is_flag=True, help="Ask a question about your notes")
@click.argument("text", required=False)
def main(model: str, file_format: str, edit: bool, no_editor: bool, ask: bool, text: Optional[str]):
    """Otil - AI-powered note taking CLI
    
    Usage: 
        otil                          # Open editor for new note
        otil --no-editor < file.txt   # Read note from stdin
        otil --no-editor "text"       # Create note from argument
        otil --ask "your question"    # Ask a question about your notes
        otil --edit filename.yaml     # Edit existing note
    """
    
    # Handle question mode
    if ask:
        if not text:
            click.echo("Error: --ask requires a question")
            click.echo("Usage: otil --ask \"your question here\"")
            sys.exit(1)
        
        click.echo(f"Notes directory: {NOTES_DIR}")
        click.echo(f"Model: {model}")
        click.echo()
        
        ask_question(model, text)
        return
    
    # Handle note-taking mode (existing functionality)
    filename = text  # In non-ask mode, text argument is treated as filename
    
    click.echo(f"Using editor: {get_editor()}")
    click.echo(f"Notes directory: {NOTES_DIR}")
    click.echo(f"Model: {model}")
    click.echo(f"Format: {file_format}")
    click.echo()
    
    if no_editor:
        existing_content = None
        if edit and filename:
            filepath = Path(NOTES_DIR) / filename
            if filepath.exists():
                with open(filepath, "r") as f:
                    existing_content = f.read()
                click.echo(f"Editing existing note: {filename}")
        
        if not sys.stdin.isatty():
            user_text = sys.stdin.read()
        elif len(sys.argv) > 1 and sys.argv[1] != "--no-editor":
            user_text = " ".join([a for a in sys.argv[1:] if not a.startswith("-")])
        else:
            click.echo("Error: --no-editor requires either piped input or text arguments")
            sys.exit(1)
        
        if existing_content:
            user_text = f"EXISTING:\n{existing_content}\n\nNEW:\n{user_text}"
    elif edit and filename:
        filepath = Path(NOTES_DIR) / filename
        if filepath.exists():
            with open(filepath, "r") as f:
                existing_content = f.read()
            click.echo("Opening existing note for editing...")
            user_text = open_editor(existing_content, file_format)
        else:
            click.echo(f"File {filename} not found. Creating new note...")
            user_text = open_editor("", file_format)
    else:
        click.echo("Opening editor for new note...")
        user_text = open_editor("", file_format)
    
    if not user_text or not user_text.strip():
        click.echo("No content entered. Exiting.")
        sys.exit(0)
    
    notes_dir = get_notes_dir()
    existing_files = list_existing_files(notes_dir)
    
    original_filename = None
    if edit and filename:
        original_filename = Path(filename).stem
    
    click.echo("Processing notes with AI...")
    model_instance = get_model(model)
    
    final_filename, formatted_content = format_notes(
        model_instance, user_text, file_format, existing_files,
        original_filename=original_filename
    )
    
    output_path = save_note(final_filename, formatted_content, file_format, notes_dir)
    
    click.echo(f"\nNote saved to: {output_path}")
    click.echo()
    
    # Display the formatted note with syntax highlighting
    lexer = "yaml" if file_format.lower() in ["yaml", "yml"] else file_format.lower()
    syntax = Syntax(formatted_content, lexer, theme="monokai", line_numbers=True)
    console.print(syntax)


if __name__ == "__main__":
    main()
