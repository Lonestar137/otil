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

DEFAULT_FORMAT = "yaml"
NOTES_DIR = user_data_dir("otil", "otil")


def get_editor() -> str:
    return os.environ.get("EDITOR", os.environ.get("VISUAL", "nano"))


def open_editor(content: str = "") -> str:
    editor = get_editor()
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(content)
        temp_path = f.name
    
    try:
        if sys.platform == "win32":
            subprocess.call([editor, temp_path])
        else:
            subprocess.call([editor, temp_path])
        
        with open(temp_path, "r") as f:
            return f.read()
    finally:
        os.unlink(temp_path)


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
    prompt = f"""Format these notes into {file_format.upper()}.

INSTRUCTIONS (do not include in output):
- Remove unnecessary words, keep only keywords (brevity)
- Create ASCII diagrams if they make sense
- For CODE SNIPPETS: Extract the core logic, key functions, inputs/outputs, and essential patterns. Keep the code structure minimal but understandable. Use "code" or "snippet" key to preserve important code elements.
- Output ONLY the formatted {file_format.upper()} content, no explanations

"""
    
    if existing_content:
        prompt += f"""EXISTING CONTENT (merge with new notes):
{existing_content}

"""

    prompt += f"""NOTES TO FORMAT:
{user_text}

{file_format.upper()} OUTPUT:"""
    
    return prompt


def determine_filename(model: ChatOllama, user_text: str, existing_files: list[dict]) -> tuple[Optional[str], Optional[str]]:
    if not user_text.strip():
        return "notes", None
    
    files_description = "\n".join([f"- {f['name']}" for f in existing_files]) if existing_files else "No existing files"
    
    prompt = f"""Look at the notes below and decide if they relate to any existing file.

EXISTING FILES:
{files_description}

NOTES:
{user_text}

Respond with EXACTLY ONE line:
- If relevant to an existing file: RELEVANT:<filename_without_extension>
- If a new file is needed: NEW:<kebab-case-filename>

Examples:
RELEVANT:python-api-design
NEW:docker-compose-postgres-redis
NEW:fibonacci-algorithm
"""
    
    response = model.invoke([HumanMessage(content=prompt)])
    content = response.content.strip()
    
    lines = [l.strip() for l in content.split("\n") if l.strip()]
    if lines:
        first_line = lines[0]
        
        if first_line.startswith("RELEVANT:"):
            filename = first_line.split(":", 1)[1].strip()
            filename = Path(filename).stem
            for f in existing_files:
                if f["name"] == filename or filename in f["name"] or f["name"] in filename:
                    return f["name"], f["path"]
            return None, None
        elif first_line.startswith("NEW:"):
            new_filename = first_line.split(":", 1)[1].strip()
            new_filename = new_filename.lower().replace(" ", "-")
            new_filename = "".join(c if c.isalnum() or c == "-" else "_" for c in new_filename)
            return new_filename, None
    
    return extract_keywords_filename(user_text), None


def extract_keywords_filename(text: str) -> str:
    import re
    text = text.strip()
    lines = text.split("\n")
    first_line = lines[0] if lines else text
    
    code_patterns = [
        r'def\s+(\w+)',
        r'class\s+(\w+)',
        r'async\s+def\s+(\w+)',
        r'docker-compose',
        r'fibonacci',
        r'api',
        r'redis',
        r'postgres',
    ]
    
    keywords = []
    for pattern in code_patterns:
        matches = re.findall(pattern, first_line, re.IGNORECASE)
        keywords.extend(matches)
    
    if not keywords:
        words = re.findall(r'\b[a-zA-Z]{3,}\b', first_line)
        keywords = words[:4]
    
    if not keywords:
        return "notes"
    
    filename = "-".join(keywords[:4]).lower()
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
        lines = formatted_content.split("\n")
        clean_lines = []
        instruction_phrases = [
            "yaml", "yml", "json", "md", "markdown", "txt",
            "instructions", "do not include", "output only",
            "- remove", "- create", "- for code", "- keep only"
        ]
        for line in lines:
            line = line.strip()
            lower_line = line.lower()
            if line and not any(phrase in lower_line for phrase in instruction_phrases):
                clean_lines.append(line)
        formatted_content = "\n".join(clean_lines)
        
        if "```yaml" in formatted_content:
            formatted_content = formatted_content.split("```yaml")[1].split("```")[0]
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
            merge_prompt = f"""Merge these two sets of notes into a single coherent {file_format.upper()} document.

EXISTING NOTES:
{existing_content}

NEW NOTES:
{formatted_content}

Output the merged {file_format.upper()} content (no explanations, no code blocks):
"""
            response = model.invoke([HumanMessage(content=merge_prompt)])
            formatted_content = response.content.strip()
            
            if file_format.lower() in ["yaml", "yml"]:
                if "```yaml" in formatted_content:
                    formatted_content = formatted_content.split("```yaml")[1].split("```")[0]
                elif "```" in formatted_content:
                    formatted_content = formatted_content.split("```")[1].split("```")[0]
                
                lines = formatted_content.split("\n")
                clean_lines = []
                skip_phrases = ["here is", "merged", "output", "content", "below", "following", "document", "yaml:"]
                for line in lines:
                    line = line.strip()
                    lower_line = line.lower()
                    if line and not any(phrase in lower_line for phrase in skip_phrases):
                        clean_lines.append(line)
                formatted_content = "\n".join(clean_lines).strip()
    
    return filename, formatted_content


def save_note(filename: str, content: str, file_format: str, notes_dir: Path) -> Path:
    if not filename.endswith(f".{file_format}"):
        filename = f"{filename}.{file_format}"
    
    filepath = notes_dir / filename
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, "w") as f:
        f.write(content)
    
    return filepath


@click.command()
@click.option("--model", "-m", default="llama3.2", help="Ollama model to use")
@click.option("--format", "-f", "file_format", default=DEFAULT_FORMAT, help="Output format (yaml, json, md, txt)")
@click.option("--edit", "-e", is_flag=True, help="Edit existing notes instead of creating new ones")
@click.option("--no-editor", is_flag=True, help="Skip editor, read from stdin or use arguments")
@click.argument("filename", required=False)
def main(model: str, file_format: str, edit: bool, no_editor: bool, filename: Optional[str]):
    """Otil - AI-powered note taking CLI
    
    Usage: otil (reads from editor)
           otil --no-editor < text.txt (reads from stdin)
           otil --no-editor "my notes here" (reads from argument)
    """
    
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
            user_text = open_editor(existing_content)
        else:
            click.echo(f"File {filename} not found. Creating new note...")
            user_text = open_editor()
    else:
        click.echo("Opening editor for new note...")
        user_text = open_editor()
    
    if not user_text.strip():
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
    
    click.echo(f"Note saved to: {output_path}")


if __name__ == "__main__":
    main()
