# otil

AI-powered note-taking CLI that formats notes using Ollama and Langchain.

## Features

- Opens your `$EDITOR` for note entry (or use stdin/arguments)
- Formats notes into YAML, JSON, Markdown, or TXT (configurable)
- Removes unnecessary words, keeps only keywords (brevity)
- Creates ASCII diagrams when appropriate
- Stores notes in platform-specific data directory (`~/.local/share/otil`)
- Detects relevant existing files and merges content intelligently
- Auto-generates descriptive filenames using metadata conventions

## Usage

```bash
# Open editor for new note
otil

# Use piped input
echo "python api design patterns" | otil --no-editor

# Use command line arguments
otil --no-editor "docker compose postgres redis nginx"

# Edit existing note
otil --edit my-existing-note.yaml

# Specify format (default: yaml)
otil -f md "meeting notes about project timeline"

# Use different model (default: llama3.2)
otil -m llama3.2:3b "your notes here"
```

## Options

- `-m, --model TEXT` - Ollama model to use (default: llama3.2)
- `-f, --format TEXT` - Output format: yaml, json, md, txt (default: yaml)
- `-e, --edit` - Edit an existing note
- `--no-editor` - Skip interactive editor, read from stdin or arguments

## Setup

```bash
# Install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -e .

# Ensure Ollama is running with your preferred model
ollama serve
ollama pull llama3.2
```

## Notes Location

Notes are stored in the platform-specific user data directory:
- Linux: `~/.local/share/otil/`
- macOS: `~/Library/Application Support/otil/`
- Windows: `%APPDATA%/otil/`
