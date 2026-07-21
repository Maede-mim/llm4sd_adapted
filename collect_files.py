import os
import json
from pathlib import Path

def collect_files(root_dir, output_file="files_list.txt"):
    """
    Collect all Python, JSON, and README files with their content and write to a text file.
    
    Args:
        root_dir: Root directory to search
        output_file: Output filename
    """
    python_files = []
    json_files = []
    readme_files = []
    
    # Walk through all directories
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            relative_path = os.path.relpath(filepath, root_dir)
            
            if filename.endswith('.py'):
                python_files.append(relative_path)
            elif filename.endswith('.json'):
                json_files.append(relative_path)
            elif filename.upper().startswith('README'):
                readme_files.append(relative_path)
    
    # Sort all lists
    python_files.sort()
    json_files.sort()
    readme_files.sort()
    
    # Helper function to read file content safely
    def read_file_content(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"[ERROR reading file: {str(e)}]"
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("PYTHON FILES (.py)\n")
        f.write("=" * 80 + "\n\n")
        for file in python_files:
            filepath = os.path.join(root_dir, file)
            f.write(f"\n{'─' * 80}\n")
            f.write(f"FILE: {file}\n")
            f.write(f"{'─' * 80}\n\n")
            content = read_file_content(filepath)
            f.write(content)
            f.write("\n\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("JSON FILES (.json)\n")
        f.write("=" * 80 + "\n\n")
        for file in json_files:
            filepath = os.path.join(root_dir, file)
            f.write(f"\n{'─' * 80}\n")
            f.write(f"FILE: {file}\n")
            f.write(f"{'─' * 80}\n\n")
            content = read_file_content(filepath)
            f.write(content)
            f.write("\n\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("README FILES\n")
        f.write("=" * 80 + "\n\n")
        for file in readme_files:
            filepath = os.path.join(root_dir, file)
            f.write(f"\n{'─' * 80}\n")
            f.write(f"FILE: {file}\n")
            f.write(f"{'─' * 80}\n\n")
            content = read_file_content(filepath)
            f.write(content)
            f.write("\n\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total Python files: {len(python_files)}\n")
        f.write(f"Total JSON files: {len(json_files)}\n")
        f.write(f"Total README files: {len(readme_files)}\n")
        f.write(f"Grand Total: {len(python_files) + len(json_files) + len(readme_files)}\n")
    
    print(f"✓ File list written to: {output_file}")
    print(f"  - Python files: {len(python_files)}")
    print(f"  - JSON files: {len(json_files)}")
    print(f"  - README files: {len(readme_files)}")

if __name__ == "__main__":
    # Get current directory or specify your workspace root
    workspace_root = os.path.dirname(os.path.abspath(__file__))
    collect_files(workspace_root, "files_list.txt")
