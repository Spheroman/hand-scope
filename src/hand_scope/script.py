import os
import sys


def concat_files(folder_path, output_file=None):
    try:
        files = sorted(
            f
            for f in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, f))
        )
    except FileNotFoundError:
        print(f"Error: Folder '{folder_path}' not found.")
        sys.exit(1)

    if not files:
        print("No files found in the specified folder.")
        sys.exit(0)

    parts = []
    for fname in files:
        fpath = os.path.join(folder_path, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().strip()
            separator = f"########{fname}########"
            parts.append(f"{separator}\n{content}")
        except (UnicodeDecodeError, PermissionError) as e:
            print(f"Skipping '{fname}': {e}")

    result = "\n\n".join(parts)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"Output written to '{output_file}'")
    else:
        print(result)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 script.py  <folder_path> [output_file]")
        sys.exit(1)

    folder = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) >= 3 else None
    concat_files(folder, output)
