"""
validate_deps.py — CogniteHire Dependency Validation Script
===========================================================
Verifies that all libraries listed in requirements.txt are installed
and importable in the current Python environment.
"""

import sys

# Mapping from requirements.txt package name to python import module name
IMPORT_MAPPING = {
    "sentence-transformers": "sentence_transformers",
    "scikit-learn": "sklearn",
    "networkx": "networkx",
    "pandas": "pandas",
    "numpy": "numpy",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "google-generativeai": "google.generativeai",
    "python-dotenv": "dotenv",
    "pypdf": "pypdf",
    "openpyxl": "openpyxl"
}

def validate():
    print("[*] Reading requirements.txt...")
    try:
        with open("requirements.txt", "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        print("❌ Error: requirements.txt not found!")
        sys.exit(1)

    packages = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip versions (>=, ==, <=, etc.)
        parts = re_split_version(line)
        packages.append(parts[0].strip())

    print(f"[*] Found {len(packages)} packages to validate.")
    
    failed = False
    for pkg in packages:
        import_name = IMPORT_MAPPING.get(pkg, pkg)
        print(f"  - Validating '{pkg}' (imports as '{import_name}')... ", end="")
        try:
            import importlib
            importlib.import_module(import_name)
            print("OK")
        except (ImportError, AttributeError) as e:
            print(f"FAILED ({e})")
            failed = True

    if failed:
        print("\nValidation Failed: Some dependencies are missing!")
        sys.exit(1)
    else:
        print("\nValidation Succeeded: All dependencies are installed and importable!")
        sys.exit(0)

def re_split_version(pkg_str):
    import re
    # Splits on standard operators: >=, ==, <=, !=, >, <, ~+, @
    parts = re.split(r'(?:>=|==|<=|!=|>|<|@|~=)', pkg_str)
    return parts

if __name__ == "__main__":
    validate()
