"""
Quick status checker for preprocessing
"""
import os
from pathlib import Path

print("\n" + "="*60)
print("📊 Preprocessing Status Check")
print("="*60)

# Check if Python process is running
import psutil
python_processes = [p for p in psutil.process_iter(['name', 'cmdline']) 
                    if 'python' in p.info['name'].lower()]

if python_processes:
    for p in python_processes:
        if 'preprocess' in ' '.join(p.info['cmdline']):
            print("🔄 Preprocessing is RUNNING")
            print(f"   Process ID: {p.pid}")
            break
else:
    print("⏸️  No preprocessing process found")

# Check output directory
processed_dir = Path("Data/processed/meme_captions")
if processed_dir.exists():
    print(f"✅ Processed data folder exists")
    files = list(processed_dir.rglob("*"))
    print(f"   Files created: {len(files)}")
else:
    print("⏳ Processed data folder not yet created")

# Check report
report_path = Path("Data/data_quality_report.json")
if report_path.exists():
    print(f"✅ Quality report exists")
    import json
    with open(report_path) as f:
        stats = json.load(f)
    print(f"   Stats: {stats}")
else:
    print("⏳ Quality report not yet created")

print("="*60 + "\n")
