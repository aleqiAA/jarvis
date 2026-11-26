#!/usr/bin/env python3
"""System requirements checker for Jarvis installer."""
import sys
import os
import platform
import subprocess

def check_python_version():
    """Check Python version is 3.10+"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        return False, f"Python 3.10+ required, found {version.major}.{version.minor}"
    return True, f"Python {version.major}.{version.minor}.{version.micro}"

def check_ram():
    """Check available RAM"""
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024**3)
        if ram_gb < 4:
            return False, f"RAM: {ram_gb:.1f} GB (minimum 4 GB, recommended 8 GB)"
        return True, f"RAM: {ram_gb:.1f} GB"
    except Exception:
        return None, "RAM: Unable to check (psutil not available)"

def check_disk_space(path=None):
    """Check free disk space"""
    if path is None:
        path = os.path.expanduser("~")
    try:
        import shutil
        free_gb = shutil.disk_usage(path).free / (1024**3)
        if free_gb < 2:
            return False, f"Free disk: {free_gb:.1f} GB (minimum 2 GB)"
        return True, f"Free disk: {free_gb:.1f} GB"
    except Exception:
        return None, "Disk: Unable to check"

def check_ollama():
    """Check if Ollama is installed and running"""
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return True, "Ollama: Installed and running"
        return False, "Ollama: Installed but not responding"
    except FileNotFoundError:
        return False, "Ollama: Not installed"
    except Exception as e:
        return None, f"Ollama: Check failed ({e})"

def check_model(model="qwen2.5-coder:3b"):
    """Check if the required model is available"""
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=5)
        if model in result.stdout:
            return True, f"Model {model}: Available"
        return False, f"Model {model}: Not found (will be downloaded on first run)"
    except Exception:
        return None, f"Model {model}: Unable to check"

def check_platform():
    """Check platform compatibility"""
    system = platform.system()
    arch = platform.machine()
    if system == "Windows":
        if arch not in ("AMD64", "x86_64"):
            return False, f"Windows {arch} not supported (need x64)"
        return True, f"Platform: Windows {arch}"
    elif system == "Darwin":
        return True, f"Platform: macOS {arch}"
    elif system == "Linux":
        return True, f"Platform: Linux {arch}"
    return False, f"Platform: {system} {arch} (untested)"

def main():
    print("=" * 60)
    print("Jarvis System Requirements Check")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version()),
        ("Platform", check_platform()),
        ("RAM", check_ram()),
        ("Disk Space", check_disk_space()),
        ("Ollama", check_ollama()),
        ("AI Model", check_model()),
    ]

    all_passed = True
    warnings = []

    for name, (passed, message) in checks:
        if passed is True:
            status = "✅ PASS"
        elif passed is False:
            status = "❌ FAIL"
            all_passed = False
        else:
            status = "⚠️  WARN"
            warnings.append(message)

        print(f"  {status}  {name}: {message}")

    print()
    print("=" * 60)
    if all_passed:
        print("✅ All critical checks passed! Jarvis should run properly.")
    else:
        print("❌ Some critical checks failed. Jarvis may not work correctly.")
    if warnings:
        print("⚠️  Warnings:")
        for w in warnings:
            print(f"   - {w}")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())