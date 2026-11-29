# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Nullis (pure ONNX stack, no PyTorch bloat)."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent.parent

block_cipher = None

a = Analysis(
    [str(ROOT / "src" / "rag_agent" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[
        (str(ROOT / "src" / "rag_agent" / "ui"), "rag_agent/ui"),
        (str(ROOT / "eval" / "sample_questions.json"), "eval"),
        (str(ROOT / "eval" / "pillars"), "eval/pillars"),
    ],
    hiddenimports=[
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.lifespan.on",
        "onnxruntime",
        "tokenizers",
        "rapidocr_onnxruntime",
        "duckdb",
        "sqlite_vec",
        "pydantic_monty",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "sentence_transformers",
        "tensorflow",
        "matplotlib",
        "tkinter",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Nullis",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ROOT / "packaging" / "windows" / "nullis.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Nullis",
)
