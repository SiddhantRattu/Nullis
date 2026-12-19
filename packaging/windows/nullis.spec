# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Nullis (pure ONNX stack, no PyTorch bloat)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent.parent

block_cipher = None

extra_datas = [
    (str(ROOT / "src" / "rag_agent" / "ui"), "rag_agent/ui"),
    (str(ROOT / "src" / "rag_agent" / "models_catalog.json"), "rag_agent"),
    (str(ROOT / "eval" / "sample_questions.json"), "eval"),
    (str(ROOT / "eval" / "finbalance_sample.json"), "eval"),
    (str(ROOT / "eval" / "results_performance.json"), "eval"),
    (str(ROOT / "eval" / "pillars"), "eval/pillars"),
    (str(ROOT / "packaging" / "windows" / "nullis.ico"), "packaging/windows"),
]
extra_binaries = []
extra_hiddenimports = [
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
    "python_multipart",
    "multipart",
    "pymupdf.layout",
    "pymupdf4llm",
    "rag_agent.research",
    "rag_agent.geo_reference",
    "rag_agent.providers.apex_onnx",
]

for submod_pkg in (
    "pymupdf.layout",
    "pymupdf4llm",
):
    extra_hiddenimports += collect_submodules(submod_pkg)

for pkg_name in (
    "sqlite_vec",
    "rapidocr_onnxruntime",
    "onnxruntime",
    "tokenizers",
    "pydantic_monty",
    "webview",
    "pythonnet",
    "clr_loader",
    "cryptography",
    "duckdb",
    "PIL",
    "pystray",
):
    d, b, h = collect_all(pkg_name)
    extra_datas += d
    extra_binaries += b
    extra_hiddenimports += h

a = Analysis(
    [str(ROOT / "src" / "rag_agent" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=extra_binaries,
    datas=extra_datas,
    hiddenimports=list(dict.fromkeys(extra_hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "nullis_pro",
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
