"""Local hardware inspection and VRAM/CPU/KV-cache tuning guidance."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil


def _read_system_env_var(name: str) -> str:
    """Read an env var from process environment, falling back to Windows Registry."""
    direct = os.environ.get(name)
    if direct is not None and direct.strip() != "":
        return direct.strip()

    if os.name != "nt":
        return ""

    try:
        import winreg

        locations = [
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ]
        for root, subkey in locations:
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, name)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            except OSError:
                continue
    except Exception:
        pass
    return ""


def inspect_ollama_kv_cache(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Detect whether Ollama Flash Attention + quantized KV cache are enabled."""
    if env is not None:
        flash_raw = str(env.get("OLLAMA_FLASH_ATTENTION", "")).strip()
        kv_raw = str(env.get("OLLAMA_KV_CACHE_TYPE", "")).strip()
    else:
        flash_raw = _read_system_env_var("OLLAMA_FLASH_ATTENTION")
        kv_raw = _read_system_env_var("OLLAMA_KV_CACHE_TYPE")

    flash_attention = flash_raw.lower() in {"1", "true", "yes", "on"}
    kv_cache_type = kv_raw.lower()
    kv_quantized = kv_cache_type in {"q8_0", "q4_0"}
    auto_tuned = flash_attention and kv_quantized

    if auto_tuned:
        status = "active"
    elif flash_attention or kv_quantized:
        status = "partial"
    else:
        status = "not_configured"

    return {
        "flash_attention": flash_attention,
        "flash_attention_raw": flash_raw,
        "kv_cache_type": kv_cache_type or "f16",
        "kv_quantized": kv_quantized,
        "auto_tuned": auto_tuned,
        "status": status,
    }


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _hidden_windows_subprocess_kwargs() -> dict[str, Any]:
    """Return subprocess flags and STARTUPINFO to suppress console windows on Windows."""
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        "startupinfo": si,
    }


def launch_ollama_background(*, prefer_gui: bool = False) -> bool:
    """Best-effort background launch of local Ollama without popping a console window."""
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        local_cli = os.path.join(local_app, "Programs", "Ollama", "ollama.exe") if local_app else ""
        cli_candidates: list[tuple[list[str], bool]] = []
        seen_cli: set[str] = set()
        for raw_exe in (shutil.which("ollama"), local_cli):
            if not raw_exe or not os.path.isfile(raw_exe):
                continue
            norm = os.path.realpath(raw_exe).lower()
            if norm in seen_cli:
                continue
            seen_cli.add(norm)
            cli_candidates.append(([raw_exe, "serve"], False))

        gui_candidates: list[tuple[list[str], bool]] = []
        app_exe = os.path.join(local_app, "Programs", "Ollama", "ollama app.exe") if local_app else ""
        if app_exe and os.path.isfile(app_exe):
            gui_candidates.append(([app_exe], True))

        ordered = (gui_candidates + cli_candidates) if prefer_gui else (cli_candidates + gui_candidates)
        cli_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        gui_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        for cmd, is_gui in ordered:
            try:
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=gui_flags if is_gui else cli_flags,
                )
                return True
            except OSError:
                continue
        return False

    exe = shutil.which("ollama")
    if not exe:
        return False
    try:
        subprocess.Popen(
            [exe, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except OSError:
        return False


def _query_nvidia_gpus_nvml() -> list[dict[str, Any]] | None:
    """Query GPU name and VRAM metrics directly via NVML without spawning a subprocess."""
    lib = None
    if os.name == "nt":
        candidates = [
            "nvml.dll",
            os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
        ]
        for candidate in candidates:
            try:
                lib = ctypes.WinDLL(candidate)
                break
            except OSError:
                continue
    else:
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            lib = None

    if lib is None:
        return None

    try:
        if lib.nvmlInit_v2() != 0:
            return None
    except Exception:
        return None

    gpus: list[dict[str, Any]] = []
    try:
        cnt = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) != 0:
            return None
        for idx in range(cnt.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                continue
            name_buf = ctypes.create_string_buffer(96)
            if lib.nvmlDeviceGetName(handle, name_buf, ctypes.c_uint(96)) != 0:
                continue
            mem = _NvmlMemory()
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                continue
            name = name_buf.value.decode("utf-8", errors="replace").strip()
            gpus.append(
                {
                    "name": name,
                    "vram_total_gb": round(mem.total / (1024.0**3), 2),
                    "vram_used_gb": round(mem.used / (1024.0**3), 2),
                    "vram_free_gb": round(mem.free / (1024.0**3), 2),
                }
            )
        return gpus
    except Exception:
        return None
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass


def _query_nvidia_gpus() -> list[dict[str, Any]]:
    """Query NVML first, falling back to hidden nvidia-smi for GPU name and VRAM metrics."""
    nvml_gpus = _query_nvidia_gpus_nvml()
    if nvml_gpus is not None:
        return nvml_gpus

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
            **_hidden_windows_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total_mib = float(parts[1])
            used_mib = float(parts[2])
            free_mib = float(parts[3])
        except ValueError:
            continue
        gpus.append(
            {
                "name": parts[0],
                "vram_total_gb": round(total_mib / 1024.0, 2),
                "vram_used_gb": round(used_mib / 1024.0, 2),
                "vram_free_gb": round(free_mib / 1024.0, 2),
            }
        )
    return gpus


def _query_non_nvidia_gpus_windows() -> list[dict[str, Any]]:
    """Detect AMD/Intel GPUs and exact 64-bit VRAM on Windows via Registry display adapter keys."""
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    class_guid_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_guid_key) as base:
            idx = 0
            while idx < 32:
                try:
                    sub_name = winreg.EnumKey(base, idx)
                except OSError:
                    break
                idx += 1
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(base, sub_name) as dev_key:
                        desc = ""
                        for val_name in ("DriverDesc", "HardwareInformation.AdapterString"):
                            try:
                                raw_v, _ = winreg.QueryValueEx(dev_key, val_name)
                                if isinstance(raw_v, str) and raw_v.strip():
                                    desc = raw_v.strip()
                                    break
                                if isinstance(raw_v, bytes) and raw_v:
                                    desc = raw_v.decode("utf-16-le", errors="ignore").rstrip("\x00").strip()
                                    if desc:
                                        break
                            except OSError:
                                continue
                        if not desc or "microsoft basic" in desc.lower():
                            continue
                        low_desc = desc.lower()
                        if "nvidia" in low_desc:
                            continue
                        vram_bytes = 0
                        for mem_val in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                raw_m, _ = winreg.QueryValueEx(dev_key, mem_val)
                                if isinstance(raw_m, int) and raw_m > 0:
                                    vram_bytes = int(raw_m)
                                    break
                                if isinstance(raw_m, bytes) and len(raw_m) >= 4:
                                    vram_bytes = int.from_bytes(raw_m[:8], "little", signed=False)
                                    if vram_bytes > 0:
                                        break
                            except OSError:
                                continue
                        vram_gb = round(vram_bytes / (1024.0**3), 2)
                        if vram_gb < 1.5:
                            continue
                        vendor = "amd" if ("amd" in low_desc or "radeon" in low_desc) else (
                            "intel" if ("intel" in low_desc or "arc" in low_desc) else "other"
                        )
                        if desc.lower() in seen_names:
                            continue
                        seen_names.add(desc.lower())
                        gpus.append(
                            {
                                "name": desc,
                                "vendor": vendor,
                                "vram_total_gb": vram_gb,
                                "vram_used_gb": 0.0,
                                "vram_free_gb": vram_gb,
                                "is_discrete": vendor in {"amd", "intel"} and ("arc" in low_desc or vram_gb >= 4.0),
                            }
                        )
                except OSError:
                    continue
    except OSError:
        return []
    return gpus


def compute_hardware_profile(ram_total_gb: float, gpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Classify PC/workstation across 8 memory/VRAM tiers (8 GB RAM up to 1,000 GB+ clusters)."""
    gpu_list = list(gpus or [])
    gpu_count = len(gpu_list)
    total_vram = round(sum(float(g.get("vram_total_gb") or 0.0) for g in gpu_list), 2)
    max_single_vram = round(max((float(g.get("vram_total_gb") or 0.0) for g in gpu_list), default=0.0), 2)
    ram_gb = round(float(ram_total_gb or 0.0), 2)

    effective_budget = total_vram if total_vram >= 4.0 else round(ram_gb * 0.62, 2)
    moe_offload_bonus = round(ram_gb * 0.55, 2) if ram_gb >= 32.0 else 0.0
    moe_budget = round(max(effective_budget, total_vram + moe_offload_bonus), 2)

    if total_vram >= 150.0 or ram_gb >= 192.0:
        tier_id = "tier_160_1000gb_cluster"
        tier_label = "Workstation / Cluster (160–1,000 GB+)"
    elif total_vram >= 56.0 or ram_gb >= 96.0 or (ram_gb >= 64.0 and total_vram < 18.0):
        tier_id = "tier_64_128gb_workstation"
        tier_label = "Workstation (64–128 GB)"
    elif total_vram >= 28.0:
        tier_id = "tier_32_48gb_gpu"
        tier_label = "Pro GPU (32–48 GB VRAM)"
    elif total_vram >= 18.0:
        tier_id = "tier_24gb_gpu"
        tier_label = "High-VRAM GPU (24 GB)"
    elif total_vram >= 10.5:
        tier_id = "tier_12_16gb_gpu"
        tier_label = "Desktop GPU (12–16 GB VRAM)"
    elif total_vram >= 6.8:
        tier_id = "tier_8gb_gpu"
        tier_label = "Standard GPU (8 GB VRAM)"
    elif total_vram >= 3.5 or ram_gb >= 11.5:
        tier_id = "tier_16gb_ram_or_6gb_gpu"
        tier_label = "16 GB RAM Laptop / 4–6 GB GPU"
    else:
        tier_id = "tier_8gb_cpu"
        tier_label = "Compact 8 GB RAM (CPU)"

    if gpu_count > 0:
        primary_name = str(gpu_list[0].get("name") or "GPU")
        gpu_desc = f"{gpu_count}× GPU ({total_vram:.0f} GB VRAM)" if gpu_count > 1 else f"{primary_name} ({total_vram:.1f} GB VRAM)"
    else:
        gpu_desc = f"{ram_gb:.0f} GB System RAM (CPU)"

    return {
        "tier_id": tier_id,
        "tier_label": tier_label,
        "gpu_count": gpu_count,
        "total_vram_gb": total_vram,
        "max_single_vram_gb": max_single_vram,
        "ram_total_gb": ram_gb,
        "effective_budget_gb": effective_budget,
        "moe_budget_gb": moe_budget,
        "supports_multi_gpu": gpu_count > 1,
        "hardware_summary": f"{gpu_desc} · {ram_gb:.0f} GB RAM",
    }


def _query_non_nvidia_gpus_linux() -> list[dict[str, Any]]:
    """Detect discrete AMD/Intel GPUs on Linux via /sys/class/drm when nvidia-smi is absent."""
    if not sys.platform.startswith("linux"):
        return []
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return []
    vendor_map = {"0x1002": ("amd", "AMD GPU"), "0x8086": ("intel", "Intel GPU")}
    gpus: list[dict[str, Any]] = []
    try:
        cards = sorted(drm_root.glob("card[0-9]*"))
    except OSError:
        return []
    for card in cards:
        if "-" in card.name:
            continue
        dev_dir = card / "device"
        vendor_file = dev_dir / "vendor"
        if not vendor_file.is_file():
            continue
        try:
            vendor_id = vendor_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            continue
        if vendor_id not in vendor_map:
            continue
        vendor_name, label = vendor_map[vendor_id]
        vram_bytes = 0
        for vram_fname in ("mem_info_vram_total", "lmem_total_bytes"):
            vf = dev_dir / vram_fname
            if vf.is_file():
                try:
                    vram_bytes = int(vf.read_text(encoding="utf-8", errors="replace").strip())
                    break
                except (OSError, ValueError):
                    pass
        vram_total_gb = round(vram_bytes / (1024.0**3), 2) if vram_bytes > 0 else 0.0
        vram_used_gb = 0.0
        used_file = dev_dir / "mem_info_vram_used"
        if used_file.is_file():
            try:
                vram_used_gb = round(int(used_file.read_text(encoding="utf-8", errors="replace").strip()) / (1024.0**3), 2)
            except (OSError, ValueError):
                vram_used_gb = 0.0
        vram_free_gb = max(0.0, round(vram_total_gb - vram_used_gb, 2)) if vram_total_gb > 0 else 0.0
        is_discrete = vram_total_gb >= 2.0
        if vram_total_gb > 0 or vendor_name == "amd":
            gpus.append(
                {
                    "name": f"{label} ({card.name})",
                    "vendor": vendor_name,
                    "is_discrete": is_discrete,
                    "vram_total_gb": vram_total_gb,
                    "vram_used_gb": vram_used_gb,
                    "vram_free_gb": vram_free_gb,
                }
            )
    return gpus


def inspect_hardware(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Inspect CPU, RAM, GPU, and Ollama KV-cache tuning, returning safe context guidance."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024.0**3), 2)
    ram_available_gb = round(vm.available / (1024.0**3), 2)
    cpu_physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    cpu_logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1

    gpus = _query_nvidia_gpus()
    for g in gpus:
        g.setdefault("vendor", "nvidia")
        g.setdefault("is_discrete", True)
    if not gpus:
        gpus = _query_non_nvidia_gpus_windows() if os.name == "nt" else _query_non_nvidia_gpus_linux()
    max_vram_gb = sum((float(g.get("vram_total_gb") or 0.0) for g in gpus)) if len(gpus) > 1 else max(
        (float(g.get("vram_total_gb") or 0.0) for g in gpus),
        default=0.0,
    )
    hw_profile = compute_hardware_profile(ram_total_gb, gpus)
    kv = inspect_ollama_kv_cache(env=env)

    tips: list[str] = []
    extended_context_unlocked = False

    if max_vram_gb <= 0.0:
        vram_tier = "cpu_only"
        rec_device = "cpu"
        rec_ctx = 4096
        safe_max_ctx = 8192
        rec_models = "1.5B–4B Q4_K_M"
        tips.append("No NVIDIA GPU detected via nvidia-smi; keep reranker on CPU and use small 1.5B–4B models.")
    elif max_vram_gb <= 6.5:
        vram_tier = "low_vram_6gb"
        rec_device = "cpu"
        rec_ctx = 8192 if kv["auto_tuned"] else 4096
        safe_max_ctx = 8192 if kv["auto_tuned"] else 4096
        extended_context_unlocked = bool(kv["auto_tuned"])
        rec_models = "3B–4B Q4_K_M"
        tips.append("Keep ONNX Runtime reranker and embedder on CPU so Ollama retains full VRAM.")
    elif max_vram_gb <= 10.5:
        vram_tier = "mid_vram_8gb"
        rec_device = "cpu"
        rec_models = "4B–9B Q4_K_M"
        tips.append(
            "Keep ONNX Runtime reranker and CPU ONNX embedder on CPU to prevent VRAM contention on 8 GB GPUs."
        )
        if kv["auto_tuned"]:
            rec_ctx = 24576 if kv["kv_cache_type"] == "q4_0" else 16384
            safe_max_ctx = 32768
            extended_context_unlocked = True
            tips.append(
                f"KV cache auto-tuning active (OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE={kv['kv_cache_type']}): "
                "16K–32K context safely unlocked on 8 GB VRAM without CUDA crash 0xc0000409."
            )
        else:
            rec_ctx = 8192
            safe_max_ctx = 8192
            tips.append(
                "Set OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 (then restart Ollama) "
                "to safely unlock 16K–32K context on 8 GB GPUs without triggering CUDA crash 0xc0000409."
            )
    elif max_vram_gb <= 18.0:
        has_nvidia = any(str(g.get("vendor") or "nvidia").lower() == "nvidia" for g in gpus)
        vram_tier = "high_vram_16gb"
        rec_device = "cuda" if has_nvidia else "cpu"
        rec_ctx = 32768 if kv["auto_tuned"] else 16384
        safe_max_ctx = 32768
        extended_context_unlocked = True
        rec_models = "7B–14B Q4_K_M / Q5_K_M"
        tips.append(
            "Sufficient VRAM to run 14B Q4_K_M or place the HF reranker on CUDA."
            if has_nvidia
            else "Sufficient VRAM to run 14B Q4_K_M via Vulkan; keep ONNX reranker on CPU."
        )
    else:
        has_nvidia = any(str(g.get("vendor") or "nvidia").lower() == "nvidia" for g in gpus)
        vram_tier = "enthusiast_24gb_plus"
        rec_device = "cuda" if has_nvidia else "cpu"
        rec_ctx = 32768
        safe_max_ctx = 65536
        extended_context_unlocked = True
        rec_models = "14B–32B Q4_K_M / Q5_K_M"
        tips.append(
            "Can comfortably run 24B–32B models alongside CUDA reranking."
            if has_nvidia
            else "Can comfortably run 24B–32B models via Vulkan alongside CPU reranking."
        )

    if ram_available_gb < 4.0:
        tips.append("Low free system RAM (< 4 GB); consider cross-encoder/ms-marco-MiniLM-L-6-v2 for reranking.")

    return {
        "cpu": {
            "physical_cores": cpu_physical,
            "logical_cores": cpu_logical,
        },
        "ram": {
            "total_gb": ram_total_gb,
            "available_gb": ram_available_gb,
        },
        "gpus": gpus,
        "ollama_kv_cache": kv,
        "guidance": {
            "vram_tier": vram_tier,
            "recommended_reranker_device": rec_device,
            "recommended_num_ctx": rec_ctx,
            "safe_max_num_ctx": safe_max_ctx,
            "extended_context_unlocked": extended_context_unlocked,
            "kv_cache_unlocked": extended_context_unlocked,
            "recommended_model_sizes": rec_models,
            "hardware_profile": hw_profile,
            "tips": tips,
        },
    }


def resolve_safe_num_ctx(
    requested_ctx: int,
    hardware_info: dict[str, Any] | None = None,
) -> tuple[int, str | None]:
    """Step down requested_ctx smoothly when live free GPU VRAM is tight (FlexQuant rule)."""
    hw = hardware_info if hardware_info is not None else inspect_hardware()
    gpus = hw.get("gpus") or []
    ctx = max(1024, int(requested_ctx))
    if not gpus:
        return ctx, None

    free_gb = min(float(g.get("vram_free_gb", 99.0)) for g in gpus)
    kv_unlocked = bool((hw.get("guidance") or {}).get("extended_context_unlocked"))

    if free_gb < 0.6 and ctx > 4096:
        return 4096, (
            f"Stepped num_ctx down from {ctx} to 4096 because free GPU VRAM is {free_gb:.2f} GB."
        )
    if free_gb < 1.2 and ctx > 8192:
        return 8192, (
            f"Stepped num_ctx down from {ctx} to 8192 because free GPU VRAM is {free_gb:.2f} GB."
        )
    if not kv_unlocked and ctx > 8192:
        safe_max = int((hw.get("guidance") or {}).get("safe_max_num_ctx") or 8192)
        if ctx > safe_max:
            return safe_max, (
                f"Capped num_ctx at {safe_max} to avoid CUDA OOM 0xc0000409 (enable Q8 KV cache first)."
            )
    return ctx, None


def provision_ollama_kv_cache(kv_cache_type: str = "q8_0") -> dict[str, Any]:
    """Persist OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0/q4_0 for Ollama."""
    norm_kv = kv_cache_type.strip().lower()
    if norm_kv not in {"q8_0", "q4_0"}:
        raise ValueError("kv_cache_type must be 'q8_0' or 'q4_0'.")

    os.environ["OLLAMA_FLASH_ATTENTION"] = "1"
    os.environ["OLLAMA_KV_CACHE_TYPE"] = norm_kv
    persisted_registry = False

    if os.name == "nt":
        try:
            import winreg

            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                winreg.SetValueEx(key, "OLLAMA_FLASH_ATTENTION", 0, winreg.REG_SZ, "1")
                winreg.SetValueEx(key, "OLLAMA_KV_CACHE_TYPE", 0, winreg.REG_SZ, norm_kv)
            persisted_registry = True
        except Exception:
            persisted_registry = False

    note = ""
    if os.name != "nt":
        note = (
            "Applied for the current process only. On Linux/macOS, persist for the Ollama service by running "
            "`sudo systemctl edit ollama.service` and adding Environment=\"OLLAMA_FLASH_ATTENTION=1\" and "
            f"Environment=\"OLLAMA_KV_CACHE_TYPE={norm_kv}\", then restarting Ollama."
        )

    return {
        "ok": True,
        "kv_cache_type": norm_kv,
        "flash_attention": "1",
        "persisted": persisted_registry,
        "persisted_registry": persisted_registry,
        "restart_required": True,
        "note": note,
        "hardware": inspect_hardware(),
    }
