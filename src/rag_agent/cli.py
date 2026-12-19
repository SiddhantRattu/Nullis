"""Typer + Rich CLI for Nullis (Local Hybrid RAG & Agentic Loop)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from rag_agent import __version__
from rag_agent.agent import RagAgent
from rag_agent.chat_store import ChatStore
from rag_agent.config import RagConfig
from rag_agent.embeddings import create_embedder
from rag_agent.enterprise import (
    AuditLog,
    export_audit_log_report,
    generate_license_keypair,
    issue_license_key,
    verify_license_key,
)
from rag_agent.eval import list_pillar_benchmarks, run_evaluation, run_four_pillar_benchmark
from rag_agent.extractor import batch_extract
from rag_agent.finetune import build_finetune_bundle_zip
from rag_agent.ingestion import sync_paths
from rag_agent.plugins import ProFeatureRequiredError
from rag_agent.providers import create_provider
from rag_agent.reranker import HfReranker
from rag_agent.sample_data import generate_sample_pdfs
from rag_agent.settings import (
    SETTINGS_KEYS,
    default_config_path,
    load_user_settings,
    reset_user_settings,
    save_user_settings,
    set_user_setting,
)
from rag_agent.store import EmbeddingMismatchError, HybridStore
from rag_agent.updater import check_for_updates
from rag_agent.win_integration import (
    get_integration_status,
    quick_add_path,
    set_autostart,
    set_context_menu,
)
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name

app = typer.Typer(
    name="nullis",
    help="Nullis — Local Hybrid RAG (Ollama / OpenAI-compatible + BM25 + ONNX Reranker) with Agentic Loop.",
    no_args_is_help=True,
)
workspace_app = typer.Typer(help="Manage isolated knowledge base workspaces and watched folders.")
config_app = typer.Typer(help="View and persist user settings in config.json.")
audit_app = typer.Typer(help="Inspect, verify, and export tamper-evident audit logs.")
license_app = typer.Typer(help="Manage open-core license status and offline keys.")
app.add_typer(workspace_app, name="workspace")
app.add_typer(config_app, name="config")
app.add_typer(audit_app, name="audit")
app.add_typer(license_app, name="license")

console = Console()


def _build_runtime(
    *,
    workspace: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    rag_mode: str | None = None,
    no_think: bool = False,
    reranker_device: str | None = None,
    ocr: bool | None = None,
) -> tuple[RagConfig, WorkspaceManager, HybridStore, Any, HfReranker, RagAgent]:
    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None,
        provider=provider,
        llm_model=model,
        rag_mode=rag_mode,
        think=False if no_think else None,
        reranker_device=reranker_device,
        enable_ocr=ocr,
    )
    cfg.ensure_dirs()

    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(cfg.active_workspace)
    embedder = create_embedder(cfg)
    reranker = HfReranker(cfg)
    llm_provider = create_provider(cfg)
    agent = RagAgent(cfg, store, embedder, reranker, llm_provider)
    return cfg, ws_mgr, store, embedder, reranker, agent


@app.command()
def status(
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    provider: Annotated[
        Optional[str], typer.Option("--provider", help="Override provider")
    ] = None,
) -> None:
    """Show configuration, provider status, installed models, and workspace stats."""
    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None,
        provider=provider,
    )
    cfg.ensure_dirs()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(cfg.active_workspace)
    stored_embed, stored_dim = store.get_embed_info()
    docs = store.list_documents()
    chunks = store.total_chunks()
    store.close()

    watched = cfg.watched_folders.get(cfg.active_workspace, [])

    table = Table(title="RAG Agent Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    table.add_row("Config File", str(cfg.config_file))
    table.add_row("Active Workspace", cfg.active_workspace)
    table.add_row("Provider", cfg.provider)
    if cfg.provider == "ollama":
        table.add_row("Ollama Host", cfg.ollama_host)
    else:
        table.add_row("OpenAI Base URL", cfg.openai_base_url)
    table.add_row("LLM Model", cfg.llm_model)
    table.add_row("RAG Mode", cfg.rag_mode)
    table.add_row("Embedding Provider", f"{cfg.embed_provider} (device={cfg.embed_device})")
    table.add_row("Embedding Model", cfg.embed_model)
    if stored_embed:
        table.add_row("Workspace Index Embed", f"{stored_embed} (dim={stored_dim})")
    table.add_row("Vector Backend", store.vector_backend)
    table.add_row("HF Reranker", f"{cfg.reranker_model} (device={cfg.reranker_device})")
    ocr_desc = cfg.ocr_model if cfg.ocr_engine == "ollama" else "rapidocr-onnxruntime"
    table.add_row("OCR Engine", f"{cfg.ocr_engine} ({ocr_desc})")
    table.add_row("Context / Temp / Think / OCR", f"{cfg.num_ctx} / {cfg.temperature} / {cfg.think} / {cfg.enable_ocr}")
    table.add_row("Watched Folders", ", ".join(watched) if watched else "(none)")
    console.print(table)

    try:
        llm_provider = create_provider(cfg)
        models = llm_provider.list_models(include_capabilities=False)
        names = [m.name for m in models]
        console.print(
            f"[green]Provider '{cfg.provider}' connected.[/green] "
            f"Available models ({len(names)}): {', '.join(names[:10])}"
            + (" ..." if len(names) > 10 else "")
        )
    except Exception as exc:
        console.print(f"[red]Provider '{cfg.provider}' unreachable:[/red] {exc}")

    console.print(
        f"[bold]Workspace '{cfg.active_workspace}':[/bold] "
        f"{len(docs)} documents, {chunks} chunks in `{ws_mgr.workspace_path(cfg.active_workspace)}`"
    )


@app.command()
def models(
    provider: Annotated[
        Optional[str], typer.Option("--provider", help="ollama or openai_compatible")
    ] = None,
) -> None:
    """List available models and their detected capabilities for the active provider."""
    cfg = RagConfig.load(provider=provider)
    llm_provider = create_provider(cfg)
    try:
        items = llm_provider.list_models(include_capabilities=True)
    except Exception as exc:
        console.print(f"[red]Failed to query models from '{cfg.provider}':[/red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Available Models ({cfg.provider})")
    table.add_column("Model", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Tools", justify="center")
    table.add_column("Thinking", justify="center")
    table.add_column("Vision", justify="center")
    table.add_column("Max Context", justify="right")

    for m in items:
        size_str = f"{m.size_bytes / (1024**3):.1f} GB" if m.size_bytes else "-"
        caps = m.capabilities
        tools_str = "Y" if (caps and caps.tools) else "N"
        think_str = "Y" if (caps and caps.thinking) else "N"
        vision_str = "Y" if (caps and caps.vision) else "N"
        ctx_str = str(caps.context_length) if (caps and caps.context_length) else "-"
        table.add_row(m.name, size_str, tools_str, think_str, vision_str, ctx_str)
    console.print(table)


@app.command("init-samples")
def init_samples(
    samples_dir: Annotated[Path, typer.Argument(help="Output directory for sample PDFs")] = Path(
        "data/samples"
    ),
) -> None:
    """Generate two sample technical PDFs and confirm the evaluation question set."""
    created = generate_sample_pdfs(samples_dir)
    for p in created:
        console.print(f"[green]Created sample PDF:[/green] {p}")
    eval_path = Path("eval/sample_questions.json")
    if eval_path.exists():
        console.print(f"[cyan]Evaluation set ready:[/cyan] {eval_path}")
    else:
        console.print(f"[yellow]Note:[/yellow] {eval_path} not found.")


@app.command()
def ingest(
    path: Annotated[
        Path,
        typer.Argument(help="File or directory (.pdf, .md, .txt, .docx, .pptx, .xlsx, .csv) to index"),
    ] = Path("data"),
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Target workspace")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild index and re-embed all files")
    ] = False,
    prune: Annotated[
        bool, typer.Option("--prune", help="Remove indexed files deleted from disk")
    ] = False,
    ocr: Annotated[
        Optional[bool], typer.Option("--ocr/--no-ocr", help="Enable OCR for scanned PDFs")
    ] = None,
    vision: Annotated[
        Optional[bool], typer.Option("--vision/--no-vision", help="Describe PDF charts/diagrams via vision model")
    ] = None,
    contextual: Annotated[
        Optional[bool],
        typer.Option("--contextual/--no-contextual", help="Prepend LLM contextual summaries to each chunk"),
    ] = None,
) -> None:
    """Parse, chunk with section headers, embed with Ollama, and store in a workspace."""
    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None,
        enable_ocr=ocr,
        enable_vision_parsing=vision,
        enable_contextual_summaries=contextual,
    )
    cfg.ensure_dirs()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(cfg.active_workspace)
    embedder = create_embedder(cfg)
    llm_provider = (
        create_provider(cfg)
        if (
            cfg.enable_vision_parsing
            or cfg.enable_contextual_summaries
            or (cfg.enable_ocr and cfg.ocr_engine == "ollama")
        )
        else None
    )

    try:
        res = sync_paths(
            [path],
            store,
            embedder,
            cfg,
            force=force,
            prune=prune,
            provider=llm_provider,
        )
    except EmbeddingMismatchError as exc:
        console.print(f"[red]Embedding mismatch:[/red] {exc}")
        store.close()
        raise typer.Exit(code=1)
    finally:
        if store:
            pass

    if res.ocr_warning:
        console.print(f"[yellow]Warning:[/yellow] {res.ocr_warning}")
    console.print(
        f"[bold]Workspace '{cfg.active_workspace}' synced.[/bold] "
        f"Indexed={res.indexed}, Skipped={res.skipped}, Deleted={res.deleted}, "
        f"Empty={res.empty}, Total Chunks={res.total_chunks}"
    )
    store.close()


@app.command()
def sync(
    paths: Annotated[
        Optional[list[Path]],
        typer.Argument(help="Folders/files to sync (defaults to workspace watched folders)"),
    ] = None,
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Target workspace")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild workspace and re-embed everything")
    ] = False,
    ocr: Annotated[
        Optional[bool], typer.Option("--ocr/--no-ocr", help="Enable OCR for scanned PDFs")
    ] = None,
    vision: Annotated[
        Optional[bool], typer.Option("--vision/--no-vision", help="Describe PDF charts/diagrams via vision model")
    ] = None,
    contextual: Annotated[
        Optional[bool],
        typer.Option("--contextual/--no-contextual", help="Prepend LLM contextual summaries to each chunk"),
    ] = None,
) -> None:
    """Full folder sync with deletion pruning against watched or specified paths."""
    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None,
        enable_ocr=ocr,
        enable_vision_parsing=vision,
        enable_contextual_summaries=contextual,
    )
    cfg.ensure_dirs()
    target_paths = list(paths) if paths else [
        Path(p) for p in cfg.watched_folders.get(cfg.active_workspace, [])
    ]
    if not target_paths:
        console.print(
            f"[yellow]No paths passed and no watched folders configured for '{cfg.active_workspace}'.[/yellow]\n"
            f"Run `workspace watch <folder>` or pass a path: `sync data`."
        )
        raise typer.Exit(code=1)

    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(cfg.active_workspace)
    embedder = create_embedder(cfg)
    llm_provider = (
        create_provider(cfg)
        if (
            cfg.enable_vision_parsing
            or cfg.enable_contextual_summaries
            or (cfg.enable_ocr and cfg.ocr_engine == "ollama")
        )
        else None
    )
    try:
        res = sync_paths(
            target_paths,
            store,
            embedder,
            cfg,
            force=force,
            prune=True,
            provider=llm_provider,
        )
    except EmbeddingMismatchError as exc:
        console.print(f"[red]Embedding mismatch:[/red] {exc}")
        store.close()
        raise typer.Exit(code=1)

    if res.ocr_warning:
        console.print(f"[yellow]Warning:[/yellow] {res.ocr_warning}")
    console.print(
        f"[bold]Workspace '{cfg.active_workspace}' synced.[/bold] "
        f"Indexed={res.indexed}, Skipped={res.skipped}, Deleted={res.deleted}, "
        f"Empty={res.empty}, Total Chunks={res.total_chunks}"
    )
    store.close()


@app.command()
def search(
    query_text: Annotated[str, typer.Argument(help="Search query to inspect Stage 1 vs Stage 2")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Number of results to display")] = 5,
    reranker_device: Annotated[
        Optional[str], typer.Option("--reranker-device", help="cpu or cuda")
    ] = None,
) -> None:
    """Debug retrieval: show Hybrid RRF candidates vs. HF Cross-Encoder reranked top results."""
    cfg, _, store, embedder, reranker, _ = _build_runtime(
        workspace=workspace, reranker_device=reranker_device
    )
    if store.total_chunks() == 0:
        console.print(f"[red]Workspace '{cfg.active_workspace}' is empty. Run `ingest` first.[/red]")
        store.close()
        raise typer.Exit(code=1)

    try:
        store.validate_embed_compatibility(cfg.embed_model)
    except EmbeddingMismatchError as exc:
        console.print(f"[red]Embedding mismatch:[/red] {exc}")
        store.close()
        raise typer.Exit(code=1)

    q_vec = embedder.embed_query(query_text)
    hybrid = store.hybrid_search(
        query=query_text,
        query_vec=q_vec,
        dense_top_k=cfg.dense_top_k,
        bm25_top_k=cfg.bm25_top_k,
        rrf_top_k=cfg.rerank_candidates,
    )
    reranked = reranker.rerank(query=query_text, candidates=hybrid, top_k=top_k)

    hyb_table = Table(title=f"Stage 1: Hybrid RRF Top-{min(top_k, len(hybrid))}")
    hyb_table.add_column("#", justify="right")
    hyb_table.add_column("Source")
    hyb_table.add_column("Dense#", justify="right")
    hyb_table.add_column("BM25#", justify="right")
    hyb_table.add_column("RRF", justify="right")
    for idx, c in enumerate(hybrid[:top_k], start=1):
        hyb_table.add_row(
            str(idx),
            f"{c['filename']} p.{c['page']} ({c['section']})",
            str(c.get("dense_rank", "-")),
            str(c.get("bm25_rank", "-")),
            f"{c['rrf_score']:.4f}",
        )
    console.print(hyb_table)

    rr_table = Table(title=f"Stage 2: Reranked Top-{len(reranked)} ({cfg.reranker_model})")
    rr_table.add_column("#", justify="right")
    rr_table.add_column("Source")
    rr_table.add_column("Score", justify="right")
    rr_table.add_column("Preview")
    for idx, c in enumerate(reranked, start=1):
        preview = c["text"].replace("\n", " ")[:110] + "..."
        rr_table.add_row(
            str(idx),
            f"{c['filename']} p.{c['page']} ({c['section']})",
            f"{c['rerank_score']:.3f}",
            preview,
        )
    console.print(rr_table)
    store.close()


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Question to ask the RAG agent")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    provider: Annotated[
        Optional[str], typer.Option("--provider", help="ollama or openai_compatible")
    ] = None,
    model: Annotated[Optional[str], typer.Option("--model", help="Override LLM model")] = None,
    rag_mode: Annotated[
        Optional[str], typer.Option("--rag-mode", help="auto, agent, or direct")
    ] = None,
    no_think: Annotated[bool, typer.Option("--no-think", help="Disable thinking mode")] = False,
    show_thinking: Annotated[
        bool, typer.Option("--show-thinking", help="Display model thinking trace")
    ] = False,
    show_sources: Annotated[
        bool, typer.Option("--show-sources", help="Display tool calls and retrieved chunks")
    ] = False,
    reranker_device: Annotated[
        Optional[str], typer.Option("--reranker-device", help="cpu or cuda")
    ] = None,
) -> None:
    """Ask a single question through the agentic/direct RAG pipeline."""
    cfg, _, store, _, _, agent = _build_runtime(
        workspace=workspace,
        provider=provider,
        model=model,
        rag_mode=rag_mode,
        no_think=no_think,
        reranker_device=reranker_device,
    )
    if store.total_chunks() == 0:
        console.print(f"[red]Workspace '{cfg.active_workspace}' is empty. Run `ingest` first.[/red]")
        store.close()
        raise typer.Exit(code=1)

    try:
        res = agent.ask(question)
    except EmbeddingMismatchError as exc:
        console.print(f"[red]Embedding mismatch:[/red] {exc}")
        store.close()
        raise typer.Exit(code=1)

    if show_thinking and res.thinking:
        console.print(Panel(res.thinking, title="Thinking", border_style="dim"))
    console.print(Panel(Markdown(res.answer), title="Answer", border_style="green"))
    console.print(
        f"[dim]Workspace={cfg.active_workspace} | Provider={res.provider} | Mode={res.mode} | "
        f"Tools={len(res.tool_calls)} | Top Rerank={res.top_rerank_score:.3f} | "
        f"Latency={res.latency_s:.2f}s[/dim]"
    )

    if show_sources:
        if res.tool_calls:
            console.print("\n[bold]Tool Calls:[/bold]")
            for tc in res.tool_calls:
                console.print(
                    f"  step {tc['step']}: [cyan]{tc['name']}[/cyan]({tc['arguments']})"
                )
        if res.retrieved_chunks:
            console.print("\n[bold]Retrieved Sources:[/bold]")
            for c in res.retrieved_chunks:
                score = f" (score={c['rerank_score']:.3f})" if "rerank_score" in c else ""
                console.print(
                    f"  - {c['filename']} p.{c['page']} [{c['section']}] "
                    f"chunk={c['chunk_index']}{score}"
                )
    store.close()


@app.command()
def chat(
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    provider: Annotated[
        Optional[str], typer.Option("--provider", help="ollama or openai_compatible")
    ] = None,
    model: Annotated[Optional[str], typer.Option("--model", help="Override LLM model")] = None,
    rag_mode: Annotated[
        Optional[str], typer.Option("--rag-mode", help="auto, agent, or direct")
    ] = None,
    no_think: Annotated[bool, typer.Option("--no-think", help="Disable thinking mode")] = False,
    show_thinking: Annotated[
        bool, typer.Option("--show-thinking", help="Display thinking trace")
    ] = False,
    reranker_device: Annotated[
        Optional[str], typer.Option("--reranker-device", help="cpu or cuda")
    ] = None,
) -> None:
    """Start an interactive RAG agent chat REPL."""
    cfg, _, store, _, _, agent = _build_runtime(
        workspace=workspace,
        provider=provider,
        model=model,
        rag_mode=rag_mode,
        no_think=no_think,
        reranker_device=reranker_device,
    )
    if store.total_chunks() == 0:
        console.print(
            f"[yellow]Workspace '{cfg.active_workspace}' is currently empty. Run `ingest` first.[/yellow]"
        )

    console.print(
        Panel(
            f"Workspace: [cyan]{cfg.active_workspace}[/cyan] | "
            f"Provider: [cyan]{cfg.provider}[/cyan] | Model: [cyan]{cfg.llm_model}[/cyan] "
            f"(mode={cfg.rag_mode}, think={cfg.think})\n"
            f"Reranker: [cyan]{cfg.reranker_model}[/cyan]\n"
            "Commands: [bold]/docs[/bold], [bold]/sources[/bold], [bold]/clear[/bold], [bold]/exit[/bold]",
            title="Nullis Chat",
        )
    )

    history: list[dict[str, str]] = []
    last_result = None

    while True:
        try:
            user_input = console.input("\n[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if user_input.lower() == "/clear":
            history.clear()
            last_result = None
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if user_input.lower() == "/docs":
            for d in store.list_documents():
                console.print(
                    f"  - {d['filename']} ({d['page_count']} pages, {d['chunk_count']} chunks)"
                )
            continue
        if user_input.lower() == "/sources":
            if not last_result or not last_result.retrieved_chunks:
                console.print("[dim]No sources from previous turn.[/dim]")
            else:
                for c in last_result.retrieved_chunks:
                    score = f" score={c['rerank_score']:.3f}" if "rerank_score" in c else ""
                    console.print(
                        f"  - {c['filename']} p.{c['page']} [{c['section']}]{score}"
                    )
            continue

        try:
            res = agent.ask(user_input, history=history)
        except EmbeddingMismatchError as exc:
            console.print(f"[red]Embedding mismatch:[/red] {exc}")
            continue

        last_result = res
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": res.answer})
        if len(history) > 10:
            history = history[-10:]

        if show_thinking and res.thinking:
            console.print(Panel(res.thinking, title="Thinking", border_style="dim"))
        console.print(Panel(Markdown(res.answer), title="Agent", border_style="green"))
        console.print(
            f"[dim]Mode={res.mode} | Tools={len(res.tool_calls)} | "
            f"Top Rerank={res.top_rerank_score:.3f} | Latency={res.latency_s:.2f}s[/dim]"
        )

    store.close()


@app.command("eval")
def eval_cmd(
    eval_file: Annotated[
        Path, typer.Argument(help="JSON evaluation dataset")
    ] = Path("eval/sample_questions.json"),
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    provider: Annotated[
        Optional[str], typer.Option("--provider", help="ollama or openai_compatible")
    ] = None,
    compare_baseline: Annotated[
        bool, typer.Option("--compare-baseline", help="Also run raw LLM baseline without tools")
    ] = False,
    model: Annotated[Optional[str], typer.Option("--model", help="Override LLM model")] = None,
    rag_mode: Annotated[
        Optional[str], typer.Option("--rag-mode", help="auto, agent, or direct")
    ] = None,
    no_think: Annotated[bool, typer.Option("--no-think", help="Disable thinking mode")] = False,
    reranker_device: Annotated[
        Optional[str], typer.Option("--reranker-device", help="cpu or cuda")
    ] = None,
) -> None:
    """Run Step 5 retrieval ablation and end-to-end QA evaluation."""
    cfg, _, store, _, _, agent = _build_runtime(
        workspace=workspace,
        provider=provider,
        model=model,
        rag_mode=rag_mode,
        no_think=no_think,
        reranker_device=reranker_device,
    )
    if store.total_chunks() == 0:
        console.print(f"[red]Workspace '{cfg.active_workspace}' is empty. Run `ingest` first.[/red]")
        store.close()
        raise typer.Exit(code=1)

    try:
        run_evaluation(
            agent=agent,
            eval_file=eval_file,
            compare_baseline=compare_baseline,
            console=console,
        )
    except EmbeddingMismatchError as exc:
        console.print(f"[red]Embedding mismatch:[/red] {exc}")
        store.close()
        raise typer.Exit(code=1)
    store.close()


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port")] = 8420,
    no_watch: Annotated[
        bool, typer.Option("--no-watch", help="Disable background Watchdog folder sync")
    ] = False,
    allow_remote_unauth: Annotated[
        bool,
        typer.Option(
            "--allow-remote-unauth",
            help="Allow binding to a non-loopback host without RAG_API_TOKEN (not recommended)",
        ),
    ] = False,
) -> None:
    """Start the FastAPI local server on http://127.0.0.1:8420."""
    import uvicorn

    from rag_agent.server import create_app

    norm_host = host.strip().lower().strip("[]")
    is_loopback = norm_host in {"127.0.0.1", "localhost", "::1"}
    api_token = (os.getenv("RAG_API_TOKEN") or os.getenv("NULLIS_API_TOKEN") or "").strip()
    if not is_loopback and not api_token and not allow_remote_unauth:
        console.print(
            "[red]Refusing to bind to non-loopback host without authentication.[/red]\n"
            "Set [cyan]RAG_API_TOKEN[/cyan] (or [cyan]NULLIS_API_TOKEN[/cyan]) in the environment, "
            "or pass [yellow]--allow-remote-unauth[/yellow] if this is an isolated trusted network."
        )
        raise typer.Exit(code=2)

    console.print(
        Panel(
            f"Listening on [cyan]http://{host}:{port}[/cyan]\n"
            f"Swagger Docs: [cyan]http://{host}:{port}/docs[/cyan] | "
            f"Folder Watcher: [cyan]{'disabled' if no_watch else 'enabled'}[/cyan]",
            title="Nullis API Server",
        )
    )
    uvicorn.run(create_app(enable_watcher=not no_watch), host=host, port=port)


@app.command()
def desktop(
    host: Annotated[str, typer.Option("--host", help="Bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port")] = 8420,
    no_watch: Annotated[
        bool, typer.Option("--no-watch", help="Disable background Watchdog folder sync")
    ] = False,
    browser: Annotated[
        bool, typer.Option("--browser", help="Open in default browser with system tray instead of PyWebView")
    ] = False,
    minimize_to_tray: Annotated[
        bool,
        typer.Option(
            "--minimize-to-tray",
            help="Hide window to system tray instead of exiting when closed",
        ),
    ] = False,
) -> None:
    """Launch the Windows Desktop App (PyWebView window + system tray + FastAPI server)."""
    from rag_agent.desktop import run_desktop_app

    run_desktop_app(
        host=host,
        port=port,
        enable_watcher=not no_watch,
        browser_only=browser,
        minimize_to_tray=minimize_to_tray,
    )


@app.command()
def extract(
    fields: Annotated[str, typer.Option("--fields", "-f", help="Comma-separated field names")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Workspace name")
    ] = None,
    instructions: Annotated[
        str, typer.Option("--instructions", help="Extra extraction guidance")
    ] = "",
    provider: Annotated[Optional[str], typer.Option("--provider")] = None,
    model: Annotated[Optional[str], typer.Option("--model")] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output CSV path")] = Path(
        "exports/extracted.csv"
    ),
) -> None:
    """Batch extract structured fields across all documents in a workspace into CSV."""
    cfg, _, store, embedder, reranker, _ = _build_runtime(
        workspace=workspace, provider=provider, model=model
    )
    if store.total_chunks() == 0:
        console.print(f"[red]Workspace '{cfg.active_workspace}' is empty.[/red]")
        store.close()
        raise typer.Exit(code=1)

    field_list = [f.strip() for f in fields.split(",") if f.strip()]
    try:
        res = batch_extract(
            store=store,
            embedder=embedder,
            reranker=reranker,
            provider=create_provider(cfg),
            config=cfg,
            fields=field_list,
            instructions=instructions,
        )
    finally:
        store.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res["csv_text"], encoding="utf-8")
    console.print(
        f"[green]Extracted {res['extracted_docs']} document(s)[/green] -> `{out}`"
    )


@app.command("finetune-export")
def finetune_export_cmd(
    mode: Annotated[str, typer.Option("--mode", help="all, sft, dpo, or grpo")] = "all",
    base_model: Annotated[
        str, typer.Option("--base-model", help="Unsloth 4-bit base model ID")
    ] = "unsloth/Qwen3-4B-unsloth-bnb-4bit",
    include_traces: Annotated[
        bool, typer.Option("--include-traces", help="Also include high-confidence traces.jsonl rows")
    ] = False,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output ZIP bundle path")] = Path(
        "exports/nullis_unsloth_bundle.zip"
    ),
) -> None:
    """Export feedback + traces into an Unsloth QLoRA/DPO/GRPO Colab/Kaggle ZIP bundle."""
    cfg = RagConfig.load()
    chat_store = ChatStore(cfg.index_dir / "chats.db")
    try:
        zip_bytes, stats = build_finetune_bundle_zip(
            chat_store,
            cfg.logs_dir,
            mode=mode,
            base_model=base_model,
            include_high_conf_traces=include_traces,
        )
    finally:
        chat_store.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(zip_bytes)
    console.print(
        f"[green]Exported Unsloth bundle[/green] -> `{out}` "
        f"(SFT={stats['sft_count']}, DPO={stats['dpo_count']}, GRPO={stats['grpo_count']})"
    )


# ---- Workspace subcommands ----


@workspace_app.command("list")
def workspace_list() -> None:
    """List all knowledge base workspaces."""
    cfg = RagConfig.load()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    items = ws_mgr.list_workspaces()

    table = Table(title="Knowledge Base Workspaces")
    table.add_column("Name", style="cyan")
    table.add_column("Active", justify="center")
    table.add_column("Docs", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Embed Model")
    table.add_column("Dim", justify="right")
    table.add_column("Watched Folders")

    for w in items:
        watched = cfg.watched_folders.get(w["name"], [])
        table.add_row(
            w["name"],
            "*" if w["name"] == cfg.active_workspace else "",
            str(w["doc_count"]),
            str(w["chunk_count"]),
            w["embed_model"] or "-",
            str(w["embed_dim"] or "-"),
            ", ".join(watched) if watched else "-",
        )
    console.print(table)


@workspace_app.command("create")
def workspace_create(
    name: Annotated[str, typer.Argument(help="Workspace name (e.g. papers, manuals)")],
) -> None:
    """Create a new isolated workspace."""
    cfg = RagConfig.load()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    ws_dir = ws_mgr.create_workspace(name)
    console.print(f"[green]Workspace ready:[/green] {ws_dir}")


@workspace_app.command("use")
def workspace_use(
    name: Annotated[str, typer.Argument(help="Workspace name to set active")],
) -> None:
    """Set the active workspace in user settings (creating it if missing)."""
    norm = normalize_workspace_name(name)
    cfg = RagConfig.load()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    ws_mgr.create_workspace(norm)
    saved_path, _ = set_user_setting("active_workspace", norm)
    console.print(f"[green]Active workspace set to '{norm}'[/green] in `{saved_path}`")


@workspace_app.command("delete")
def workspace_delete(
    name: Annotated[str, typer.Argument(help="Workspace name to delete")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation")] = False,
) -> None:
    """Delete a workspace and its index files."""
    norm = normalize_workspace_name(name)
    cfg = RagConfig.load()
    if not yes and not typer.confirm(f"Delete workspace '{norm}' and all its indexed chunks?"):
        raise typer.Abort()
    ws_mgr = WorkspaceManager(cfg.index_dir)
    if ws_mgr.delete_workspace(norm):
        console.print(f"[green]Deleted workspace '{norm}'.[/green]")
        if cfg.active_workspace == norm:
            set_user_setting("active_workspace", "default")
            console.print("[dim]Reset active_workspace to 'default'.[/dim]")
    else:
        console.print(f"[yellow]Workspace '{norm}' does not exist.[/yellow]")


@workspace_app.command("watch")
def workspace_watch(
    folder: Annotated[Path, typer.Argument(help="Folder path to watch for this workspace")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Target workspace")
    ] = None,
) -> None:
    """Register a folder for `rag-agent sync` on a workspace."""
    resolved = folder.resolve()
    if not resolved.exists() or not resolved.is_dir():
        console.print(f"[red]Directory not found:[/red] {resolved}")
        raise typer.Exit(code=1)

    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None
    )
    ws_name = cfg.active_workspace
    current = load_user_settings()
    watched = dict(current.get("watched_folders") or cfg.watched_folders)
    ws_list = list(watched.get(ws_name, []))
    if str(resolved) not in ws_list:
        ws_list.append(str(resolved))
    watched[ws_name] = ws_list
    saved_path, _ = set_user_setting("watched_folders", watched)
    console.print(
        f"[green]Added watched folder for '{ws_name}':[/green] {resolved} (`{saved_path}`)"
    )


@workspace_app.command("unwatch")
def workspace_unwatch(
    folder: Annotated[Path, typer.Argument(help="Folder path to remove from watch list")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Target workspace")
    ] = None,
) -> None:
    """Remove a folder from a workspace's watch list."""
    resolved = str(folder.resolve())
    cfg = RagConfig.load(
        active_workspace=normalize_workspace_name(workspace) if workspace else None
    )
    ws_name = cfg.active_workspace
    current = load_user_settings()
    watched = dict(current.get("watched_folders") or cfg.watched_folders)
    ws_list = [p for p in watched.get(ws_name, []) if p != resolved and p != str(folder)]
    watched[ws_name] = ws_list
    current["watched_folders"] = watched
    saved_path = save_user_settings(current)
    console.print(
        f"[green]Updated watched folders for '{ws_name}'[/green] in `{saved_path}`"
    )


# ---- Config subcommands ----


@config_app.command("path")
def config_path() -> None:
    """Print the persistent config.json path."""
    console.print(str(default_config_path()))


@config_app.command("show")
def config_show() -> None:
    """Display effective runtime configuration and persisted user overrides."""
    cfg = RagConfig.load()
    persisted = load_user_settings(cfg.config_file)
    table = Table(title=f"Effective Settings ({cfg.config_file})")
    table.add_column("Key", style="cyan")
    table.add_column("Effective Value")
    table.add_column("Persisted", justify="center")

    for key in SETTINGS_KEYS:
        val = getattr(cfg, key)
        if key in {"openai_api_key", "magnitude_api_key", "hf_token", "license_key"} and val:
            display = "***set***"
        elif isinstance(val, (dict, list)):
            display = json.dumps(val)
        else:
            display = str(val)
        table.add_row(key, display, "Y" if key in persisted else "-")
    console.print(table)


@config_app.command("set")
def config_set(
    key: Annotated[str, typer.Argument(help="Setting key name")],
    value: Annotated[str, typer.Argument(help="Setting value")],
) -> None:
    """Persist a user setting to config.json."""
    try:
        saved_path, coerced = set_user_setting(key, value)
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]Invalid setting:[/red] {exc}")
        raise typer.Exit(code=1)
    console.print(f"[green]Saved[/green] {key} = {coerced!r} -> `{saved_path}`")


@config_app.command("reset")
def config_reset() -> None:
    """Delete persisted user settings file and revert to defaults."""
    cfg_path = reset_user_settings()
    console.print(f"[green]Reset user settings:[/green] `{cfg_path}`")


# ---- Phase 9: Windows Integration, Auto-Updater, Audit & Licensing ----


@app.command("quick-add")
def quick_add_cmd(
    path: Annotated[Path, typer.Argument(help="File or folder path to ingest into workspace")],
    workspace: Annotated[
        Optional[str], typer.Option("--workspace", "-w", help="Target workspace")
    ] = None,
    server_url: Annotated[
        str, typer.Option("--server-url", help="Running Nullis server URL")
    ] = "http://127.0.0.1:8420",
    project_root: Annotated[
        Optional[Path], typer.Option("--project-root", hidden=True)
    ] = None,
) -> None:
    """Quick-index a file or folder (used by Windows Explorer right-click integration)."""
    from rag_agent.desktop import ensure_windowless_stdio

    ensure_windowless_stdio()
    try:
        res = quick_add_path(
            path,
            workspace=workspace,
            server_url=server_url,
            project_root=project_root,
        )
    except (FileNotFoundError, EmbeddingMismatchError, RuntimeError) as exc:
        console.print(f"[red]Quick-add failed:[/red] {exc}")
        raise typer.Exit(code=1)
    sync_stats = res.get("sync", {})
    console.print(
        f"[green]Quick-added via {res['mode']}[/green] -> workspace '{res['workspace']}' "
        f"(Indexed={sync_stats.get('indexed', 0)}, Skipped={sync_stats.get('skipped', 0)}, "
        f"Chunks={sync_stats.get('total_chunks', 0)})"
    )


@app.command("check-updates")
def check_updates_cmd(
    repo: Annotated[
        Optional[str], typer.Option("--repo", help="GitHub repository (owner/name)")
    ] = None,
) -> None:
    """Check GitHub Releases for a newer version of Nullis."""
    cfg = RagConfig.load()
    target = repo if repo is not None else cfg.github_repo
    info = check_for_updates(__version__, target)
    if not info["configured"]:
        console.print(f"[yellow]{info['error']}[/yellow]")
        raise typer.Exit(code=1)
    if info["error"]:
        console.print(f"[red]Update check error:[/red] {info['error']}")
        raise typer.Exit(code=1)
    if info["update_available"]:
        console.print(
            f"[green]Update available:[/green] v{info['latest_version']} "
            f"(current v{info['current_version']})\nRelease: {info['release_url']}"
        )
    else:
        console.print(
            f"[cyan]Up to date[/cyan] (current v{info['current_version']}, latest v{info['latest_version']})."
        )


@app.command("win-setup")
def win_setup_cmd(
    context_menu: Annotated[
        Optional[bool],
        typer.Option("--context-menu/--no-context-menu", help="Register Explorer right-click menu"),
    ] = None,
    autostart: Annotated[
        Optional[bool],
        typer.Option("--autostart/--no-autostart", help="Launch app automatically on Windows login"),
    ] = None,
) -> None:
    """Configure Windows Explorer context menu & login autostart (user-scope HKCU)."""
    try:
        if context_menu is not None:
            set_context_menu(context_menu)
        if autostart is not None:
            set_autostart(autostart)
        status_info = get_integration_status()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[bold]Windows Integration:[/bold] supported={status_info['supported']} | "
        f"context_menu={status_info['context_menu_enabled']} | "
        f"autostart={status_info['autostart_enabled']}"
    )


@audit_app.command("list")
def audit_list_cmd(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max events to show")] = 30,
) -> None:
    """Show recent tamper-evident audit events."""
    cfg = RagConfig.load()
    cfg.ensure_dirs()
    log = AuditLog(cfg.index_dir / "audit.db")
    try:
        events = log.list_events(limit=limit)
        integrity = log.verify_chain()
    finally:
        log.close()

    table = Table(
        title=f"Audit Log ({'VERIFIED' if integrity['valid'] else 'TAMPERED'}, {integrity['total_events']} total)"
    )
    table.add_column("ID", justify="right")
    table.add_column("Timestamp")
    table.add_column("Action", style="cyan")
    table.add_column("Workspace")
    table.add_column("Hash")
    for ev in events:
        table.add_row(
            str(ev["id"]),
            ev["timestamp"][:19],
            ev["action"],
            ev["workspace"],
            ev["entry_hash"][:12] + "...",
        )
    console.print(table)


@audit_app.command("verify")
def audit_verify_cmd() -> None:
    """Verify SHA-256 hash chain integrity of the audit log."""
    cfg = RagConfig.load()
    cfg.ensure_dirs()
    log = AuditLog(cfg.index_dir / "audit.db")
    try:
        res = log.verify_chain()
    finally:
        log.close()
    if res["valid"]:
        console.print(
            f"[green]Audit chain VERIFIED[/green] ({res['total_events']} events, latest={res['latest_hash'][:16]}...)"
        )
    else:
        console.print(
            f"[red]Audit chain BROKEN[/red] at event id={res['broken_at_id']}"
        )
        raise typer.Exit(code=1)


@audit_app.command("export")
def audit_export_cmd(
    fmt: Annotated[str, typer.Option("--format", "-f", help="csv or json")] = "csv",
    out: Annotated[Path, typer.Option("--out", "-o", help="Output file path")] = Path(
        "exports/audit_log.csv"
    ),
) -> None:
    """Export audit log to CSV or JSON compliance report (requires Nullis Pro)."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in {"csv", "json"}:
        console.print("[red]format must be csv or json[/red]")
        raise typer.Exit(code=1)
    cfg = RagConfig.load()
    cfg.ensure_dirs()
    log = AuditLog(cfg.index_dir / "audit.db")
    try:
        content = export_audit_log_report(log, norm_fmt, license_key=cfg.license_key)
    except ProFeatureRequiredError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)
    finally:
        log.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    console.print(f"[green]Exported audit log ({norm_fmt})[/green] -> `{out}`")


@license_app.command("status")
def license_status_cmd() -> None:
    """Display active open-core tier and unlocked capabilities."""
    cfg = RagConfig.load()
    info = verify_license_key(cfg.license_key)
    console.print(
        f"[bold]Edition:[/bold] {info['label']} (tier={info['tier']}, valid={info['valid']}, "
        f"sig={info.get('algorithm', 'Ed25519')})\n"
        f"[bold]Org:[/bold] {info['org']} | [bold]Seats:[/bold] {info['seats']} | "
        f"[bold]Expires:[/bold] {info['expires'] or 'never'}\n"
        f"[bold]Features:[/bold] {', '.join(info['features'])}"
    )


@license_app.command("activate")
def license_activate_cmd(
    key: Annotated[str, typer.Argument(help="Ed25519 signed license key (NULLIS2....), or '' to clear")],
) -> None:
    """Validate and persist an Ed25519-signed license key to config.json."""
    cleaned = "".join(key.split())
    info = verify_license_key(cleaned)
    if cleaned and not info["valid"]:
        console.print(f"[red]Invalid license key:[/red] {info['error']}")
        raise typer.Exit(code=1)
    saved_path, _ = set_user_setting("license_key", cleaned)
    console.print(
        f"[green]Activated {info['label']}[/green] for '{info['org']}' -> `{saved_path}`"
    )


@license_app.command("keygen")
def license_keygen_cmd(
    out_dir: Annotated[
        Optional[Path], typer.Option("--out-dir", help="Optional directory to write key files")
    ] = None,
) -> None:
    """Generate a new asymmetric Ed25519 signing keypair (requires Nullis Pro package)."""
    try:
        pair = generate_license_keypair()
    except ProFeatureRequiredError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "nullis_license_public.b64").write_text(pair["public_key"] + "\n", encoding="utf-8")
        priv_path = out_dir / "nullis_license_private.b64"
        if os.name == "nt":
            priv_path.write_text(pair["private_key"] + "\n", encoding="utf-8")
        else:
            fd = os.open(str(priv_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(pair["private_key"] + "\n")
            try:
                os.chmod(priv_path, 0o600)
            except OSError:
                pass
        console.print(f"[green]Wrote Ed25519 keypair into[/green] `{out_dir}`")
    console.print(f"[bold]Public Key (safe to embed):[/bold] {pair['public_key']}")
    console.print(
        f"[bold yellow]Private Key (KEEP SECRET / NULLIS_LICENSE_PRIVATE_KEY):[/bold yellow] {pair['private_key']}"
    )


@license_app.command("issue")
def license_issue_cmd(
    org: Annotated[str, typer.Option("--org", help="Organization name")],
    tier: Annotated[str, typer.Option("--tier", help="community, pro, or team")] = "pro",
    seats: Annotated[int, typer.Option("--seats", help="Seat count")] = 1,
    expires: Annotated[Optional[str], typer.Option("--expires", help="YYYY-MM-DD")] = None,
    private_key: Annotated[
        Optional[str],
        typer.Option("--private-key", help="Base64 Ed25519 private key (or set NULLIS_LICENSE_PRIVATE_KEY)"),
    ] = None,
) -> None:
    """Sign an offline Ed25519 license key (requires Nullis Pro package)."""
    try:
        token = issue_license_key(org, tier=tier, seats=seats, expires=expires, private_key=private_key)
    except (ProFeatureRequiredError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)
    print(token)


@app.command("benchmark-pillars")
def benchmark_pillars_cmd(
    pillars: Annotated[
        Optional[str],
        typer.Option("--pillars", help="Comma-separated pillar IDs (default: all 4)"),
    ] = None,
    baseline: Annotated[
        bool,
        typer.Option("--baseline", help="Also compare raw LLM baseline"),
    ] = False,
) -> None:
    """Run the 4-pillar public benchmark suite (FRAMES, Legal, FinanceBench, KramaBench)."""
    from rag_agent.server.runtime import ServerRuntime

    rt = ServerRuntime()
    selected = [p.strip() for p in pillars.split(",") if p.strip()] if pillars else None
    report = run_four_pillar_benchmark(rt, pillars=selected, compare_baseline=baseline)
    console.print(Markdown(report["markdown_table"]))
    console.print(
        f"[bold]Overall Pass Rate:[/bold] {report['overall']['avg_pass_rate']:.0%} | "
        f"[bold]Error Breakdown:[/bold] {report['overall']['error_breakdown']}"
    )


@app.command("verify-export")
def verify_export_cmd(
    file_path: Annotated[Path, typer.Argument(help="Exported .md, .docx, or .pdf path to verify")],
) -> None:
    """Verify embedded EU AI Act Article 50 Ed25519 provenance on an exported file."""
    from rag_agent.provenance import verify_exported_file

    res = verify_exported_file(file_path)
    if res.get("valid"):
        console.print(f"[green]VALID:[/green] {res['reason']}")
        return
    console.print(f"[red]INVALID:[/red] {res['reason']}")
    raise typer.Exit(code=1)


@app.command("mcp")
def mcp_cmd(
    transport: Annotated[
        str, typer.Option("--transport", help="stdio (Claude/Cursor) or http (stateless 127.0.0.1)")
    ] = "stdio",
    workspace: Annotated[Optional[str], typer.Option("--workspace", "-w", help="Scoped read-only workspace")] = None,
    port: Annotated[int, typer.Option("--port", help="HTTP bind port (127.0.0.1 only)")] = 8425,
    token: Annotated[Optional[str], typer.Option("--token", help="Bearer token for HTTP mode")] = None,
) -> None:
    """Start Nullis hardened read-only Local MCP Server (STDIO or stateless Streamable HTTP)."""
    import secrets
    import sys as _sys
    import uvicorn
    from rag_agent.mcp_server import LocalMCPServer, create_mcp_http_app
    from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name

    ws_override = normalize_workspace_name(workspace) if workspace else None
    cfg = RagConfig.load(active_workspace=ws_override)
    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(cfg.active_workspace)
    audit_log = AuditLog(cfg.index_dir / "audit.db")
    try:
        mcp_srv = LocalMCPServer(
            store,
            config=cfg,
            audit_log=audit_log,
            workspace=cfg.active_workspace,
        )
        mode = transport.strip().lower()
        if mode == "stdio":
            mcp_srv.serve_stdio()
        elif mode == "http":
            tok = (token or os.getenv("NULLIS_MCP_TOKEN") or "").strip() or secrets.token_urlsafe(24)
            print(f"[nullis mcp] 127.0.0.1:{int(port)} Bearer token: {tok}", file=_sys.stderr, flush=True)
            app_http = create_mcp_http_app(mcp_srv, bearer_token=tok)
            uvicorn.run(app_http, host="127.0.0.1", port=int(port), log_level="warning")
        else:
            raise typer.BadParameter("transport must be 'stdio' or 'http'.")
    finally:
        audit_log.close()
        store.close()
