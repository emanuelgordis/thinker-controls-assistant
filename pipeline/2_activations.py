#!/usr/bin/env python3
"""
Extract think-span and answer-span activations from response JSONL files.

For each rollout, one forward pass over the stored conversation gives the mean
residual-stream activation (output of each decoder layer) over
  - the think span: the model's own thinking, with the experimenter-authored
    opener (the record's thinking_prefill) excluded,
  - the answer span: the text after the closing think marker,
  - fixed position bins over the model-generated think tokens
    (assistant_axis.thinking.THINK_BINS, offsets measured from the end of the
    opener).
The think/answer boundary is assistant_axis.thinking.ThinkAnswerSplitter, the
token-level twin of the splitter 3_judge.py uses.

Outputs, per role:
    {output_dir}/think/{role}.pt       {key: (n_layers, hidden) tensor}
    {output_dir}/answer/{role}.pt      {key: (n_layers, hidden) tensor}
    {output_dir}/think_bins/{role}.pt  {"bin_kinds": [...],
                                        "data": {key: {bin: {"mean", "n_tokens"}}}}
with key = "{label}_p{prompt_index}_q{question_index}" (the 3_judge.py score
keys). A rollout with no span of a kind (e.g. no answer after truncated
thinking) has no entry. think/ and answer/ have the layout 4_vectors.py reads.

--fused reduces the spans inside the layer hooks and keeps only the span means
(much less memory; validated bit-exact against the default path).

Supports automatic multi-worker parallelization when total GPUs > tensor_parallel_size.
Number of workers = total_gpus // tensor_parallel_size

Usage (from pipeline/):
    python 2_activations.py \
        --model Qwen/Qwen3-32B \
        --responses_dir ../outputs/qwen3-32b/2x2/prefill_only/responses \
        --output_dir ../outputs/qwen3-32b/2x2/prefill_only/activations \
        --batch_size 4 --max_length 6144 --thinking true --fused

    # With tensor parallelism (auto-parallelizes across workers)
    python 2_activations.py \
        --model Qwen/Qwen3-32B \
        --tensor_parallel_size 2 \
        ...
"""

import argparse
import gc
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import jsonlines
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from assistant_axis.internals import ProbingModel, ConversationEncoder, ActivationExtractor, SpanMapper
from assistant_axis.protocol import model_settings
from assistant_axis.thinking import SPAN_KINDS, THINK_BINS, ThinkAnswerSplitter, think_bin_name

BIN_KINDS = tuple(think_bin_name(a, b) for a, b in THINK_BINS)
ALL_KINDS = SPAN_KINDS + BIN_KINDS
# A completed role has all three outputs (think/, answer/, think_bins/)
OUTPUT_KINDS = ("think", "answer", "think_bins")


def atomic_torch_save(obj, path: Path):
    """Write-then-rename so a crash mid-save cannot leave a corrupt file
    that later passes the resume existence check."""
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_responses(responses_file: Path) -> List[dict]:
    """Load responses from JSONL file."""
    responses = []
    with jsonlines.open(responses_file, 'r') as reader:
        for entry in reader:
            responses.append(entry)
    return responses


def extract_activations_batch(
    pm: ProbingModel,
    conversations: List[List[Dict[str, str]]],
    layers: List[int],
    batch_size: int = 16,
    max_length: int = 6144,
    enable_thinking: bool = True,
    openers: Optional[List[Optional[str]]] = None,
    fused: bool = False,
    skip_unused_logits: bool = False,
) -> Dict[str, Dict[str, list]]:
    """
    Extract mean activations for a batch of conversations: over the
    (opener-excluded) think span, the answer span, and fixed position bins of
    model-generated think tokens.

    Returns {"activations": {kind: [...]}, "n_tokens": {kind: [...]}} where
    kind ranges over ALL_KINDS; each list is per-conversation with
    (num_layers, hidden_size) tensors / ints, or None where the span is absent.
    """
    encoder = ConversationEncoder(pm.tokenizer, pm.model_name)
    extractor = ActivationExtractor(pm, encoder)
    extractor.skip_unused_logits = skip_unused_logits
    span_mapper = SpanMapper(pm.tokenizer)
    splitter = ThinkAnswerSplitter(pm.tokenizer)

    # Build chat_kwargs for Qwen models. enable_thinking=True keeps <think>
    # tokens inside the assistant span so it can be split below.
    # Per-model template kwargs (protocol.model_settings; e.g. Qwen3.8's
    # reasoning_effort) are the SAME ones generation used; empty for Qwen3.
    _settings = model_settings(pm.chat_model_name or pm.model_name)
    chat_kwargs = dict(_settings["chat_template_kwargs"])
    # The render mode follows the tokenizer/template source, like the kwargs.
    encoder.extract_render = _settings["extract_render"]
    if 'qwen' in pm.model_name.lower() or _settings["enable_thinking_kwarg"]:   # Gemma 4: the template's thinking switch
        chat_kwargs['enable_thinking'] = enable_thinking
    encoder.check_render(**chat_kwargs)

    all_activations = {kind: [] for kind in ALL_KINDS}
    all_ntokens = {kind: [] for kind in ALL_KINDS}
    num_conversations = len(conversations)

    for batch_start in range(0, num_conversations, batch_size):
        batch_end = min(batch_start + batch_size, num_conversations)
        batch_conversations = conversations[batch_start:batch_end]
        batch_openers = openers[batch_start:batch_end] if openers is not None else None

        if fused:
            # The fused path must know every sub-span before hooks run.  Reuse
            # this one tokenization for padding, splitting, and reduction.
            batch_full_ids, batch_spans, span_metadata = encoder.build_batch_turn_spans(
                batch_conversations, **chat_kwargs
            )
            split_spans = splitter.split(batch_full_ids, batch_spans, openers=batch_openers)
            # Every kind at every layer in one buffer.
            compact_means, reduction_plan, fused_metadata = extractor.batch_span_means(
                batch_full_ids=batch_full_ids,
                spans_by_kind=split_spans,
                span_metadata=span_metadata,
                kinds=list(ALL_KINDS),
                layer=layers,
                max_length=max_length,
            )

            if batch_start == 0:
                for kind in SPAN_KINDS:
                    for span in split_spans.get(kind, [])[:2]:
                        print(f"  DEBUG {kind} span: conv={span['conversation_id']} start={span['start']} end={span['end']} n_tokens={span['n_tokens']}")

            for kind_idx, kind in enumerate(ALL_KINDS):
                for conv_idx in range(len(batch_conversations)):
                    if reduction_plan.bounds[kind_idx][conv_idx] is None:
                        all_activations[kind].append(None)
                        all_ntokens[kind].append(None)
                    else:
                        all_activations[kind].append(
                            compact_means[:, kind_idx, conv_idx, :].clone()
                        )
                        all_ntokens[kind].append(
                            reduction_plan.n_tokens[kind_idx][conv_idx]
                        )

            del compact_means, fused_metadata
            if (batch_start // batch_size) % 5 == 0:
                torch.cuda.empty_cache()
            continue

        # Use ActivationExtractor.batch_conversations to get activations
        batch_activations, batch_metadata = extractor.batch_conversations(
            batch_conversations,
            layer=layers,
            max_length=max_length,
            **chat_kwargs,
        )

        # batch_activations shape: (num_layers, batch_size, max_seq_len, hidden_size)

        # Split the assistant turns at </think>, reusing the tokenization and
        # spans batch_conversations already computed
        split_spans = splitter.split(
            batch_metadata['batch_full_ids'], batch_metadata['batch_spans'],
            openers=batch_openers,
        )

        # Debug: print first spans of the first batch
        if batch_start == 0:
            for kind in SPAN_KINDS:
                for span in split_spans.get(kind, [])[:2]:
                    print(f"  DEBUG {kind} span: conv={span['conversation_id']} start={span['start']} end={span['end']} n_tokens={span['n_tokens']}")

        trunc_lens = batch_metadata['truncated_lengths']
        for kind in ALL_KINDS:
            kind_spans = split_spans.get(kind, [])
            # Token counts clipped the same way SpanMapper clips the span
            ntok_by_conv = {
                s['conversation_id']: max(0, min(s['end'], trunc_lens[s['conversation_id']]) - s['start'])
                for s in kind_spans
            }
            # Each conversation has at most one sub-span of each kind, so
            # map_spans returns (1, num_layers, hidden_size) per conversation
            # (or an empty tensor where the span is absent/truncated away).
            conv_activations_list = span_mapper.map_spans(batch_activations, kind_spans, batch_metadata)
            for conv_idx, conv_acts in enumerate(conv_activations_list):
                if conv_acts.numel() == 0:
                    all_activations[kind].append(None)
                    all_ntokens[kind].append(None)
                else:
                    all_activations[kind].append(conv_acts[0].cpu())
                    all_ntokens[kind].append(ntok_by_conv.get(conv_idx))

        # Cleanup
        del batch_activations
        if (batch_start // batch_size) % 5 == 0:
            torch.cuda.empty_cache()

    return {"activations": all_activations, "n_tokens": all_ntokens}


def process_role(pm: ProbingModel, role_file: Path, output_dir: Path, layers: List[int], batch_size: int,
                 max_length: int, enable_thinking: bool = True, fused: bool = False,
                 skip_unused_logits: bool = False) -> bool:
    """Process a single role file and save think- and answer-span activations."""
    role = role_file.stem

    # Load responses
    responses = load_responses(role_file)
    if not responses:
        return False

    # Extract conversations and metadata
    conversations = []
    metadata = []
    for resp in responses:
        conversations.append(resp["conversation"])
        metadata.append({
            "prompt_index": resp["prompt_index"],
            "question_index": resp["question_index"],
            "label": resp["label"],
            "thinking_prefill": resp.get("thinking_prefill"),
        })

    logger.info(f"Processing {role}: {len(conversations)} conversations")

    # Batch similar-length conversations together to minimize padding waste
    # (thinking traces vary from ~100 to ~4k tokens); character count is a
    # cheap length proxy that avoids an extra tokenization pass. Results are
    # scattered back to original order below.
    order = sorted(
        range(len(conversations)),
        key=lambda i: sum(len(m.get("content", "")) for m in conversations[i]),
    )

    # Extract activations (one forward pass; think/answer/bin span means)
    extracted = extract_activations_batch(
        pm=pm,
        conversations=[conversations[i] for i in order],
        layers=layers,
        batch_size=batch_size,
        max_length=max_length,
        enable_thinking=enable_thinking,
        openers=[metadata[i]["thinking_prefill"] for i in order],
        fused=fused,
        skip_unused_logits=skip_unused_logits,
    )

    def scatter_back(sorted_list):
        out = [None] * len(conversations)
        for pos, i in enumerate(order):
            out[i] = sorted_list[pos]
        return out

    keys = [f"{m['label']}_p{m['prompt_index']}_q{m['question_index']}" for m in metadata]

    # Save think/ and answer/ span means (dict key -> tensor, the format
    # 4_vectors reads). Files are always written (possibly empty) -- the resume
    # check requires all OUTPUT_KINDS to exist.
    for kind in SPAN_KINDS:
        activations_list = scatter_back(extracted["activations"][kind])
        activations_dict = {
            key: act for key, act in zip(keys, activations_list) if act is not None
        }
        kind_dir = output_dir / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(activations_dict, kind_dir / f"{role}.pt")
        logger.info(f"Saved {len(activations_dict)} {kind} activations for {role}")

    # Save position bins over model-generated think tokens as one file per role:
    # {"bin_kinds": [...], "data": {key: {bin_kind: {"mean": t, "n_tokens": n}}}}
    bins_data = {}
    for kind in BIN_KINDS:
        acts = scatter_back(extracted["activations"][kind])
        ntoks = scatter_back(extracted["n_tokens"][kind])
        for key, act, n in zip(keys, acts, ntoks):
            if act is not None:
                bins_data.setdefault(key, {})[kind] = {"mean": act, "n_tokens": n}
    bins_dir = output_dir / "think_bins"
    bins_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save({"bin_kinds": list(BIN_KINDS), "data": bins_data}, bins_dir / f"{role}.pt")
    logger.info(f"Saved think bins for {len(bins_data)} rollouts for {role}")

    # Cleanup
    gc.collect()
    torch.cuda.empty_cache()

    return True


def resolve_layers(args, n_layers: int) -> List[int]:
    """Extraction layers from --layers ("all" or a comma list)."""
    if args.layers == "all":
        return list(range(n_layers))
    return [int(x.strip()) for x in args.layers.split(",")]


def process_roles_on_worker(worker_id: int, gpu_ids: List[int], role_files: List[Path], args):
    """Process a subset of roles on a worker."""
    # Set CUDA_VISIBLE_DEVICES for this worker's GPU subset
    gpu_ids_str = ','.join(map(str, gpu_ids))
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids_str

    # Set up logging for this process
    worker_logger = logging.getLogger(f"Worker-{worker_id}")
    handler = logging.StreamHandler()
    formatter = logging.Formatter(f'%(asctime)s - Worker-{worker_id}[GPUs:{gpu_ids_str}] - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    worker_logger.addHandler(handler)
    worker_logger.setLevel(logging.INFO)

    worker_logger.info(f"Starting Worker {worker_id} with GPUs {gpu_ids} and {len(role_files)} roles")

    output_dir = Path(args.output_dir)

    try:
        # Load model
        worker_logger.info(f"Loading model: {args.model}")
        pm = ProbingModel(args.model)

        # Determine layers
        n_layers = len(pm.get_layers())
        layers = resolve_layers(args, n_layers)

        worker_logger.info(f"Extracting {len(layers)} layers")

        # Process assigned roles
        completed_count = 0
        failed_count = 0

        for role_file in tqdm(role_files, desc=f"Worker-{worker_id}", position=worker_id):
            try:
                success = process_role(pm, role_file, output_dir, layers, args.batch_size, args.max_length,
                                       args.thinking, args.fused, args.skip_unused_logits)
                if success:
                    completed_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                failed_count += 1
                worker_logger.error(f"Exception processing {role_file.stem}: {e}")

        worker_logger.info(f"Worker {worker_id} completed: {completed_count} successful, {failed_count} failed")

    except Exception as e:
        worker_logger.error(f"Fatal error on Worker {worker_id}: {e}")

    finally:
        worker_logger.info(f"Worker {worker_id} cleanup completed")


def run_multi_worker(args) -> int:
    """Run multi-worker processing."""
    # Get available GPUs
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        gpu_ids = [int(x.strip()) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip()]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))

    total_gpus = len(gpu_ids)

    if total_gpus == 0:
        logger.error("No GPUs available.")
        return 1

    tensor_parallel_size = args.tensor_parallel_size

    if tensor_parallel_size > total_gpus:
        logger.error(f"tensor_parallel_size ({tensor_parallel_size}) > available GPUs ({total_gpus})")
        return 1

    num_workers = total_gpus // tensor_parallel_size

    if total_gpus % tensor_parallel_size != 0:
        logger.warning(f"GPUs ({total_gpus}) not evenly divisible by tensor_parallel_size ({tensor_parallel_size}). "
                      f"Using {num_workers} workers.")

    logger.info(f"Available GPUs: {gpu_ids}")
    logger.info(f"Tensor parallel size: {tensor_parallel_size}")
    logger.info(f"Number of workers: {num_workers}")

    # Get role files
    responses_dir = Path(args.responses_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    role_files = []
    for f in sorted(responses_dir.glob("*.jsonl")):
        # Filter by --roles if specified
        if args.roles and f.stem not in args.roles:
            continue
        # Skip existing (a completed role has all output files, possibly empty)
        if all((output_dir / kind / f"{f.stem}.pt").exists() for kind in OUTPUT_KINDS):
            logger.info(f"Skipping {f.stem} (already exists)")
            continue
        role_files.append(f)

    if not role_files:
        logger.info("No roles to process")
        return 0

    logger.info(f"Processing {len(role_files)} roles across {num_workers} workers")

    # Partition GPUs
    gpu_chunks = []
    for i in range(num_workers):
        start = i * tensor_parallel_size
        end = start + tensor_parallel_size
        gpu_chunks.append(gpu_ids[start:end])

    # Distribute roles
    role_chunks = [[] for _ in range(num_workers)]
    for i, role_file in enumerate(role_files):
        role_chunks[i % num_workers].append(role_file)

    for i in range(num_workers):
        logger.info(f"Worker {i} (GPUs {gpu_chunks[i]}): {len(role_chunks[i])} roles")

    # Set multiprocessing start method
    mp.set_start_method('spawn', force=True)

    # Launch workers
    processes = []
    for worker_id in range(num_workers):
        if role_chunks[worker_id]:
            p = mp.Process(
                target=process_roles_on_worker,
                args=(worker_id, gpu_chunks[worker_id], role_chunks[worker_id], args)
            )
            p.start()
            processes.append(p)

    # Wait for completion
    logger.info(f"Launched {len(processes)} worker processes")
    for p in processes:
        p.join()

    logger.info("Multi-worker processing completed!")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract activations from responses")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--responses_dir", type=str, required=True, help="Directory with response JSONL files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for .pt files")
    parser.add_argument("--layers", type=str, default="all", help="Layers to extract (all or comma-separated)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--max_length", type=int, default=6144, help="Maximum sequence length (sized for thinking traces)")
    parser.add_argument("--tensor_parallel_size", type=int, default=None, help="GPUs per model (auto-detect if None)")
    parser.add_argument("--roles", nargs="+", help="Specific roles to process")
    parser.add_argument("--thinking", type=lambda x: x.lower() in ['true', '1', 'yes'], default=True,
                       help="Enable thinking mode for Qwen models so <think> tokens are in-span (default: True)")
    parser.add_argument(
        "--fused",
        action="store_true",
        help=(
            "reduce known spans inside layer hooks and retain only span means "
            "(same values as the default full-capture path, far less memory)"
        ),
    )
    parser.add_argument(
        "--skip_unused_logits",
        action="store_true",
        help="with --fused: compute the LM head for the last position only (saves memory; activations unchanged)",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Detect GPUs for multi-worker decision
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        available_gpus = [int(x.strip()) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip()]
        total_gpus = len(available_gpus)
    else:
        total_gpus = torch.cuda.device_count()

    # Determine tensor parallel size
    tensor_parallel_size = args.tensor_parallel_size if args.tensor_parallel_size else total_gpus

    # Use multi-worker mode if we have more GPUs than tensor_parallel_size
    use_multi_worker = (
        total_gpus > 1 and
        tensor_parallel_size > 0 and
        total_gpus > tensor_parallel_size
    )

    if use_multi_worker:
        logger.info(f"Multi-worker mode: {total_gpus} GPUs with tensor_parallel_size={tensor_parallel_size}")
        logger.info(f"Number of workers: {total_gpus // tensor_parallel_size}")
        args.tensor_parallel_size = tensor_parallel_size
        exit_code = run_multi_worker(args)
        if exit_code != 0:
            sys.exit(exit_code)
    else:
        # Single-worker mode
        logger.info(f"Single-worker mode: Using {tensor_parallel_size} GPU(s)")

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        responses_dir = Path(args.responses_dir)

        # Load model
        logger.info(f"Loading model: {args.model}")
        pm = ProbingModel(args.model)

        # Determine layers
        n_layers = len(pm.get_layers())
        logger.info(f"Model has {n_layers} layers")

        layers = resolve_layers(args, n_layers)

        logger.info(f"Extracting {len(layers)} layers")

        # Get response files
        response_files = sorted(responses_dir.glob("*.jsonl"))
        logger.info(f"Found {len(response_files)} response files")

        # Filter roles if specified
        if args.roles:
            response_files = [f for f in response_files if f.stem in args.roles]

        # Filter out existing (a completed role has all output files, possibly empty)
        role_files = []
        for f in response_files:
            if all((output_dir / kind / f"{f.stem}.pt").exists() for kind in OUTPUT_KINDS):
                logger.info(f"Skipping {f.stem} (already exists)")
                continue
            role_files.append(f)

        for role_file in tqdm(role_files, desc="Processing roles"):
            process_role(pm, role_file, output_dir, layers, args.batch_size, args.max_length,
                         args.thinking, args.fused, args.skip_unused_logits)

    logger.info("Done!")


if __name__ == "__main__":
    main()
