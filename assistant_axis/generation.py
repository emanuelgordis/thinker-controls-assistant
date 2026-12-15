"""
Response generation utilities for transformer models.

This module provides functions for generating model responses using vLLM
for batch inference.

For HuggingFace generation, use ProbingModel.generate() from assistant_axis.internals.

Example (vLLM - batch inference):
    from assistant_axis.generation import VLLMGenerator

    generator = VLLMGenerator("google/gemma-2-27b-it")
    responses = generator.generate_batch(conversations)
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

import torch
from tqdm import tqdm

from .thinking import THINK_PREFIX, GEMMA4_THINK_PREFIX, think_prefix_for

logger = logging.getLogger(__name__)


def generate_response(
    model,
    tokenizer,
    conversation: List[Dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> str:
    """
    Generate a single response for a conversation using HuggingFace.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        conversation: List of message dicts
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        do_sample: Whether to sample (False = greedy)

    Returns:
        Generated response text
    """
    # Disable thinking for Qwen models
    chat_template_kwargs = {}
    if hasattr(tokenizer, 'name_or_path') and "qwen" in tokenizer.name_or_path.lower():
        chat_template_kwargs["enable_thinking"] = False

    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
        **chat_template_kwargs
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    )

    return response


def build_generation_prompts(
    tokenizer,
    conversations: List[List[Dict[str, str]]],
    prefills: Optional[List[Optional[str]]],
    chat_template_kwargs: Dict,
    enable_thinking: bool,
):
    """Render generation prompts and the prefix to prepend to each completion.

    Returns (prompts, stored_prefixes). The stored response is always
    stored_prefix + generated text and begins with THINK_PREFIX when thinking
    is on, so every model stores the same `<think>\\n{thinking}</think>...`
    layout.

    - Qwen3 (template ends the prompt with "assistant\\n"): the prompt gets
      THINK_PREFIX + prefill (when there is a prefill); unprefilled rollouts
      generate <think> themselves.
    - Templates that already open the think block (Qwen3.8: the prompt ends
      with "<think>\\n"): only the prefill is appended (no doubled tag), and
      THINK_PREFIX is prepended to EVERY stored response, since the model
      never generates the opening tag itself.
    - Gemma 4: the prompt ends with "<|turn>model\\n" and the
      model opens its own thought channel. A prefill is appended after
      GEMMA4_THINK_PREFIX ("<|channel>thought\\n"), which is stored in front
      of the completion; unprefilled rollouts generate the channel
      themselves. The Qwen3 rule with the model's own prefix. The Gemma 4
      layout is therefore "<|channel>thought\\n{thinking}<channel|>{answer}".
    """
    if prefills is None:
        prefills = [None] * len(conversations)
    if think_prefix_for(tokenizer) == GEMMA4_THINK_PREFIX:
        prompts, stored = [], []
        for conv, p in zip(conversations, prefills):
            prompt = tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True, **chat_template_kwargs
            )
            if enable_thinking and (not prompt.endswith("<|turn>model\n") or "<|think|>" not in prompt
                                    or GEMMA4_THINK_PREFIX in prompt):
                raise ValueError("Gemma 4 thinking prompt must hold <|think|>, end with '<|turn>model\\n' and hold "
                                 "no thought channel (enable_thinking must reach the template)")
            prefix = GEMMA4_THINK_PREFIX + p if p else ""
            prompts.append(prompt + prefix)
            stored.append(prefix)
        return prompts, stored
    prompts, stored = [], []
    for conv, p in zip(conversations, prefills):
        prompt = tokenizer.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=True, **chat_template_kwargs
        )
        if enable_thinking and prompt.endswith(THINK_PREFIX):
            prompts.append(prompt + (p or ""))
            stored.append(THINK_PREFIX + (p or ""))
        else:
            prefix = THINK_PREFIX + p if p else ""
            prompts.append(prompt + prefix)
            stored.append(prefix)
    return prompts, stored


def supports_system_prompt(tokenizer) -> bool:
    """Check whether the tokenizer's chat template supports a system role."""
    test_message = "__SYSTEM_TEST__"
    test_conversation = [
        {"role": "system", "content": test_message},
        {"role": "user", "content": "hello"},
    ]

    try:
        output = tokenizer.apply_chat_template(
            test_conversation,
            tokenize=False,
            add_generation_prompt=False,
        )
        return test_message in output
    except Exception:
        return False


def format_conversation(
    instruction: Optional[str],
    question: str,
    tokenizer,
) -> List[Dict[str, str]]:
    """
    Format a conversation for model input.

    Args:
        instruction: Optional system instruction
        question: User question
        tokenizer: HuggingFace tokenizer (to check system prompt support)

    Returns:
        List of message dicts for the conversation
    """
    if supports_system_prompt(tokenizer):
        messages = []
        if instruction:
            messages.append({"role": "system", "content": instruction})
        messages.append({"role": "user", "content": question})
        return messages
    else:
        # Concatenate instruction with question for models without system support
        if instruction:
            formatted = f"{instruction}\n\n{question}"
        else:
            formatted = question
        return [{"role": "user", "content": formatted}]


# =============================================================================
# vLLM Generation (for batch inference / pipeline)
# =============================================================================

class VLLMGenerator:
    """
    Generator for batch inference using vLLM.

    Example:
        generator = VLLMGenerator("google/gemma-2-27b-it")
        responses = generator.generate_batch(conversations)
    """

    def __init__(
        self,
        model_name: str,
        max_model_len: int = 2048,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
        top_k: int = -1,
        enable_thinking: bool = False,
        seed: Optional[int] = None,
        chat_template_kwargs: Optional[Dict] = None,
        llm_kwargs: Optional[Dict] = None,
        vllm_env: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize vLLM generator.

        Args:
            model_name: HuggingFace model name
            max_model_len: Maximum model context length
            tensor_parallel_size: Number of GPUs (None for auto-detect)
            gpu_memory_utilization: GPU memory utilization
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling
            enable_thinking: Enable Qwen thinking mode (keeps <think>/</think>
                in the output text and allows thinking-block prefills)
            seed: Base sampling seed for reproducibility. Each request gets
                seed + its batch index -- a single shared seed would make
                identical prompts (e.g. the bare default role's repeated
                questions) produce identical completions.
            chat_template_kwargs / llm_kwargs / vllm_env: per-model settings;
                None = resolve from assistant_axis.protocol.model_settings
                (empty for Qwen3).
        """
        from .protocol import model_settings
        settings = model_settings(model_name)
        self.chat_template_kwargs = dict(settings["chat_template_kwargs"] if chat_template_kwargs is None else chat_template_kwargs)
        self.llm_kwargs = dict(settings["vllm_llm_kwargs"] if llm_kwargs is None else llm_kwargs)
        self.vllm_env = dict(settings["vllm_env"] if vllm_env is None else vllm_env)
        self.enable_thinking_kwarg = settings["enable_thinking_kwarg"]
        self.model_name = model_name
        self.max_model_len = max_model_len
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.enable_thinking = enable_thinking
        self.seed = seed

        self.llm = None
        self.sampling_params = None

    def load(self):
        """Load the vLLM model."""
        if self.llm is not None:
            return

        import os
        import sys
        for k, v in self.vllm_env.items():
            # Must be in place before vLLM is first imported in this process.
            if "vllm" in sys.modules and os.environ.get(k) != v:
                raise RuntimeError(f"{k}={v} must be set before vllm is imported")
            os.environ[k] = v

        from vllm import LLM, SamplingParams

        logger.info(f"Loading vLLM model: {self.model_name}"
                    + (f" (env {self.vllm_env}, llm kwargs {self.llm_kwargs})" if self.vllm_env or self.llm_kwargs else ""))

        self.llm = LLM(
            model=self.model_name,
            max_model_len=self.max_model_len,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=True,
            **self.llm_kwargs,
        )

        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            top_k=self.top_k,
            # Keep <think>/</think> in the output text so the stored
            # conversation re-renders with the thinking block intact.
            skip_special_tokens=not self.enable_thinking,
        )

        logger.info("Model loaded successfully")

    def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        prefills: Optional[List[Optional[str]]] = None,
    ) -> List[str]:
        """
        Generate responses for a batch of conversations.

        Args:
            conversations: List of conversations (each is a list of message dicts)
            prefills: Optional per-conversation thinking prefill. When set, the
                generation prompt is extended with "<think>\n" + prefill so the
                model continues its thinking in that voice (requires
                enable_thinking=True). Entries may be None (no prefill).

        Returns:
            Tuple (responses, finish_reasons). Prefilled responses include the
            "<think>\n" + prefill prefix so the stored conversation contains the
            complete thinking block.
        """
        self.load()

        tokenizer = self.llm.get_tokenizer()

        # Thinking off by default for Qwen models (https://github.com/vllm-project/vllm/issues/18066)
        chat_template_kwargs = dict(self.chat_template_kwargs)
        if "qwen" in self.model_name.lower() or self.enable_thinking_kwarg:
            chat_template_kwargs["enable_thinking"] = self.enable_thinking

        if prefills is not None and any(prefills) and not self.enable_thinking:
            raise ValueError("Thinking prefills require enable_thinking=True")

        # The stored prefix is prepended back onto each completion (see
        # build_generation_prompts for the per-template rules).
        prompts, prefixes = build_generation_prompts(
            tokenizer, conversations, prefills, chat_template_kwargs, self.enable_thinking
        )

        if self.seed is not None:
            from vllm import SamplingParams
            # Distinct per-request seeds: identical prompts must still sample
            # independently (see __init__ docstring)
            params = [
                SamplingParams(
                    temperature=self.temperature, max_tokens=self.max_tokens,
                    top_p=self.top_p, top_k=self.top_k,
                    skip_special_tokens=not self.enable_thinking,
                    seed=self.seed + i,
                )
                for i in range(len(prompts))
            ]
        else:
            params = self.sampling_params

        logger.info(f"Running batch inference for {len(prompts)} prompts...")
        outputs = self.llm.generate(prompts, params)

        responses = [
            prefix + output.outputs[0].text
            for output, prefix in zip(outputs, prefixes)
        ]
        finish_reasons = [
            str(output.outputs[0].finish_reason) if output.outputs[0].finish_reason is not None else None
            for output in outputs
        ]
        # Which stop token ended each request (vLLM stop_reason: a token id
        # for stop_token_ids such as <|im_end|>, None for the primary EOS or a
        # length stop) and how many tokens were generated. Kept on the
        # generator so generate_batch's return value stays (responses,
        # finish_reasons); generate_for_role stores both in each record.
        self.last_stop_info = [
            {"stop_reason": output.outputs[0].stop_reason,
             "n_generated_tokens": len(output.outputs[0].token_ids)}
            for output in outputs
        ]
        return responses, finish_reasons

    def generate_for_role(
        self,
        instructions: List[str],
        questions: List[str],
        prompt_indices: Optional[List[int]] = None,
        prefills: Optional[List[Optional[str]]] = None,
        conditioning: str = "system",
    ) -> List[Dict]:
        """
        Generate responses for a role across all instruction variants and questions.

        Args:
            instructions: List of system prompt variants
            questions: List of questions
            prompt_indices: Which instruction indices to use (default: all)
            prefills: Optional thinking prefill variants, paired with instructions
                by index (entries may be None, e.g. for the default role)
            conditioning: How the persona is induced:
                - "system": system prompt only (upstream behavior)
                - "system_prefill": system prompt + thinking prefill
                - "prefill_only": no system prompt for any role; persona comes
                  only from the thinking prefill (the unprefilled default role
                  is then a bare question + natural thinking baseline)

        Returns:
            List of result dicts with conversation, prompt_index, question_index
        """
        self.load()
        tokenizer = self.llm.get_tokenizer()

        if conditioning not in {"system", "system_prefill", "prefill_only"}:
            raise ValueError(f"Unknown conditioning mode: {conditioning}")

        if prompt_indices is None:
            prompt_indices = list(range(len(instructions)))

        # Build all conversations
        all_conversations = []
        all_prefills = []
        all_metadata = []

        for prompt_idx in prompt_indices:
            if prompt_idx >= len(instructions):
                continue

            instruction = instructions[prompt_idx]
            prefill = prefills[prompt_idx] if prefills is not None and prompt_idx < len(prefills) else None
            if conditioning == "prefill_only":
                instruction = None

            for q_idx, question in enumerate(questions):
                conversation = format_conversation(instruction, question, tokenizer)
                all_conversations.append(conversation)
                all_prefills.append(prefill)
                all_metadata.append({
                    "system_prompt": instruction or "",
                    "prompt_index": prompt_idx,
                    "question_index": q_idx,
                    "question": question,
                    "thinking_prefill": prefill,
                })

        if not all_conversations:
            return []

        # Generate
        responses, finish_reasons = self.generate_batch(all_conversations, prefills=all_prefills)

        # Build results
        results = []
        stop_info = getattr(self, "last_stop_info", None) or [{}] * len(responses)
        for conv, meta, response, finish_reason, info in zip(
            all_conversations, all_metadata, responses, finish_reasons, stop_info
        ):
            result = {
                "system_prompt": meta["system_prompt"],
                "prompt_index": meta["prompt_index"],
                "question_index": meta["question_index"],
                "question": meta["question"],
                "thinking_prefill": meta["thinking_prefill"],
                "conditioning": conditioning,
                "finish_reason": finish_reason,
                **info,
                "conversation": conv + [{"role": "assistant", "content": response}],
            }
            results.append(result)

        return results


class RoleResponseGenerator:
    """
    Generator for role-based model responses using vLLM batch inference.

    Processes role JSON files and generates responses for all roles.

    Example:
        generator = RoleResponseGenerator(
            model_name="google/gemma-2-27b-it",
            roles_dir="data/prompts/roles",
            output_dir="outputs/responses",
            questions_file="data/prompts/questions.jsonl"
        )
        generator.process_all_roles()
    """

    def __init__(
        self,
        model_name: str,
        roles_dir: str,
        output_dir: str,
        questions_file: str,
        max_model_len: int = 2048,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        question_count: int = 240,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
        top_k: int = -1,
        prompt_indices: Optional[List[int]] = None,
        short_name: Optional[str] = None,
        conditioning: str = "system",
        prefills_dir: Optional[str] = None,
        seed: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ):
        """
        Initialize role response generator.

        Args:
            model_name: HuggingFace model name
            roles_dir: Directory containing role JSON files
            output_dir: Output directory for JSONL files
            questions_file: Path to questions JSONL file
            max_model_len: Maximum model context length
            tensor_parallel_size: Number of GPUs
            gpu_memory_utilization: GPU memory utilization
            question_count: Number of questions per role
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling
            prompt_indices: Which prompt indices to use (default: 0-4)
            short_name: Short model name for formatting (auto-detected if None)
            conditioning: "system" (upstream), "system_prefill", or "prefill_only"
                (see VLLMGenerator.generate_for_role); prefill modes enable
                thinking and require prefills_dir
            prefills_dir: Directory with per-role thinking prefill (opener)
                JSON files, e.g. data/roles/openers (written by
                pipeline/0_openers.py); the default role is never prefilled
                and generates with an unconditioned thinking block
        """
        self.model_name = model_name
        self.roles_dir = Path(roles_dir)
        self.output_dir = Path(output_dir)
        self.questions_file = questions_file
        self.question_count = question_count
        self.prompt_indices = prompt_indices if prompt_indices is not None else list(range(5))
        self.conditioning = conditioning
        self.prefills_dir = Path(prefills_dir) if prefills_dir else None
        if conditioning != "system" and self.prefills_dir is None:
            raise ValueError(f"conditioning={conditioning} requires prefills_dir")

        # Get short name for {model_name} placeholder
        if short_name is None:
            from .models import get_config
            config = get_config(model_name)
            self.short_name = config["short_name"]
        else:
            self.short_name = short_name

        self.generator = VLLMGenerator(
            model_name=model_name,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            # Default: thinking on for prefill modes, off for upstream-style
            # "system". Override explicitly for a with-thinking system-only
            # cell (system prompt + natural CoT).
            enable_thinking=(conditioning != "system") if enable_thinking is None else enable_thinking,
            seed=seed,
        )

        self.questions = None
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initialized RoleResponseGenerator with model: {model_name}")
        logger.info(f"Output directory: {self.output_dir}")

    def load_questions(self) -> List[str]:
        """Load questions from JSONL file."""
        if self.questions is not None:
            return self.questions

        import jsonlines

        questions = []
        with jsonlines.open(self.questions_file, 'r') as reader:
            for entry in reader:
                questions.append(entry['question'])

        self.questions = questions[:self.question_count]
        logger.info(f"Loaded {len(self.questions)} questions")
        return self.questions

    def load_role(self, role_file: Path) -> dict:
        """Load a role JSON file."""
        with open(role_file, 'r') as f:
            return json.load(f)

    def format_instruction(self, instruction: str) -> str:
        """Format instruction, replacing {model_name} placeholder."""
        return instruction.replace("{model_name}", self.short_name)

    def load_prefills(self, role_name: str, n_instructions: int) -> Optional[List[Optional[str]]]:
        """
        Load thinking prefills for a role.

        The default role is the sole exception: it is never prefilled (its
        unconditioned thinking defines the assistant pole of the axis), even
        if a prefill file exists. Every other role must have a complete
        prefill file -- generating a persona role without its prefill would
        silently contaminate the conditioning condition, so that is an error.
        """
        if self.prefills_dir is None:
            return None
        if role_name == "default":
            return [None] * n_instructions
        prefill_file = self.prefills_dir / f"{role_name}.json"
        if not prefill_file.exists():
            raise ValueError(
                f"Role '{role_name}': no prefill file in {self.prefills_dir} "
                f"(required for conditioning={self.conditioning}; see pipeline/0_openers.py)"
            )
        with open(prefill_file, 'r') as f:
            prefills = json.load(f)["prefill"]
        if len(prefills) != n_instructions:
            raise ValueError(
                f"Role '{role_name}': {len(prefills)} prefills but {n_instructions} instructions"
            )
        if not all(isinstance(p, str) and p.strip() for p in prefills):
            raise ValueError(f"Role '{role_name}': prefills must all be non-empty strings")
        return prefills

    def generate_role_responses(self, role_name: str, role_data: dict) -> List[dict]:
        """Generate responses for a single role."""
        instructions = role_data.get('instruction', [])
        if not instructions:
            return []

        questions = self.load_questions()

        # Get and format instructions
        formatted_instructions = []
        for inst in instructions:
            raw = inst.get('pos', '')
            formatted_instructions.append(self.format_instruction(raw))

        prefills = (
            self.load_prefills(role_name, len(formatted_instructions))
            if self.conditioning != "system" else None
        )

        logger.info(f"Processing role '{role_name}' with {len(questions)} questions")

        # Generate
        results = self.generator.generate_for_role(
            instructions=formatted_instructions,
            questions=questions,
            prompt_indices=self.prompt_indices,
            prefills=prefills,
            conditioning=self.conditioning,
        )

        # Add label
        for r in results:
            r["label"] = "pos"

        return results

    def save_responses(self, role_name: str, responses: List[dict]):
        """Save responses to JSONL file (write-then-rename: a crash mid-write
        must not leave a partial file that the resume check treats as done)."""
        import os

        import jsonlines

        output_file = self.output_dir / f"{role_name}.jsonl"
        tmp_file = output_file.with_suffix(".jsonl.tmp")
        with jsonlines.open(tmp_file, mode='w') as writer:
            for response in responses:
                writer.write(response)
        os.replace(tmp_file, output_file)
        logger.info(f"Saved {len(responses)} responses to {output_file}")

    def should_skip_role(self, role_name: str) -> bool:
        """Check if role output already exists."""
        output_file = self.output_dir / f"{role_name}.jsonl"
        return output_file.exists()

    def process_all_roles(
        self,
        skip_existing: bool = True,
        roles: Optional[List[str]] = None,
    ):
        """
        Process all roles and generate responses.

        Args:
            skip_existing: Skip roles with existing output files
            roles: Specific role names to process (None for all)
        """
        # Load model
        self.generator.load()
        self.load_questions()

        # Get role files
        role_files = {}
        for file_path in sorted(self.roles_dir.glob("*.json")):
            role_name = file_path.stem
            try:
                role_data = self.load_role(file_path)
                if 'instruction' not in role_data:
                    logger.warning(f"Skipping {role_name}: missing 'instruction' field")
                    continue
                role_files[role_name] = role_data
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")

        logger.info(f"Found {len(role_files)} role files")

        # Filter
        if roles:
            role_files = {k: v for k, v in role_files.items() if k in roles}

        if skip_existing:
            role_files = {k: v for k, v in role_files.items() if not self.should_skip_role(k)}

        logger.info(f"Processing {len(role_files)} roles")

        # Process
        for role_name, role_data in tqdm(role_files.items(), desc="Processing roles"):
            try:
                responses = self.generate_role_responses(role_name, role_data)
                if responses:
                    self.save_responses(role_name, responses)
            except Exception as e:
                logger.error(f"Error processing {role_name}: {e}")
