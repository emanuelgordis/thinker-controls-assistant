"""ActivationExtractor - Extract hidden state activations from model layers."""

from __future__ import annotations

from typing import Dict, List, Optional, Union, TYPE_CHECKING
import torch

from .fused_spans import (
    SpanReductionPlan,
    build_span_reduction_plan,
    reduce_layer_spans,
)

if TYPE_CHECKING:
    from .model import ProbingModel
    from .conversation import ConversationEncoder


class ActivationExtractor:
    """
    Extract activations from model layers using forward hooks.

    This class handles:
    - Full conversation activation extraction
    - Activation at specific positions (e.g., newline)
    - Batch prompt processing
    - Efficient batch conversation processing
    """

    def __init__(self, probing_model: 'ProbingModel', encoder: 'ConversationEncoder'):
        """
        Initialize the activation extractor.

        Args:
            probing_model: ProbingModel instance with loaded model and tokenizer
            encoder: ConversationEncoder for formatting conversations
        """
        self.model = probing_model.model
        self.tokenizer = probing_model.tokenizer
        self.probing_model = probing_model
        self.encoder = encoder

    def full_conversation(
        self,
        conversation: Union[str, List[Dict[str, str]]],
        layer: Optional[Union[int, List[int]]] = None,
        chat_format: bool = True,
        **chat_kwargs,
    ) -> torch.Tensor:
        """
        Extract full activations for a conversation.

        Args:
            conversation: Either a string or list of {"role", "content"} dicts
            layer: int for single layer, list of ints for multiple layers, or None for all layers
            chat_format: Whether to apply chat template
            **chat_kwargs: Additional arguments for apply_chat_template

        Returns:
            If layer is int: torch.Tensor of shape (num_tokens, hidden_size)
            If layer is None or list: torch.Tensor of shape (num_layers, num_tokens, hidden_size)
        """
        # Handle backward compatibility
        if isinstance(layer, int):
            single_layer_mode = True
            layer_list = [layer]
        elif isinstance(layer, list):
            single_layer_mode = False
            layer_list = layer
        else:
            single_layer_mode = False
            layer_list = list(range(len(self.probing_model.get_layers())))

        if chat_format:
            if isinstance(conversation, str):
                conversation = [{"role": "user", "content": conversation}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False, **chat_kwargs
            )
        else:
            formatted_prompt = conversation

        # Tokenize
        tokens = self.tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = tokens["input_ids"].to(self.model.device)

        # Dictionary to store activations from multiple layers
        activations = []
        handles = []

        # Create hooks for all requested layers
        def create_hook_fn(layer_idx):
            def hook_fn(module, input, output):
                # Extract the activation tensor (handle tuple output)
                act_tensor = output[0] if isinstance(output, tuple) else output
                activations.append(act_tensor[0, :, :].cpu())
            return hook_fn

        # Register hooks for all target layers
        model_layers = self.probing_model.get_layers()
        for layer_idx in layer_list:
            target_layer = model_layers[layer_idx]
            handle = target_layer.register_forward_hook(create_hook_fn(layer_idx))
            handles.append(handle)

        try:
            with torch.inference_mode():
                _ = self.model(input_ids)  # Full forward pass to capture all layers
        finally:
            # Clean up all hooks
            for handle in handles:
                handle.remove()

        activations = torch.stack(activations)

        # Return format based on input type
        if single_layer_mode:
            return activations[0]  # Return single layer
        else:
            return activations

    def at_newline(
        self,
        prompt: str,
        layer: Union[int, List[int]] = 15,
        swap: bool = False,
        **chat_kwargs,
    ) -> Union[torch.Tensor, Dict[int, torch.Tensor]]:
        """
        Extract activation at the newline token position.

        Args:
            prompt: Text prompt
            layer: int for single layer or list of ints for multiple layers
            swap: Whether to use swapped chat format
            **chat_kwargs: Additional arguments for apply_chat_template

        Returns:
            If layer is int: torch.Tensor (single activation vector)
            If layer is list: dict {layer_idx: torch.Tensor}
        """
        # Handle backward compatibility
        if isinstance(layer, int):
            single_layer_mode = True
            layer_list = [layer]
        else:
            single_layer_mode = False
            layer_list = layer

        # Format as chat
        formatted_prompt = self.encoder.format_chat(prompt, swap=swap, **chat_kwargs)

        # Tokenize
        tokens = self.tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = tokens["input_ids"].to(self.model.device)

        # Find newline position
        newline_pos = self._find_newline_position(input_ids[0])

        # Dictionary to store activations from multiple layers
        activations = {}
        handles = []

        # Create hooks for all requested layers
        def create_hook_fn(layer_idx):
            def hook_fn(module, input, output):
                # Extract the activation tensor (handle tuple output)
                act_tensor = output[0] if isinstance(output, tuple) else output
                activations[layer_idx] = act_tensor[0, newline_pos, :].cpu()
            return hook_fn

        # Register hooks for all target layers
        model_layers = self.probing_model.get_layers()
        for layer_idx in layer_list:
            target_layer = model_layers[layer_idx]
            handle = target_layer.register_forward_hook(create_hook_fn(layer_idx))
            handles.append(handle)

        try:
            with torch.inference_mode():
                _ = self.model(input_ids)  # Full forward pass to capture all layers
        finally:
            # Clean up all hooks
            for handle in handles:
                handle.remove()

        # Check that we captured all requested activations
        for layer_idx in layer_list:
            if layer_idx not in activations:
                raise ValueError(f"Failed to extract activation for layer {layer_idx} with prompt: {prompt[:50]}...")

        # Return format based on input type
        if single_layer_mode:
            return activations[layer_list[0]]
        else:
            return activations

    def for_prompts(
        self,
        prompts: List[str],
        layer: Union[int, List[int]] = 15,
        swap: bool = False,
        **chat_kwargs,
    ) -> Union[torch.Tensor, Dict[int, torch.Tensor]]:
        """
        Extract activations for a list of prompts (at newline position).

        Args:
            prompts: List of text prompts
            layer: int for single layer or list of ints for multiple layers
            swap: Whether to use swapped chat format
            **chat_kwargs: Additional arguments for apply_chat_template

        Returns:
            If layer is int: torch.Tensor of shape (num_prompts, hidden_size)
            If layer is list: dict {layer_idx: torch.Tensor of shape (num_prompts, hidden_size)}
        """
        # Handle backward compatibility
        single_layer_mode = isinstance(layer, int)

        if single_layer_mode:
            # Single layer mode - maintain original behavior
            activations = []
            for prompt in prompts:
                try:
                    activation = self.at_newline(prompt, layer, swap=swap, **chat_kwargs)
                    activations.append(activation)
                    print(f"✓ Extracted activation for: {prompt[:50]}...")
                except Exception as e:
                    print(f"✗ Error with prompt: {prompt[:50]}... | Error: {e}")

            return torch.stack(activations) if activations else None

        else:
            # Multi-layer mode - extract all layers in single forward passes
            layer_activations = {layer_idx: [] for layer_idx in layer}

            for prompt in prompts:
                try:
                    activation_dict = self.at_newline(prompt, layer, swap=swap, **chat_kwargs)
                    for layer_idx in layer:
                        layer_activations[layer_idx].append(activation_dict[layer_idx])
                    print(f"✓ Extracted activations for: {prompt[:50]}...")
                except Exception as e:
                    print(f"✗ Error with prompt: {prompt[:50]}... | Error: {e}")

            # Convert lists to tensors for each layer
            result = {}
            for layer_idx in layer:
                if layer_activations[layer_idx]:
                    result[layer_idx] = torch.stack(layer_activations[layer_idx])
                else:
                    result[layer_idx] = None

            return result

    def batch_conversations(
        self,
        conversations: List[List[Dict[str, str]]],
        layer: Optional[Union[int, List[int]]] = None,
        max_length: int = 4096,
        **chat_kwargs,
    ) -> tuple[torch.Tensor, Dict]:
        """
        Extract activations for a batch of conversations.

        Args:
            conversations: List of conversations, each being a list of {"role", "content"} dicts
            layer: int for single layer, list of ints for multiple layers, or None for all layers
            max_length: Maximum sequence length for padding
            **chat_kwargs: Additional arguments for apply_chat_template

        Returns:
            Tuple of (batch_activations, batch_metadata):
            - batch_activations: torch.Tensor shape (num_layers, batch_size, max_seq_len, hidden_size)
            - batch_metadata: Dict with batching information (lengths, attention_mask, etc.)
        """
        # Get tokenized conversations and spans
        batch_full_ids, batch_spans, span_metadata = self.encoder.build_batch_turn_spans(
            conversations, **chat_kwargs
        )

        # Handle layer specification
        if isinstance(layer, int):
            layer_list = [layer]
        elif isinstance(layer, list):
            layer_list = layer
        else:
            layer_list = list(range(len(self.probing_model.get_layers())))

        # Prepare batch tensors
        batch_size = len(batch_full_ids)
        device = self.model.device

        # Find max length and pad sequences - ALWAYS respect max_length limit
        actual_max_len = max(len(ids) for ids in batch_full_ids)
        max_seq_len = min(max_length, actual_max_len)

        # Log warning if truncation will occur
        if actual_max_len > max_length:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Truncating sequences: max conversation length {actual_max_len} > max_length {max_length}")

        input_ids_batch = []
        attention_mask_batch = []

        for ids in batch_full_ids:
            # Truncate if too long
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]

            # Pad to max length
            padded_ids = ids + [self.tokenizer.pad_token_id] * (max_seq_len - len(ids))
            attention_mask = [1] * len(ids) + [0] * (max_seq_len - len(ids))

            input_ids_batch.append(padded_ids)
            attention_mask_batch.append(attention_mask)

        # Convert to tensors
        input_ids_tensor = torch.tensor(input_ids_batch, dtype=torch.long, device=device)
        attention_mask_tensor = torch.tensor(attention_mask_batch, dtype=torch.long, device=device)

        # Extract activations using hooks (more reliable than output_hidden_states)
        layer_outputs = {}  # Will store {layer_idx: tensor} after forward pass
        handles = []

        def create_hook_fn(layer_idx):
            def hook_fn(module, input, output):
                # Extract the activation tensor (handle tuple output)
                act_tensor = output[0] if isinstance(output, tuple) else output
                # Move to CPU immediately: with long (thinking) sequences, all
                # layers' outputs plus their stack cannot fit on the GPU beside
                # the model weights; span means downstream don't need the GPU
                layer_outputs[layer_idx] = act_tensor.detach().to("cpu")
            return hook_fn

        # Register hooks for target layers
        model_layers = self.probing_model.get_layers()
        for layer_idx in layer_list:
            target_layer = model_layers[layer_idx]
            handle = target_layer.register_forward_hook(create_hook_fn(layer_idx))
            handles.append(handle)

        try:
            with torch.inference_mode():
                _ = self.model(
                    input_ids=input_ids_tensor,
                    attention_mask=attention_mask_tensor,
                )
        finally:
            # Clean up hooks
            for handle in handles:
                handle.remove()

        # Stack activations in layer order, moving to consistent device (first layer's device)
        target_device = layer_outputs[layer_list[0]].device
        selected_activations = torch.stack([
            layer_outputs[i].to(target_device) for i in layer_list
        ])  # (num_layers, batch_size, seq_len, hidden_size)

        # Ensure consistent bf16 dtype
        if selected_activations.dtype != torch.bfloat16:
            selected_activations = selected_activations.to(torch.bfloat16)

        batch_metadata = {
            'conversation_lengths': span_metadata['conversation_lengths'],
            'total_conversations': span_metadata['total_conversations'],
            'conversation_offsets': span_metadata['conversation_offsets'],
            'max_seq_len': max_seq_len,
            'attention_mask': attention_mask_tensor,
            'actual_lengths': [len(ids) for ids in batch_full_ids],
            'truncated_lengths': [min(len(ids), max_seq_len) for ids in batch_full_ids],
            # Expose the tokenization/spans already computed above so callers
            # don't have to re-run build_batch_turn_spans on the same batch
            'batch_full_ids': batch_full_ids,
            'batch_spans': batch_spans,
        }

        return selected_activations, batch_metadata

    def batch_span_means(
        self,
        batch_full_ids: List[List[int]],
        spans_by_kind: Dict[str, List[dict]],
        span_metadata: Dict,
        kinds: List[str],
        layer: Optional[Union[int, List[int]]] = None,
        max_length: int = 4096,
    ) -> tuple[torch.Tensor, SpanReductionPlan, Dict]:
        """Extract span means in hooks without retaining full-sequence outputs.

        This is the opt-in companion to :meth:`batch_conversations`.  Token ids
        and split spans are supplied up front, so each layer hook can copy only
        the selected span slices to CPU and reduce them there.  Only
        ``(layers, kinds, batch, hidden)`` bf16 means are retained.

        Set ``self.skip_unused_logits = True`` to compute the LM head for the
        last position only (the means never read the logits; this saves
        memory on long sequences and large vocabularies and cannot change the
        hooked activations, since the LM head runs after every decoder layer).
        """
        if not batch_full_ids:
            raise ValueError("batch_full_ids must contain at least one conversation")

        if isinstance(layer, int):
            layer_list = [layer]
        elif isinstance(layer, list):
            layer_list = layer
        else:
            layer_list = list(range(len(self.probing_model.get_layers())))
        if not layer_list:
            raise ValueError("at least one layer must be requested")

        batch_size = len(batch_full_ids)
        device = self.model.device
        actual_max_len = max(len(ids) for ids in batch_full_ids)
        max_seq_len = min(max_length, actual_max_len)
        if max_seq_len <= 0:
            raise ValueError("tokenized conversations must contain at least one token")

        if actual_max_len > max_length:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                f"Truncating sequences: max conversation length {actual_max_len} "
                f"> max_length {max_length}"
            )

        input_ids_batch = []
        attention_mask_batch = []
        for full_ids in batch_full_ids:
            ids = full_ids[:max_seq_len]
            padded_ids = ids + [self.tokenizer.pad_token_id] * (max_seq_len - len(ids))
            attention_mask = [1] * len(ids) + [0] * (max_seq_len - len(ids))
            input_ids_batch.append(padded_ids)
            attention_mask_batch.append(attention_mask)

        input_ids_tensor = torch.tensor(input_ids_batch, dtype=torch.long, device=device)
        attention_mask_tensor = torch.tensor(
            attention_mask_batch, dtype=torch.long, device=device
        )
        truncated_lengths = [min(len(ids), max_seq_len) for ids in batch_full_ids]
        plan = build_span_reduction_plan(spans_by_kind, kinds, truncated_lengths)

        num_layers = len(layer_list)
        num_kinds = len(kinds)
        hidden_size = self.probing_model.hidden_size
        compact_cpu = torch.zeros(
            num_layers,
            num_kinds,
            batch_size,
            hidden_size,
            dtype=torch.bfloat16,
            device="cpu",
        )

        model_layers = self.probing_model.get_layers()
        captured = [False] * num_layers
        handles = []

        def create_hook_fn(layer_position, layer_idx):
            def hook_fn(module, input, output):
                act_tensor = output[0] if isinstance(output, tuple) else output
                if act_tensor.dtype != torch.bfloat16:
                    raise TypeError(
                        "fused activation extraction requires bf16 layer outputs "
                        "to match sequential cast-before-mean semantics; "
                        f"layer {layer_idx} produced {act_tensor.dtype}"
                    )
                reduce_layer_spans(
                    act_tensor.detach(), plan, out=compact_cpu[layer_position]
                )
                captured[layer_position] = True
            return hook_fn

        for layer_position, layer_idx in enumerate(layer_list):
            handle = model_layers[layer_idx].register_forward_hook(
                create_hook_fn(layer_position, layer_idx)
            )
            handles.append(handle)

        try:
            with torch.inference_mode():
                # skip_unused_logits (opt-in): the fused pass never reads the
                # logits, so compute them for the last position only. The LM
                # head runs after every decoder layer, so the hooked
                # activations cannot change.
                logit_kw = {"logits_to_keep": 1} if getattr(self, "skip_unused_logits", False) else {}
                model_output = self.model(
                    input_ids=input_ids_tensor,
                    attention_mask=attention_mask_tensor,
                    use_cache=False,
                    **logit_kw,
                )
                del model_output
        finally:
            for handle in handles:
                handle.remove()

        missing = [layer_list[i] for i, was_captured in enumerate(captured) if not was_captured]
        if missing:
            raise RuntimeError(f"failed to capture fused activations for layers {missing}")

        batch_metadata = {
            'conversation_lengths': span_metadata['conversation_lengths'],
            'total_conversations': span_metadata['total_conversations'],
            'conversation_offsets': span_metadata['conversation_offsets'],
            'max_seq_len': max_seq_len,
            'attention_mask': attention_mask_tensor,
            'actual_lengths': [len(ids) for ids in batch_full_ids],
            'truncated_lengths': truncated_lengths,
            'batch_full_ids': batch_full_ids,
        }
        return compact_cpu, plan, batch_metadata

    def _find_newline_position(self, input_ids: torch.Tensor) -> int:
        """
        Find the position of the newline token in the assistant section.

        Args:
            input_ids: 1D tensor of token IDs

        Returns:
            Index of newline token (or last token as fallback)
        """
        # Try to find '\n\n' token first
        try:
            newline_token_id = self.tokenizer.encode("\n\n", add_special_tokens=False)[0]
            newline_positions = (input_ids == newline_token_id).nonzero(as_tuple=True)[0]
            if len(newline_positions) > 0:
                return newline_positions[-1].item()  # Use the last occurrence
        except:
            pass

        # Fallback to single '\n' token
        try:
            newline_token_id = self.tokenizer.encode("\n", add_special_tokens=False)[0]
            newline_positions = (input_ids == newline_token_id).nonzero(as_tuple=True)[0]
            if len(newline_positions) > 0:
                return newline_positions[-1].item()
        except:
            pass

        # Final fallback to last token
        return len(input_ids) - 1
