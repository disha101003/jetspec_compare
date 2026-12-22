from importlib import import_module


_EXPORTS = {
    "LLM": ("jetspec.engines.jetspec_plus_plus.serving.llm", "LLM"),
    "SamplingParams": ('jetspec.engines.jetspec_plus_plus.serving.sampling_params', 'SamplingParams'),
    "Sequence": ('jetspec.engines.jetspec_plus_plus.serving.sequence', 'Sequence'),
    "SequenceStatus": ('jetspec.engines.jetspec_plus_plus.serving.sequence', 'SequenceStatus'),
    "ModelRunner": ('jetspec.engines.jetspec_plus_plus.serving.model_runner', 'ModelRunner'),
    "Config": ('jetspec.engines.jetspec_plus_plus.runtime.config', 'Config'),
    "infer_model_family": ('jetspec.engines.jetspec_plus_plus.serving.token_text', 'infer_model_family'),
    "Attention": ('jetspec.engines.jetspec_plus_plus.models.attention', 'Attention'),
    "set_context": ('jetspec.engines.jetspec_plus_plus.models.context', 'set_context'),
    "get_context": ('jetspec.engines.jetspec_plus_plus.models.context', 'get_context'),
    "reset_context": ('jetspec.engines.jetspec_plus_plus.models.context', 'reset_context'),
    "verify": ('jetspec.engines.jetspec_plus_plus.verify.verify', 'verify'),
    "apply_sampler_x_rescaling": ('jetspec.engines.jetspec_plus_plus.models.sampling', 'apply_sampler_x_rescaling'),
    "get_custom_mask": ('jetspec.engines.jetspec_plus_plus.serving.mask_helpers', 'get_custom_mask'),
    "run_verify_cudagraph": ('jetspec.engines.jetspec_plus_plus.serving.graphs', 'run_verify_cudagraph'),
    "run_decode_cudagraph": ('jetspec.engines.jetspec_plus_plus.serving.graphs', 'run_decode_cudagraph'),
    "capture_cudagraph": ('jetspec.engines.jetspec_plus_plus.serving.graphs', 'capture_cudagraph'),
    "capture_verify_cudagraph": ('jetspec.engines.jetspec_plus_plus.serving.graphs', 'capture_verify_cudagraph'),
    "prepare_decode_tensors_from_seqs": (
        'jetspec.engines.jetspec_plus_plus.serving.runner_helpers',
        'prepare_decode_tensors_from_seqs',
    ),
    "prepare_block_tables_from_seqs": (
        'jetspec.engines.jetspec_plus_plus.serving.runner_helpers',
        'prepare_block_tables_from_seqs',
    ),
    "prepare_prefill_tensors_from_seqs": (
        'jetspec.engines.jetspec_plus_plus.serving.runner_helpers',
        'prepare_prefill_tensors_from_seqs',
    ),
    "prepare_prefill_payload": ('jetspec.engines.jetspec_plus_plus.serving.runner_helpers', 'prepare_prefill_payload'),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attribute)
    globals()[name] = value
    return value
