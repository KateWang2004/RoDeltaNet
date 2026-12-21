import os, random
import numpy as np
import torch


def setup(name="npu:0", seed=42):
    # Configure before importing/initializing the NPU backend or capturing graphs.
    # CANN 8.5 HCCL does not infer this environment setting from PyTorch's flag.
    if name.startswith("npu"):
        if os.environ.get("HCCL_DETERMINISTIC") != "true":
            raise RuntimeError("HCCL_DETERMINISTIC must be literal true")
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_initialized():
            raise RuntimeError("Deterministic setup must run before the first NPU initialization")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.set_float32_matmul_precision("highest")
    if name.startswith("npu"):
        import torch_npu

        torch.npu.set_device(name)
        torch.npu.config.allow_internal_format = False
        torch.npu.set_compile_mode(jit_compile=False)
        torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
        torch.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.KEEP_DTYPE
        assert_strict_precision(torch.device(name))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if name.startswith("npu"):
        torch.npu.manual_seed_all(seed)
    return torch.device(name)


def sync(device):
    if device.type == "npu":
        torch.npu.synchronize(device)


def rng_state(device):
    return dict(
        cpu=torch.get_rng_state(),
        python=random.getstate(),
        numpy=np.random.get_state(),
        npu=torch.npu.get_rng_state(device) if device.type == "npu" else None,
    )


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if device.type == "npu":
        torch.npu.set_rng_state(state["npu"], device)


def precision_state(device):
    deterministic = dict(
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    if device.type != "npu":
        return dict(
            device=str(device),
            fp32_matmul_precision=torch.get_float32_matmul_precision(),
            **deterministic
        )
    import torch_npu

    def option(name):
        value = torch_npu._C._npu_getOption(name)
        return value.decode() if isinstance(value, bytes) else value

    return dict(
        device=str(device),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        precision_mode=option("ACL_PRECISION_MODE"),
        cube_math_type=option("CUBE_MATH_TYPE"),
        matmul_hf32=torch.npu.matmul.allow_hf32,
        conv_hf32=torch.npu.conv.allow_hf32,
        fp32_matmul_precision=torch.get_float32_matmul_precision(),
        # The environment is observable; communicator internals still
        # require the independent numerical qualification, not a claim.
        hccl_deterministic_env=os.environ.get("HCCL_DETERMINISTIC"),
        **deterministic
    )


def assert_strict_precision(device):
    state = precision_state(device)
    if not state["deterministic_algorithms"] or state["deterministic_warn_only"]:
        raise RuntimeError("Strict deterministic algorithms are not enabled: " + repr(state))
    if device.type == "npu":
        if not (
            state["precision_mode"] == "must_keep_origin_dtype"
            and state["cube_math_type"] == "0"
            and state["matmul_hf32"] is False
            and state["conv_hf32"] is False
            and state["hccl_deterministic_env"] == "true"
        ):
            raise RuntimeError("NPU precision controls did not take effect: " + repr(state))
    return state


def precision_context(device, precision):
    if precision not in ("fp32", "bf16"):
        raise ValueError("Only fp32 or explicitly labelled bf16 diagnostics are supported")
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")
