"""Pretraining backbone with tied embeddings and the original parameter names."""

from contextlib import nullcontext
import json, math, os
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import key, full
from .npu_ops import rms_norm, short_conv


PRECISION_POLICIES = (
    "bf16_dense_fp32_recurrence",
    "diagnostic_attention_fp32",
    "bf16_fp32_prefix4",
)


def precision_policy_definition(policy):
    """Return a fresh, JSON-safe definition for run/checkpoint qualification.

    These boundaries describe execution inside BF16 autocast. With autocast
    disabled, the FP32 reference retains the original arithmetic and weights.
    A policy name alone never authorizes training or proves numerical accuracy.
    """
    if policy not in PRECISION_POLICIES:
        raise ValueError("Unsupported precision policy: " + str(policy))
    diagnostic = policy == "diagnostic_attention_fp32"
    return dict(
        schema_version=1,
        name=policy,
        fp32_prefix_blocks=4 if policy == "bf16_fp32_prefix4" else 0,
        amp_dtype="bfloat16",
        recurrence_dtype="float32",
        residual_dtype="float32",
        normalization_dtype="float32",
        lm_head_dtype="bfloat16",
        diagnostic_only=diagnostic,
        outside_prefix_qkv_projection_dtype="float32" if diagnostic else "bfloat16",
        outside_prefix_short_conv_silu_dtype="float32" if diagnostic else "bfloat16",
        outside_prefix_scalar_gate_projection_dtype="float32" if diagnostic else "bfloat16",
        outside_prefix_attention_output_projection_dtype="bfloat16",
        outside_prefix_mlp_dense_activation_dtype="bfloat16",
        prefix_scope="complete Block: attention, MLP, normalizations and residual additions; "
        "embedding and LM head excluded",
    )


def block_precision_boundary(policy, index):
    definition = precision_policy_definition(policy)
    prefix = index < definition["fp32_prefix_blocks"]
    dtype = lambda key: "float32" if prefix else definition[key]
    return dict(
        fp32_block=prefix,
        qkv_projection=dtype("outside_prefix_qkv_projection_dtype"),
        short_conv_silu=dtype("outside_prefix_short_conv_silu_dtype"),
        scalar_gate_projection=dtype("outside_prefix_scalar_gate_projection_dtype"),
        attention_output_projection=dtype("outside_prefix_attention_output_projection_dtype"),
        mlp_dense_activation=dtype("outside_prefix_mlp_dense_activation_dtype"),
        recurrence="float32",
        normalization="float32",
        residual="float32",
        block_output="float32",
    )


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)


class CausalConv(nn.Module):
    def __init__(self, n, w):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, 1, w))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x, cache=None):
        w = self.weight.shape[-1]
        xt = x.transpose(1, 2)
        past = xt.new_zeros(xt.shape[0], xt.shape[1], w - 1) if cache is None else cache
        joined = torch.cat((past, xt), -1)
        y = short_conv(joined, self.weight)
        return F.silu(y.transpose(1, 2)), joined[..., -(w - 1) :] if w > 1 else joined[..., :0]


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        self.heads = c["num_heads"]
        self.d = c["head_dim"]
        self.dv = int(self.d * c.get("expand_v", 1))
        self.chunk = 64
        self.method = None
        self.eta = None
        self.state_gamma = 1.0
        self.precision_policy = "bf16_dense_fp32_recurrence"
        self.eps = c["norm_eps"]
        self.allow_neg = c.get("allow_neg_eigval", False)
        for n, o in [
            ("q_proj", self.heads * self.d),
            ("k_proj", self.heads * self.d),
            ("v_proj", self.heads * self.dv),
            ("a_proj", self.heads),
            ("b_proj", self.heads),
        ] + ([("g_proj", self.heads * self.dv)] if c.get("use_gate", True) else []):
            setattr(self, n, nn.Linear(h, o, bias=False))
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.zeros(self.heads), requires_grad=False)
        for n, d in [("q_conv1d", self.d), ("k_conv1d", self.d), ("v_conv1d", self.dv)]:
            setattr(self, n, CausalConv(self.heads * d, c["conv_size"]))
        self.o_norm = RMSNorm(self.dv, self.eps)
        self.o_proj = nn.Linear(self.heads * self.dv, h, bias=False)

    def forward(self, x, cache=None):
        caches = [None] * 4 if cache is None else cache
        diagnostic_fp32 = self.precision_policy == "diagnostic_attention_fp32"
        x_proj = x.float() if diagnostic_fp32 else x
        with torch.autocast(x.device.type, enabled=False) if diagnostic_fp32 else nullcontext():
            q, cq = self.q_conv1d(self.q_proj(x_proj), caches[0])
            k, ck = self.k_conv1d(self.k_proj(x_proj), caches[1])
            v, cv = self.v_conv1d(self.v_proj(x_proj), caches[2])
        B, T, _ = q.shape
        reshape = lambda y, d: y.reshape(B, T, self.heads, d).transpose(1, 2)
        q, k, v = reshape(q, self.d), reshape(k, self.d), reshape(v, self.dv)
        # Preserve FLA FP32 norm/gates and q scaling.
        q = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6) * self.d**-0.5
        k = k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
        with torch.autocast(x.device.type, enabled=False) if diagnostic_fp32 else nullcontext():
            g = (
                -self.A_log.float().exp()
                * F.softplus(self.a_proj(x_proj).float() + self.dt_bias.float())
            ).transpose(1, 2)
            b = (self.b_proj(x_proj).float().sigmoid() * (2 if self.allow_neg else 1)).transpose(
                1, 2
            )
        with torch.autocast(q.device.type, enabled=False):
            inputs = [tensor.float() for tensor in (k, q, v, g, b)]
            if self.method == "rodeltanet-key":
                if caches[3] is not None:
                    raise ValueError("Key pretraining expects independent windows")
                out, state = key.scan(*inputs, eta=self.eta, chunk=self.chunk)
            elif self.method == "rodeltanet":
                out, state = full.scan(
                    *inputs, eta=self.eta, chunk_size=self.chunk, cache=caches[3]
                )
            else:
                raise ValueError(self.method)
        out = out.transpose(1, 2).to(x.dtype)
        out = self.o_norm(out)
        if hasattr(self, "g_proj"):
            gate = reshape(self.g_proj(x), self.dv).transpose(1, 2)
            out = out * F.silu(gate)
        return self.o_proj(out.reshape(B, T, -1)), (cq, ck, cv, state)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        i = c.get("intermediate_size") or 256 * ((int(h * c["hidden_ratio"] * 2 / 3) + 255) // 256)
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm = RMSNorm(c["hidden_size"], c["norm_eps"])
        self.attn = Attention(c)
        self.mlp_norm = RMSNorm(c["hidden_size"], c["norm_eps"])
        self.mlp = MLP(c)
        self.precision_policy = "bf16_dense_fp32_recurrence"
        self.fp32_block = False

    def forward(self, x, cache=None):
        if self.fp32_block and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                return self._forward(x.float(), cache)
        return self._forward(x, cache)

    def _forward(self, x, cache=None):
        a, c = self.attn(self.attn_norm(x), cache)
        x = x + a
        return x + self.mlp(self.mlp_norm(x)), c


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = RMSNorm(c["hidden_size"], c["norm_eps"])


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.model = Backbone(c)
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        self.checkpointing = True
        if c.get("tie_word_embeddings", False):
            self.lm_head.weight = self.model.embeddings.weight

    def forward(self, ids, cache=None, use_cache=False, last_only=False):
        x = self.model.embeddings(ids)
        states = []
        for i, layer in enumerate(self.model.layers):
            old = None if cache is None else cache[i]
            if self.training and self.checkpointing and not use_cache:
                x = checkpoint(lambda y, layer=layer: layer(y)[0], x, use_reentrant=False)
            else:
                x, state = layer(x, old)
                states.append(state)
        x = self.model.norm(x)
        logits = self.lm_head(x[:, -1:] if last_only else x)
        return logits, states if use_cache else None


def runtime_configuration(model):
    """JSON-safe effective wiring, including attributes absent from state_dict."""
    expected = model._runtime_expected
    definition = precision_policy_definition(model._precision_policy)
    if model._precision_policy_definition != definition:
        raise ValueError("Precision policy definition differs from its fixed implementation")
    if len(model.model.layers) < definition["fp32_prefix_blocks"]:
        raise ValueError("Precision policy has fewer Blocks than its fixed FP32 prefix")
    layers = []
    for index, layer in enumerate(model.model.layers):
        a = layer.attn
        actual = dict(
            method=a.method,
            state_gamma=float(a.state_gamma),
            eta=None if a.eta is None else float(a.eta),
            chunk_size=int(a.chunk),
        )
        for key in actual:
            if actual[key] != expected[key]:
                raise ValueError(
                    "Layer %d has unexpected %s: %r != %r"
                    % (index, key, actual[key], expected[key])
                )
        boundary = block_precision_boundary(model._precision_policy, index)
        if (
            a.precision_policy != model._precision_policy
            or layer.precision_policy != model._precision_policy
        ):
            raise ValueError("Layer %d has an unexpected precision policy" % index)
        if layer.fp32_block is not boundary["fp32_block"]:
            raise ValueError("Layer %d has an unexpected FP32 block boundary" % index)
        layers.append(
            dict(
                layer=index,
                precision_policy=a.precision_policy,
                fp32_block=layer.fp32_block,
                amp_dtype_boundary=boundary,
                **actual
            )
        )
    if len(layers) != int(model.config["num_hidden_layers"]):
        raise ValueError("Architecture and constructed layer count differ")
    return dict(
        schema_version=1,
        arm=expected["arm"],
        seed=model._initialization_seed,
        architecture=json.loads(json.dumps(model.config)),
        layers=layers,
        checkpointing=bool(model.checkpointing),
        recurrence_precision="fp32",
        precision_policy=model._precision_policy,
        precision_policy_definition=definition,
        triangular_backend=os.environ.get("KVCACHE_TRIANGULAR_BACKEND", "default"),
        rku_solver="key_only" if expected["method"] == "rodeltanet-key" else "gdnref_rank_three",
    )


def set_precision_policy(model, policy):
    """Set explicit operation boundaries without changing any model parameter."""
    definition = precision_policy_definition(policy)
    if len(model.model.layers) < definition["fp32_prefix_blocks"]:
        raise ValueError("The fixed precision policy requires at least four Blocks")
    model._precision_policy = policy
    model._precision_policy_definition = definition
    for index, layer in enumerate(model.model.layers):
        layer.precision_policy = policy
        layer.fp32_block = index < definition["fp32_prefix_blocks"]
        layer.attn.precision_policy = policy


def build_model(config, method, seed=42):
    """Random initialization only; no checkpoint loading or model download.

    Linear/embedding/conv std .02, RMS scales one. A and inverse-softplus dt
    follow the pinned author's initializer (a_log lower default zero).
    Residual rescaling is not enabled by the pinned author config.
    """
    if method not in ("rodeltanet", "rodeltanet-key") or config["chunk_size"] != 64:
        raise ValueError("Expected a RoDeltaNet variant with chunk size 64")
    settings = dict(arm=method, method=method, state_gamma=1.0, eta=config["eta"], chunk_size=64)
    config = json.loads(json.dumps(config))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = LM(config)
        seen = set()
        with torch.no_grad():
            for module in m.modules():
                if isinstance(module, (nn.Linear, nn.Embedding, CausalConv)):
                    if id(module.weight) not in seen:
                        nn.init.normal_(module.weight, std=config.get("initializer_range", 0.02))
                        seen.add(id(module.weight))
                elif isinstance(module, RMSNorm):
                    module.weight.fill_(1)
            for i, layer in enumerate(m.model.layers):
                a = layer.attn
                a.A_log.copy_(torch.rand(a.heads).mul(16).clamp_min(1e-30).log())
                dt = torch.exp(
                    torch.rand(a.heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
                ).clamp_min(1e-4)
                a.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
                a.D.zero_()
                a.method = settings["method"]
                a.chunk = settings["chunk_size"]
                a.eta = settings["eta"]
                a.state_gamma = settings["state_gamma"]
        assert m.lm_head.weight is m.model.embeddings.weight
        assert not any(hasattr(l.attn, "g_proj") for l in m.model.layers)
        m._runtime_expected = settings
        m._initialization_seed = int(seed)
        set_precision_policy(m, "bf16_dense_fp32_recurrence")
        runtime_configuration(m)
        return m
