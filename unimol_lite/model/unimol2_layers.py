"""Pure-PyTorch layers for Uni-Mol2 (no Uni-Core dependency).

Adapted from the official ``reference/Uni-Mol/unimol2/unimol2/models`` code
(MIT license). Parameter names and shapes are kept identical so official
checkpoints load directly.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .layers.utils import LayerNorm, get_activation_fn, init_bert_params, softmax_dropout


def permute_final_dims(tensor: Tensor, inds: Tuple[int, ...]) -> Tensor:
    """Permute the final dimensions while keeping leading batch dims fixed."""
    leading_dims = tensor.ndim - len(inds)
    perm = list(range(leading_dims)) + [i + leading_dims for i in inds]
    return tensor.permute(*perm)


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class Dropout(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor, inplace: bool = False) -> Tensor:
        if self.p > 0 and self.training:
            return F.dropout(x, p=self.p, training=True, inplace=inplace)
        return x


class Linear(nn.Linear):
    def __init__(self, d_in: int, d_out: int, bias: bool = True, init: str = "default"):
        super().__init__(d_in, d_out, bias=bias)
        self.use_bias = bias
        if self.use_bias:
            with torch.no_grad():
                self.bias.fill_(0)
        if init == "default":
            self._trunc_normal_init(1.0)
        elif init == "relu":
            self._trunc_normal_init(2.0)
        elif init == "glorot":
            self._glorot_uniform_init()
        elif init == "gating":
            self._zero_init(self.use_bias)
        elif init == "normal":
            self._normal_init()
        elif init == "final":
            self._zero_init(False)
        else:
            raise ValueError("Invalid init method.")

    def _trunc_normal_init(self, scale: float = 1.0):
        trunc_normal_stddev_factor = 0.87962566103423978
        _, fan_in = self.weight.shape
        scale = scale / max(1, fan_in)
        std = (scale ** 0.5) / trunc_normal_stddev_factor
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std)

    def _glorot_uniform_init(self):
        nn.init.xavier_uniform_(self.weight, gain=1)

    def _zero_init(self, use_bias: bool = True):
        with torch.no_grad():
            self.weight.fill_(0.0)
            if use_bias:
                self.bias.fill_(1.0)

    def _normal_init(self):
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")


class Embedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: Optional[int] = None):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._normal_init()
        if padding_idx is not None:
            self.weight.data[self.padding_idx].zero_()

    def _normal_init(self, std: float = 0.02):
        nn.init.normal_(self.weight, mean=0.0, std=std)


class Transition(nn.Module):
    def __init__(self, d_in: int, n: int, dropout: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.n = n
        self.linear_1 = Linear(self.d_in, self.n * self.d_in, init="relu")
        self.act = nn.GELU()
        self.linear_2 = Linear(self.n * self.d_in, d_in, init="final")
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        x = self.linear_1(x)
        x = self.act(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.linear_2(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        pair_dim: int,
        head_dim: int,
        num_heads: int,
        gating: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        total_dim = head_dim * num_heads
        self.gating = gating
        self.linear_q = Linear(q_dim, total_dim, bias=False, init="glorot")
        self.linear_k = Linear(k_dim, total_dim, bias=False, init="glorot")
        self.linear_v = Linear(v_dim, total_dim, bias=False, init="glorot")
        self.linear_o = Linear(total_dim, q_dim, init="final")
        self.linear_g = Linear(q_dim, total_dim, init="gating") if gating else None
        self.norm = head_dim ** -0.5
        self.dropout = dropout
        self.linear_bias = Linear(pair_dim, num_heads)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        pair: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        g = None
        if self.linear_g is not None:
            g = self.linear_g(q)
        q = self.linear_q(q)
        q *= self.norm
        k = self.linear_k(k)
        v = self.linear_v(v)

        q = q.view(q.shape[:-1] + (self.num_heads, -1)).transpose(-2, -3).contiguous()
        k = k.view(k.shape[:-1] + (self.num_heads, -1)).transpose(-2, -3).contiguous()
        v = v.view(v.shape[:-1] + (self.num_heads, -1)).transpose(-2, -3)

        attn = torch.matmul(q, k.transpose(-1, -2))
        del q, k
        bias = self.linear_bias(pair).permute(0, 3, 1, 2).contiguous()
        attn = softmax_dropout(attn, self.dropout, self.training, mask=mask, bias=bias)
        o = torch.matmul(attn, v)
        del attn, v

        o = o.transpose(-2, -3).contiguous()
        o = o.view(*o.shape[:-2], -1)
        if g is not None:
            o = torch.sigmoid(g) * o
        return self.linear_o(o)


class OuterProduct(nn.Module):
    def __init__(self, d_atom: int, d_pair: int, d_hid: int = 32):
        super().__init__()
        self.d_atom = d_atom
        self.d_pair = d_pair
        self.d_hid = d_hid
        self.linear_in = nn.Linear(d_atom, d_hid * 2)
        self.linear_out = nn.Linear(d_hid ** 2, d_pair)
        self.act = nn.GELU()
        self._memory_efficient = True

    def _opm(self, a: Tensor, b: Tensor) -> Tensor:
        bsz, n, d = a.shape
        a = a.view(bsz, n, 1, d, 1)
        b = b.view(bsz, 1, n, 1, d)
        outer = a * b
        outer = outer.view(outer.shape[:-2] + (-1,))
        return self.linear_out(outer)

    def forward(
        self,
        m: Tensor,
        op_mask: Optional[Tensor] = None,
        op_norm: Optional[Tensor] = None,
    ) -> Tensor:
        ab = self.linear_in(m)
        ab = ab * op_mask
        a, b = ab.chunk(2, dim=-1)
        if self._memory_efficient and torch.is_grad_enabled():
            z = checkpoint(self._opm, a, b, use_reentrant=False)
        else:
            z = self._opm(a, b)
        z *= op_norm
        return z


class AtomFeature(nn.Module):
    """Compute atom features for each atom in the molecule."""

    def __init__(self, num_atom: int, num_degree: int, hidden_dim: int):
        super().__init__()
        self.atom_encoder = Embedding(num_atom, hidden_dim, padding_idx=0)
        self.degree_encoder = Embedding(num_degree, hidden_dim, padding_idx=0)
        self.vnode_encoder = Embedding(1, hidden_dim)

    def forward(self, batched_data, token_feat: Tensor) -> Tensor:
        x, degree = batched_data["atom_feat"], batched_data["degree"]
        n_graph, _ = x.size()[:2]
        node_feature = self.atom_encoder(x).sum(dim=-2)
        dtype = node_feature.dtype
        degree_feature = self.degree_encoder(degree)
        node_feature = node_feature + degree_feature + token_feat
        graph_token_feature = self.vnode_encoder.weight.unsqueeze(0).repeat(n_graph, 1, 1)
        graph_node_feature = torch.cat([graph_token_feature, node_feature], dim=1)
        return graph_node_feature.type(dtype)


class EdgeFeature(nn.Module):
    """Compute attention bias for each head."""

    def __init__(self, pair_dim: int, num_edge: int, num_spatial: int):
        super().__init__()
        self.pair_dim = pair_dim
        self.edge_encoder = Embedding(num_edge, pair_dim, padding_idx=0)
        self.shorest_path_encoder = Embedding(num_spatial, pair_dim, padding_idx=0)
        self.vnode_virtual_distance = Embedding(1, pair_dim)

    def forward(self, batched_data, graph_attn_bias: Tensor) -> Tensor:
        shortest_path = batched_data["shortest_path"]
        edge_input = batched_data["edge_feat"]
        graph_attn_bias[:, 1:, 1:, :] = self.shorest_path_encoder(shortest_path)
        t = self.vnode_virtual_distance.weight.view(1, 1, self.pair_dim)
        graph_attn_bias[:, 1:, 0, :] = t
        graph_attn_bias[:, 0, :, :] = t
        edge_input = self.edge_encoder(edge_input).mean(-2)
        graph_attn_bias[:, 1:, 1:, :] = graph_attn_bias[:, 1:, 1:, :] + edge_input
        return graph_attn_bias


class GaussianKernel(nn.Module):
    def __init__(
        self,
        K: int = 128,
        num_pair: int = 512,
        std_width: float = 1.0,
        start: float = 0.0,
        stop: float = 9.0,
    ):
        super().__init__()
        self.K = K
        mean = torch.linspace(start, stop, K)
        self.std = std_width * (mean[1] - mean[0])
        self.register_buffer("mean", mean)
        self.mul = Embedding(num_pair, 1, padding_idx=0)
        self.bias = Embedding(num_pair, 1, padding_idx=0)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1.0)

    def forward(self, x: Tensor, atom_pair: Tensor) -> Tensor:
        mul = self.mul(atom_pair).abs().sum(dim=-2)
        bias = self.bias(atom_pair).sum(dim=-2)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.mean.float().view(-1)
        return gaussian(x.float(), mean, self.std)


class NonLinear(nn.Module):
    def __init__(self, input: int, output_size: int, hidden: Optional[int] = None):
        super().__init__()
        if hidden is None:
            hidden = input
        self.layer1 = Linear(input, hidden, init="relu")
        self.layer2 = Linear(hidden, output_size, init="final")

    def forward(self, x: Tensor) -> Tensor:
        x = self.layer1(x)
        x = F.gelu(x)
        x = self.layer2(x)
        return x

    def zero_init(self):
        nn.init.zeros_(self.layer2.weight)
        nn.init.zeros_(self.layer2.bias)


class SE3InvariantKernel(nn.Module):
    def __init__(
        self,
        pair_dim: int,
        num_pair: int,
        num_kernel: int,
        std_width: float = 1.0,
        start: float = 0.0,
        stop: float = 9.0,
    ):
        super().__init__()
        self.num_kernel = num_kernel
        self.gaussian = GaussianKernel(
            self.num_kernel,
            num_pair,
            std_width=std_width,
            start=start,
            stop=stop,
        )
        self.out_proj = NonLinear(self.num_kernel, pair_dim)

    def forward(self, dist: Tensor, node_type_edge: Tensor) -> Tensor:
        edge_feature = self.gaussian(dist, node_type_edge.long())
        return self.out_proj(edge_feature)


class MovementPredictionHead(nn.Module):
    def __init__(self, embed_dim: int, pair_dim: int, num_head: int):
        super().__init__()
        self.layer_norm = LayerNorm(embed_dim)
        self.embed_dim = embed_dim
        self.q_proj = Linear(embed_dim, embed_dim, bias=False, init="glorot")
        self.k_proj = Linear(embed_dim, embed_dim, bias=False, init="glorot")
        self.v_proj = Linear(embed_dim, embed_dim, bias=False, init="glorot")
        self.num_head = num_head
        self.scaling = (embed_dim // num_head) ** -0.5
        self.force_proj1 = Linear(embed_dim, 1, init="final", bias=False)
        self.linear_bias = Linear(pair_dim, num_head)
        self.pair_layer_norm = LayerNorm(pair_dim)
        self.dropout = 0.1

    def zero_init(self):
        nn.init.zeros_(self.force_proj1.weight)

    def forward(
        self,
        query: Tensor,
        pair: Tensor,
        attn_mask: Tensor,
        delta_pos: Tensor,
    ) -> Tensor:
        bsz, n_node, _ = query.size()
        query = self.layer_norm(query)
        q = (
            self.q_proj(query).view(bsz, n_node, self.num_head, -1).transpose(1, 2)
            * self.scaling
        )
        k = self.k_proj(query).view(bsz, n_node, self.num_head, -1).transpose(1, 2)
        v = self.v_proj(query).view(bsz, n_node, self.num_head, -1).transpose(1, 2)
        attn = q @ k.transpose(-1, -2)
        pair = self.pair_layer_norm(pair)
        bias = self.linear_bias(pair).permute(0, 3, 1, 2).contiguous()
        attn_probs = softmax_dropout(
            attn,
            self.dropout,
            self.training,
            mask=attn_mask.contiguous(),
            bias=bias.contiguous(),
        ).view(bsz, self.num_head, n_node, n_node)
        rot_attn_probs = attn_probs.unsqueeze(-1) * delta_pos.unsqueeze(1).type_as(attn_probs)
        rot_attn_probs = rot_attn_probs.permute(0, 1, 4, 2, 3)
        x = rot_attn_probs @ v.unsqueeze(2)
        x = x.permute(0, 3, 2, 1, 4).contiguous().view(bsz, n_node, 3, -1)
        return self.force_proj1(x).view(bsz, n_node, 3)


class DropPath(nn.Module):
    def __init__(self, prob: Optional[float] = None):
        super().__init__()
        self.drop_prob = prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

    def extra_repr(self) -> str:
        return f"prob={self.drop_prob}"


class TriangleMultiplication(nn.Module):
    def __init__(self, d_pair: int, d_hid: int):
        super().__init__()
        self.linear_ab_p = Linear(d_pair, d_hid * 2)
        self.linear_ab_g = Linear(d_pair, d_hid * 2, init="gating")
        self.linear_g = Linear(d_pair, d_pair, init="gating")
        self.linear_z = Linear(d_hid, d_pair, init="final")
        self.layer_norm_out = LayerNorm(d_hid)

    def forward(self, z: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        mask = mask.unsqueeze(-1)
        mask = mask * (mask.shape[-2] ** -0.5)
        g = self.linear_g(z)
        if self.training:
            ab = self.linear_ab_p(z) * mask * torch.sigmoid(self.linear_ab_g(z))
        else:
            ab = self.linear_ab_p(z)
            ab *= mask
            ab *= torch.sigmoid(self.linear_ab_g(z))
        a, b = torch.chunk(ab, 2, dim=-1)
        del z, ab
        a1 = permute_final_dims(a, (2, 0, 1))
        b1 = b.transpose(-1, -3)
        x = torch.matmul(a1, b1)
        del a1, b1
        b2 = permute_final_dims(b, (2, 0, 1))
        a2 = a.transpose(-1, -3)
        x = x + torch.matmul(a2, b2)
        del a, b, a2, b2
        x = permute_final_dims(x, (1, 2, 0))
        x = self.layer_norm_out(x)
        x = self.linear_z(x)
        return g * x


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 768,
        pair_dim: int = 64,
        pair_hidden_dim: int = 32,
        ffn_embedding_dim: int = 3072,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        activation_fn: str = "relu",
        droppath_prob: float = 0.0,
        pair_dropout: float = 0.25,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_attention_heads = num_attention_heads
        self.attention_dropout = attention_dropout
        if droppath_prob > 0.0:
            self.dropout_module = DropPath(droppath_prob)
        else:
            self.dropout_module = Dropout(dropout)
        self.activation_fn = get_activation_fn(activation_fn)
        head_dim = self.embedding_dim // self.num_attention_heads
        self.self_attn = Attention(
            self.embedding_dim,
            self.embedding_dim,
            self.embedding_dim,
            pair_dim=pair_dim,
            head_dim=head_dim,
            num_heads=self.num_attention_heads,
            gating=False,
            dropout=attention_dropout,
        )
        self.self_attn_layer_norm = LayerNorm(self.embedding_dim)
        self.ffn = Transition(
            self.embedding_dim,
            ffn_embedding_dim // self.embedding_dim,
            dropout=activation_dropout,
        )
        self.final_layer_norm = LayerNorm(self.embedding_dim)
        self.x_layer_norm_opm = LayerNorm(self.embedding_dim)
        self.opm = OuterProduct(self.embedding_dim, pair_dim, d_hid=pair_hidden_dim)
        self.pair_layer_norm_ffn = LayerNorm(pair_dim)
        self.pair_ffn = Transition(pair_dim, 1, dropout=activation_dropout)
        self.pair_dropout = pair_dropout
        self.pair_layer_norm_trimul = LayerNorm(pair_dim)
        self.pair_tri_mul = TriangleMultiplication(pair_dim, pair_hidden_dim)

    def shared_dropout(self, x: Tensor, shared_dim: int, dropout: float) -> Tensor:
        shape = list(x.shape)
        shape[shared_dim] = 1
        with torch.no_grad():
            mask = x.new_ones(shape)
        return F.dropout(mask, p=dropout, training=self.training) * x

    def forward(
        self,
        x: Tensor,
        pair: Tensor,
        pair_mask: Tensor,
        self_attn_mask: Optional[Tensor] = None,
        op_mask: Optional[Tensor] = None,
        op_norm: Optional[Tensor] = None,
    ):
        residual = x
        x = self.self_attn_layer_norm(x)
        x = self.self_attn(x, x, x, pair=pair, mask=self_attn_mask)
        x = self.dropout_module(x)
        x = residual + x
        x = x + self.dropout_module(self.ffn(self.final_layer_norm(x)))
        pair = pair + self.dropout_module(self.opm(self.x_layer_norm_opm(x), op_mask, op_norm))
        pair = pair + self.shared_dropout(
            self.pair_tri_mul(self.pair_layer_norm_trimul(pair), pair_mask),
            -3,
            self.pair_dropout,
        )
        pair = pair + self.dropout_module(self.pair_ffn(self.pair_layer_norm_ffn(pair)))
        return x, pair


class TransformerEncoderWithPair(nn.Module):
    def __init__(
        self,
        num_encoder_layers: int = 6,
        embedding_dim: int = 768,
        pair_dim: int = 64,
        pair_hidden_dim: int = 32,
        ffn_embedding_dim: int = 3072,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_fn: str = "gelu",
        droppath_prob: float = 0.0,
        pair_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_head = num_attention_heads
        self.layer_norm = LayerNorm(embedding_dim)
        self.pair_layer_norm = LayerNorm(pair_dim)
        self.layers = nn.ModuleList([])
        if droppath_prob > 0:
            droppath_probs = [
                x.item() for x in torch.linspace(0, droppath_prob, num_encoder_layers)
            ]
        else:
            droppath_probs = None
        self.layers.extend(
            [
                TransformerEncoderLayer(
                    embedding_dim=embedding_dim,
                    pair_dim=pair_dim,
                    pair_hidden_dim=pair_hidden_dim,
                    ffn_embedding_dim=ffn_embedding_dim,
                    num_attention_heads=num_attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    droppath_prob=droppath_probs[i] if droppath_probs is not None else 0,
                    pair_dropout=pair_dropout,
                )
                for i in range(num_encoder_layers)
            ]
        )

    def forward(
        self,
        x: Tensor,
        pair: Tensor,
        atom_mask: Tensor,
        pair_mask: Tensor,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        x = self.layer_norm(x)
        pair = self.pair_layer_norm(pair)
        op_mask = atom_mask.unsqueeze(-1)
        op_mask = op_mask * (op_mask.size(-2) ** -0.5)
        eps = 1e-3
        op_norm = 1.0 / (eps + torch.einsum("...bc,...dc->...bdc", op_mask, op_mask))
        for layer in self.layers:
            x, pair = layer(
                x,
                pair,
                pair_mask=pair_mask,
                self_attn_mask=attn_mask,
                op_mask=op_mask,
                op_norm=op_norm,
            )
        return x, pair


__all__ = [
    "Dropout",
    "Linear",
    "Embedding",
    "Transition",
    "Attention",
    "OuterProduct",
    "AtomFeature",
    "EdgeFeature",
    "GaussianKernel",
    "NonLinear",
    "SE3InvariantKernel",
    "MovementPredictionHead",
    "DropPath",
    "TriangleMultiplication",
    "TransformerEncoderLayer",
    "TransformerEncoderWithPair",
    "init_bert_params",
]
