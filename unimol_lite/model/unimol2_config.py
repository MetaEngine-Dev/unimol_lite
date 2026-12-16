"""Configuration for the lightweight pure-PyTorch Uni-Mol2 implementation."""

from typing import Any, Dict

from transformers import PretrainedConfig


#: Official Uni-Mol2 model-zoo presets (model zoo README / base_architecture).
UNIMOL2_PRESETS: Dict[str, Dict[str, Any]] = {
    "84M": dict(
        encoder_layers=12,
        encoder_embed_dim=768,
        encoder_ffn_embed_dim=768,
        encoder_attention_heads=48,
        pair_embed_dim=512,
        pair_hidden_dim=64,
    ),
    "164M": dict(
        encoder_layers=24,
        encoder_embed_dim=768,
        encoder_ffn_embed_dim=768,
        encoder_attention_heads=48,
        pair_embed_dim=512,
        pair_hidden_dim=64,
    ),
    "310M": dict(
        encoder_layers=32,
        encoder_embed_dim=1024,
        encoder_ffn_embed_dim=1024,
        encoder_attention_heads=64,
        pair_embed_dim=512,
        pair_hidden_dim=64,
    ),
    "570M": dict(
        encoder_layers=32,
        encoder_embed_dim=1536,
        encoder_ffn_embed_dim=1536,
        encoder_attention_heads=96,
        pair_embed_dim=512,
        pair_hidden_dim=64,
    ),
    "1.1B": dict(
        encoder_layers=64,
        encoder_embed_dim=1536,
        encoder_ffn_embed_dim=1536,
        encoder_attention_heads=96,
        pair_embed_dim=512,
        pair_hidden_dim=64,
    ),
}


class UniMol2Config(PretrainedConfig):
    """Configuration for :class:`unimol_lite.model.unimol2.UniMol2Model`.

    Defaults match the smallest official model (84M) and include the masked-LM
    head because the official 84M checkpoint contains ``lm_head.*`` weights.
    """

    model_type = "unimol2"

    def __init__(
        self,
        encoder_layers: int = 12,
        encoder_embed_dim: int = 768,
        encoder_ffn_embed_dim: int = 768,
        encoder_attention_heads: int = 48,
        pair_embed_dim: int = 512,
        pair_hidden_dim: int = 64,
        pair_dropout: float = 0.25,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        pooler_dropout: float = 0.0,
        activation_fn: str = "gelu",
        pooler_activation_fn: str = "tanh",
        max_seq_len: int = 512,
        post_ln: bool = False,
        mode: str = "infer",
        masked_token_loss: float = 1.0,
        masked_coord_loss: float = -1.0,
        masked_dist_loss: float = -1.0,
        x_norm_loss: float = -1.0,
        delta_pair_repr_norm_loss: float = -1.0,
        droppath_prob: float = 0.0,
        notri: bool = False,
        gaussian_std_width: float = 1.0,
        gaussian_mean_start: float = 0.0,
        gaussian_mean_stop: float = 9.0,
        **kwargs: Any,
    ) -> None:
        self.encoder_layers = int(encoder_layers)
        self.encoder_embed_dim = int(encoder_embed_dim)
        self.encoder_ffn_embed_dim = int(encoder_ffn_embed_dim)
        self.encoder_attention_heads = int(encoder_attention_heads)
        self.pair_embed_dim = int(pair_embed_dim)
        self.pair_hidden_dim = int(pair_hidden_dim)
        self.pair_dropout = float(pair_dropout)
        self.dropout = float(dropout)
        self.emb_dropout = float(emb_dropout)
        self.attention_dropout = float(attention_dropout)
        self.activation_dropout = float(activation_dropout)
        self.pooler_dropout = float(pooler_dropout)
        self.activation_fn = activation_fn
        self.pooler_activation_fn = pooler_activation_fn
        self.max_seq_len = int(max_seq_len)
        self.post_ln = bool(post_ln)
        self.mode = mode
        self.masked_token_loss = float(masked_token_loss)
        self.masked_coord_loss = float(masked_coord_loss)
        self.masked_dist_loss = float(masked_dist_loss)
        self.x_norm_loss = float(x_norm_loss)
        self.delta_pair_repr_norm_loss = float(delta_pair_repr_norm_loss)
        self.droppath_prob = float(droppath_prob)
        self.notri = bool(notri)
        self.gaussian_std_width = float(gaussian_std_width)
        self.gaussian_mean_start = float(gaussian_mean_start)
        self.gaussian_mean_stop = float(gaussian_mean_stop)
        super().__init__(**kwargs)

    @classmethod
    def from_preset(cls, name: str = "84M", **overrides: Any) -> "UniMol2Config":
        """Create a config from an official Uni-Mol2 model-zoo preset."""
        if name not in UNIMOL2_PRESETS:
            raise ValueError(
                f"unknown UniMol2 preset {name!r}; choose from {sorted(UNIMOL2_PRESETS)}"
            )
        kwargs = dict(UNIMOL2_PRESETS[name])
        kwargs.update(overrides)
        return cls(**kwargs)
