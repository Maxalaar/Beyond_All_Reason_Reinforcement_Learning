"""Level 2 of the hierarchical attention architecture: aggregate N entity tokens into K tokens.

K queries attend over the entity tokens produced by Level 1, compressing a variable-length (and masked) set of
entities into one token per query. The queries are given by the caller (the actor: made from the observing unit's
token, so each unit asks the list what matters to it), or learned vectors (the centralized critic, which observes from
no unit).

When N = 0 (the maximum for that list is 0 in the configuration) or all entities in a batch element are padding, the
output is zero.
"""

import torch
import torch.nn as nn

from beyond_all_reason_reinforcement_learning.architecture.entity_encoder import attention_safe_mask


class CategoryAggregation(nn.Module):
    def __init__(
        self,
        d_level1: int,
        d_level2: int,
        number_category_attention_heads: int,
        number_learned_queries: int = 0,
    ):
        """``number_learned_queries``: the learned queries used when the caller gives none (0: the caller always
        gives them)."""
        super().__init__()
        assert d_level2 % number_category_attention_heads == 0, (
            f"d_level2 ({d_level2}) must be divisible by "
            f"number_category_attention_heads ({number_category_attention_heads})"
        )
        # project entity tokens (d_level1) → key / value space (d_level2)
        self.key_value_projector = nn.Linear(d_level1, d_level2)
        if number_learned_queries:
            self.learned_queries = nn.Parameter(torch.randn(number_learned_queries, d_level2))
        self.attention = nn.MultiheadAttention(
            embed_dim=d_level2,
            num_heads=number_category_attention_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.d_level2 = d_level2

    def forward(
        self,
        entity_tokens: torch.Tensor,  # (B, N, d_level1)
        entity_mask: torch.Tensor,  # (B, N) — 1.0 = real entity, 0.0 = padding
        queries: torch.Tensor | None = None,  # (B, K, d_level2), or None: the learned queries
    ) -> torch.Tensor:  # (B, K, d_level2)
        B, N, _ = entity_tokens.shape
        if queries is None:
            queries = self.learned_queries.expand(B, -1, -1)  # (B, K, d_level2)
        K = queries.shape[1]

        if N == 0:
            return torch.zeros(B, K, self.d_level2, device=entity_tokens.device, dtype=entity_tokens.dtype)
        kv = self.key_value_projector(entity_tokens)  # (B, N, d_level2)
        # Rows with no real entity: zero (see attention_safe_mask).
        safe_mask, all_padding = attention_safe_mask(entity_mask == 0.0)
        tokens, _ = self.attention(queries, kv, kv, key_padding_mask=safe_mask)
        return tokens.masked_fill(all_padding[:, None, None], 0.0)  # (B, K, d_level2)
