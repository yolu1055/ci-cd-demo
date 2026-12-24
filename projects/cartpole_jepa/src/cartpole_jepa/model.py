"""Define visual encoders and action-conditioned JEPA predictors."""

import copy
import math

import torch
from torch import nn

HS, D = 3, 64


class MultiHeadAttention(nn.Module):
    """Compute scaled dot-product attention across multiple heads."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
    ) -> None:
        """
        Returns:
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        assert embed_dim % num_heads == 0

        self.head_dim = embed_dim // num_heads

        # Q、K、V 线性映射
        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)

        # 多头拼接后的输出映射
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply multi-head self-attention to a sequence of tokens.

        Args:
            features: Input tensor of shape (batch_size, num_tokens, embed_dim).

        Returns:
            Attention output with the same shape as the input.
        """

        batch_size, num_tokens, embed_dim = features.shape

        # 1. 计算 Q、K、V
        query = self.q(features)
        key = self.k(features)
        value = self.v(features)

        # 2. 拆分为多个注意力头
        query = query.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = key.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        value = value.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # 3. 计算注意力分数
        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 4. Softmax 归一化
        attention = torch.softmax(scores, dim=-1)

        # 5. 注意力权重与 V 相乘
        out = attention @ value

        # 6. 拼接多个注意力头

        out = out.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)

        # 7. 输出线性映射
        out = self.fc(out)

        return out


class TransformerEncoderLayer(nn.Module):
    """Combine self-attention and a feedforward network with residuals."""

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        dim_feedforward: int = 128,
    ) -> None:
        super().__init__()

        # 1. 多头注意力
        self.attention = MultiHeadAttention(embed_dim, num_heads)

        # 2. 前馈神经网络
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, embed_dim),
        )

        # 3. 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and feedforward transformations.

        Args:
            features: Input token embeddings of shape (batch_size, num_tokens, embed_dim).

        Returns:
            Normalized token embeddings with the same shape as the input.
        """

        # 多头注意力 + 残差连接 + LayerNorm
        features = self.norm1(features + self.attention(features))

        # 前馈网络 + 残差连接 + LayerNorm
        features = self.norm2(features + self.ffn(features))

        return features


class TransformerEncoder(nn.Module):
    """Stack independent copies of a Transformer encoder layer."""

    def __init__(
        self,
        encoder_layer: TransformerEncoderLayer,
        num_layers: int,
    ) -> None:
        super().__init__()

        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for layer_index in range(num_layers)]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pass token embeddings through all encoder layers.

        Args:
            features: Input token embeddings.

        Returns:
            The output embeddings from the final encoder layer.
        """
        for layer in self.layers:
            features = layer(features)

        return features


class ViT(nn.Module):
    """Encode RGB images into latent features using a vision Transformer."""

    def __init__(self) -> None:
        """Initialize patch embeddings and the Transformer encoder."""
        super().__init__()
        self.patch = nn.Conv2d(3, D, 8, stride=8)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.randn(1, 65, D) * 0.02)
        self.blocks = TransformerEncoder(TransformerEncoderLayer(D, 4, 128), 1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode RGB images into visual embeddings.

        Args:
            pixels: Image tensor of shape (batch_size, 3, 64, 64).

        Returns:
            Class-token embeddings of shape (batch_size, D).
        """
        # transfer the two dimensional image into a one dimensional sequence of patches, and add the class token to the beginning of the sequence.
        tokens = self.patch(pixels).flatten(2).transpose(1, 2)
        # cLS token：add the global features.
        tokens = torch.cat([self.cls.expand(tokens.size(0), -1, -1), tokens], dim=1)
        return self.blocks(tokens + self.pos)[
            :, 0
        ]  # position encoding. Telling the model the image position of each patch.


class JEPA(
    nn.Module
):  # Joint Embedding Predictive Architecture is a model that learns to predict future states based on current states and actions. Encoder（编码器）+ Predictor（预测器）+ Target Representation（目标潜在表示）+ Prediction Loss（预测损失）
    """Predict future visual embeddings conditioned on CartPole actions."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ViT()
        self.projector = nn.Linear(D, D)
        self.action_encoder = nn.Embedding(
            2, D
        )  ### action is encoded by the embedding.
        self.pos = nn.Parameter(torch.randn(1, HS, D) * 0.02)
        ## Embedding dimension D=64, number of heads=4, feedforward dimension=128, number of layers=1
        self.predictor = TransformerEncoder(TransformerEncoderLayer(D, 4, 128), 1)
        self.pred_proj = nn.Linear(D, D)

    def encode(
        self,
        info: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Encode image sequences and optional actions.

        Args:
            info: Dictionary containing pixel sequences and optional actions.

        Returns:
            The input dictionary updated with visual embeddings under "emb"
            and optional action embeddings under "act_emb".
        """

        pixels = info["pixels"]
        batch_size, time_steps = pixels.shape[
            :2
        ]  # contact the batch and time dimensions together, b is the batch size, t is the time steps.
        info["emb"] = self.projector(self.encoder(pixels.flatten(0, 1))).reshape(
            batch_size, time_steps, D
        )
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"].long())
        return info

    def predict(
        self,
        emb: torch.Tensor,
        act_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the next visual embeddings from observations and actions.

        Args:
            emb: Visual embeddings of shape (batch_size, time_steps, D).
            act_emb: Action embeddings aligned with the visual embeddings.

        Returns:
            Predicted embeddings of shape (batch_size, time_steps, D).
        """
        time_steps = emb.size(1)
        return self.pred_proj(self.predictor(emb + act_emb + self.pos[:, :time_steps]))

    def rollout(
        self,
        emb: torch.Tensor,
        past_actions: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Predict future embeddings for candidate action sequences.

        Args:
            emb: Historical visual embeddings of shape (1, HS, D).
            past_actions: Historical actions of shape (HS - 1,).
            candidates: Candidate actions of shape (num_candidates, horizon).

        Returns:
            Historical and predicted embeddings of shape
            (num_candidates, HS + horizon, D).
        """
        num_candidates = candidates.size(0)
        embeddings = emb.expand(num_candidates, -1, -1)
        actions = past_actions[None].expand(num_candidates, -1)
        for step_index in range(candidates.size(1)):
            actions = torch.cat(
                [actions, candidates[:, step_index : step_index + 1]], dim=1
            )
            pred = self.predict(
                embeddings[:, -HS:], self.action_encoder(actions[:, -HS:])
            )[:, -1:]  # 最后输出三个动作，
            embeddings = torch.cat([embeddings, pred], dim=1)
        return embeddings

    def criterion(
        self,
        predicted: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the squared distance between final predictions and a goal.

        Args:
            predicted: Predicted embedding trajectories.
            goal: Target visual embedding.

        Returns:
            A tensor containing one squared distance per candidate.
        """
        # 计算预测终点与目标之间的距离
        # calculate the cost between predicted future states and the goal state
        return (predicted[:, -1] - goal).square().sum(-1)

    def get_cost(
        self,
        pixels: torch.Tensor,
        past_actions: torch.Tensor,
        candidates: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate candidate action sequences against a target embedding.

        Args:
            pixels: Historical RGB observations.
            past_actions: Actions associated with previous observations.
            candidates: Candidate future action sequences.
            goal: Target visual embedding.

        Returns:
            One planning cost per candidate action sequence.
        """
        emb = self.encode({"pixels": pixels})["emb"]
        return self.criterion(self.rollout(emb, past_actions, candidates), goal)
