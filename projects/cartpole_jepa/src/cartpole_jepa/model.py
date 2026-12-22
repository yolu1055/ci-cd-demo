import copy
import math

import torch
from torch import nn

HS, D = 3, 64


class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):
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

    def forward(self, x):
        # x = x.view(x.size(0), -1)
        # print(f"输入x形状: {x.shape}")

        B, N, C = x.shape

        # 1. 计算 Q、K、V
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # 2. 拆分为多个注意力头
        q = q.reshape(x.size(0), -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(x.size(0), -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(x.size(0), -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 计算注意力分数
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 4. Softmax 归一化
        attention = torch.softmax(scores, dim=-1)

        # 5. 注意力权重与 V 相乘
        out = attention @ v

        # 6. 拼接多个注意力头
        out = out.transpose(1, 2).reshape(B, N, C)

        # 7. 输出线性映射
        out = self.fc(out)

        return out



class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, dim_feedforward=128):
        super().__init__()

        # 1. 多头注意力
        self.attention = MultiHeadAttention(
            embed_dim, num_heads
        )
        # self.dropout = nn.Dropout(dropout)

        # 2. 前馈神经网络
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, embed_dim)
        )

        # 3. 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):

        # 多头注意力 + 残差连接 + LayerNorm
        x = self.norm1(x + self.attention(x))

        # 前馈网络 + 残差连接 + LayerNorm
        x = self.norm2(x + self.ffn(x))

        return x


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()

        self.layers = nn.ModuleList([
            copy.deepcopy(encoder_layer)
            for _ in range(num_layers)
        ])

    def forward(self, x):

        for layer in self.layers:
            x = layer(x)

        return x


class ViT(nn.Module): # viT is a big guy, patch transfer the image into a latent representation.
    # 3 means RGB channels, 8 means patch size, D means latent dimension,
    # 65 means the number of patches + 1 for the class token.   kernel size 8
    # output channel : 64 embedding dimentation,
    #  stride=8 each time move 8 pixels.
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, D, 8, stride=8)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.randn(1, 65, D) * .02)
        self.blocks = TransformerEncoder(TransformerEncoderLayer(D, 4, 128), 1)

    def forward(self, x):
        # transfer the two dimensional image into a one dimensional sequence of patches, and add the class token to the beginning of the sequence.
        x = self.patch(x).flatten(2).transpose(1, 2)
        # cLS token：add the global features.
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        return self.blocks(x + self.pos)[:, 0] # position encoding. Telling the model the image position of each patch.

class JEPA(nn.Module):# Joint Embedding Predictive Architecture is a model that learns to predict future states based on current states and actions. Encoder（编码器）+ Predictor（预测器）+ Target Representation（目标潜在表示）+ Prediction Loss（预测损失）
    def __init__(self):
        super().__init__()
        self.encoder = ViT()
        self.projector = nn.Linear(D, D)
        self.action_encoder = nn.Embedding(2, D)### action is encoded by the embedding.
        self.pos = nn.Parameter(torch.randn(1, HS, D) * .02)
        ## Embedding dimension D=64, number of heads=4, feedforward dimension=128, number of layers=1
        self.predictor = TransformerEncoder(TransformerEncoderLayer(D, 4, 128), 1)
        self.pred_proj = nn.Linear(D, D)

    def encode(self, info):
        x = info['pixels']
        b, t = x.shape[:2] # contact the batch and time dimensions together, b is the batch size, t is the time steps.
        info['emb'] = self.projector(self.encoder(x.flatten(0, 1))).reshape(b, t, D)
        if 'action' in info:
            #### figrure is encoded by the vit, action is encoded by the Embedding.
            info['act_emb'] = self.action_encoder(info['action'].long())
        return info

    def predict(self, emb, act_emb):
        t = emb.size(1)
        return self.pred_proj(self.predictor(emb + act_emb + self.pos[:, :t]))

    def rollout(self, emb, past_actions, candidates):# 批量预测候选动作序列的结果
        # implement the rollout function to predict future states based on past actions and candidate actions. The function takes in the current embedding, past actions, and candidate actions, and returns the predicted future .
        # candidates: [S, horizon]; past_actions: [HS-1]
        s = candidates.size(0)
        z = emb.expand(s, -1, -1)
        actions = past_actions[None].expand(s, -1)
        for t in range(candidates.size(1)):
            actions = torch.cat([actions, candidates[:, t:t+1]], dim=1)
            pred = self.predict(z[:, -HS:], self.action_encoder(actions[:, -HS:]))[:, -1:] # 最后输出三个动作，
            z = torch.cat([z, pred], dim=1)
        return z

    def criterion(self, predicted, goal):  # 计算预测终点与目标之间的距离
        # calculate the cost between predicted future states and the goal state
        return (predicted[:, -1] - goal).square().sum(-1)

    def get_cost(self, pixels, past_actions, candidates, goal):
        emb = self.encode({'pixels': pixels})['emb']
        return self.criterion(self.rollout(emb, past_actions, candidates), goal)
