import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import sys
# 核苷酸映射到One-Hot编码
nucleotide_to_one_hot = {
    'A': [1, 1, 1],
    'C': [0, 0, 1],
    'G': [1, 0, 0],
    'T': [0, 1, 0]
}
def one_hot_encode(sequences):
    one_hot_matrix = []
    for seq in sequences:
        seq_one_hot = []
        for nucleotide in seq:
            seq_one_hot.append(nucleotide_to_one_hot[nucleotide])
        one_hot_matrix.append(np.array(seq_one_hot))
    return np.array(one_hot_matrix)


class Embedding(nn.Module):
    def __init__(self):
        super(Embedding, self).__init__()

    def forward(self, seqs, device):
        # print(seqs)
        a = one_hot_encode(seqs)
        b = torch.tensor(a, dtype=torch.float32).to(device)
        c = b.permute(0, 2, 1)
        return c


class PositionalEncoding(nn.Module):
    def __init__(self):
        super(PositionalEncoding, self).__init__()
        d_model = 100
        max_len = 1000
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: [batch_size, seq_len, d_model]
        self.register_buffer('pe', pe)
        return

    def forward(self, x):
        x = x.permute(0, 2, 1)
        pe = self.pe
        seq_len = x.size(1)
        x = x + pe[:, :seq_len, :]
        x = x.permute(0, 2, 1)
        return x


# 一维卷积版本的DenseLayer
class _DenseLayer(nn.Module):
    def __init__(self, num_input_features, growth_rate, drop_rate=0.0):
        super(_DenseLayer, self).__init__()
        # 卷积3x3，提取特征
        self.conv1d = nn.Conv1d(num_input_features, growth_rate, kernel_size=3, padding=1, bias=False)
        # self.bn= nn.BatchNorm1d(growth_rate)
        self.relu = nn.ReLU()
        # dropout层
        self.drop_rate = drop_rate
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        # 前向传播
        out = self.relu(self.conv1d(x))
        # 如果使用dropout
        if self.drop_rate > 0:
            # out = F.dropout(out, p=self.drop_rate, training=self.training)
            out = self.dropout(out)
        # 将输入和输出拼接
        out = torch.cat([x, out], 1)
        return out


# 一维卷积版本的DenseBlock
class _DenseBlock(nn.Module):
    def __init__(self, num_layers, num_input_features, growth_rate, drop_rate=0.0):
        super(_DenseBlock, self).__init__()
        # 创建多个DenseLayer
        layers = []
        for i in range(num_layers):
            layers.append(_DenseLayer(num_input_features + i * growth_rate, growth_rate, drop_rate))
        self.dense_layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.dense_layers(x)


# 一维卷积版本的Transition
class _Transition(nn.Module):
    def __init__(self, num_input_features, num_output_features):
        super(_Transition, self).__init__()

        # 使用1x1卷积来减小通道数
        self.conv = nn.Conv1d(num_input_features, num_output_features, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(num_output_features)
        self.relu = nn.ReLU()
        # 使用池化层减小特征图的长度
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        # x=F.relu(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


# 一维卷积的DenseNet
class DenseNet1D(nn.Module):
    def __init__(self, num_init_features, growth_rate, block_config, drop_rate=0.2):
        super(DenseNet1D, self).__init__()

        # 初始卷积层
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(num_init_features),
            nn.ReLU())

        # 创建每个DenseBlock
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(num_layers, num_features, growth_rate, drop_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + num_layers * growth_rate

            if i != len(block_config) - 1:  # 最后一个密集块之后不需要过渡层
                trans = _Transition(num_features, num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2

    def forward(self, x):
        x = self.features(x)
        return x


class NormRaw(nn.Module):
    def __init__(self):
        super(NormRaw, self).__init__()
        return

    def forward(self, x):
        return x


def getNorm(norm, nHid):
    if False:
        sys.exit('wrong!')
    elif norm == 'BatchNorm':
        normalization = nn.BatchNorm1d(nHid)
    elif norm == 'LayerNorm':
        normalization = nn.LayerNorm(nHid)
    elif norm == 'None':
        normalization = NormRaw()
    else:
        sys.exit('wrong normalization: {norm}')
    return normalization


def get_attn_pad_mask(seq_q, seq_k):
    batch_size, len_q = seq_q.size()
    batch_size, len_k = seq_k.size()
    # eq(zero) is PAD token
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # [batch_size, 1, len_k], True is masked
    pad_attn_mask = pad_attn_mask.expand(batch_size, len_q, len_k)  # [batch_size, len_q, len_k]
    for i in range(batch_size):
        query_zero = torch.where(seq_q[i] == 0)[0]
        for index in query_zero:
            pad_attn_mask[i][index] = True
    return pad_attn_mask


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout):
        super(ScaledDotProductAttention, self).__init__()
        self.Dropout = nn.Dropout(dropout)
        return

    def forward(self, Q, K, V, attn_mask):
        Dropout = self.Dropout

        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k)  # scores : [batch_size, n_heads, len_q, len_k]
        if attn_mask is not None:
            scores.masked_fill_(attn_mask, -1e9)  # Fills elements of self tensor with value where mask is True.

        attn = nn.Softmax(dim=-1)(scores)
        attn = Dropout(attn)
        context = torch.matmul(attn, V)  # [batch_size, n_heads, len_q, d_v]
        return context, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        assert d_model % n_heads == 0
        d_k = d_model // n_heads
        self.d_k = d_k

        # We assume d_v always equals d_k
        W_Q = nn.Linear(d_model, d_model)
        W_K = nn.Linear(d_model, d_model)
        W_V = nn.Linear(d_model, d_model)
        fc = nn.Linear(d_model, d_model)

        self.W_Q = W_Q
        self.W_K = W_K
        self.W_V = W_V
        self.fc = fc
        self.attObj = ScaledDotProductAttention(dropout)
        return

    def forward(self, input_Q, input_K, input_V, attn_mask):
        d_k = self.d_k
        n_heads = self.n_heads
        d_model = self.d_model

        W_Q = self.W_Q
        W_K = self.W_K
        W_V = self.W_V

        attObj = self.attObj

        fc = self.fc

        batch_size = input_Q.size(0)
        # (B, S, D) -proj-> (B, S, D_new) -split-> (B, S, H, W) -trans-> (B, H, S, W)
        Q = W_Q(input_Q).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # Q: [batch_size, n_heads, len_q, d_k]
        K = W_K(input_K).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # K: [batch_size, n_heads, len_k, d_k]
        V = W_V(input_V).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # V: [batch_size, n_heads, len_v(=len_k), d_v]
        if attn_mask is not None:
            # raw attn_mask: [batch_size, len_q, len_k]
            attn_mask = attn_mask.unsqueeze(1).repeat(1, n_heads, 1,1)  # attn_mask : [batch_size, n_heads, seq_len, seq_len]

        # context: [batch_size, n_heads, len_q, d_v], attn: [batch_size, n_heads, len_q, len_k]
        context, attn = attObj(Q, K, V, attn_mask)
        context = context.transpose(1, 2).reshape(batch_size, -1, d_model)  # context: [batch_size, len_q, d_model]
        output = fc(context)  # [batch_size, len_q, d_model]
        return output, attn


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PoswiseFeedForwardNet, self).__init__()
        # d_model = args['hidDim']
        # d_ff = args['d_ff']

        self.fc = nn.Sequential(nn.Linear(d_model, d_ff),
                                nn.ReLU(),
                                nn.Linear(d_ff, d_model)
                                )
        return

    def forward(self, inputs):
        '''
        inputs: [batch_size, seq_len, d_model]
        '''
        output = self.fc(inputs)
        return output  # [batch_size, seq_len, d_model]


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, norm, batch_norm_dim):
        super(EncoderLayer, self).__init__()
        enc_self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.enc_self_attn = enc_self_attn

        if norm == 'BatchNorm':
            attNorm = getNorm(norm, batch_norm_dim)
        else:
            attNorm = getNorm(norm, d_model)
        # attNorm = nn.LayerNorm(d_model)
        self.attNorm = attNorm

        attDrop = nn.Dropout(dropout)
        self.attDrop = attDrop

        pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)
        self.pos_ffn = pos_ffn

        if norm == 'BatchNorm':
            ffnNorm = getNorm(norm, batch_norm_dim)
        else:
            ffnNorm = getNorm(norm, d_model)  # nn.LayerNorm(d_model)
        self.ffnNorm = ffnNorm

        ffnDrop = nn.Dropout(dropout)
        self.ffnDrop = ffnDrop
        return

    def forward(self, enc_inputs, enc_self_attn_mask):
        '''
        enc_inputs: [batch_size, src_len, d_model]
        enc_self_attn_mask: [batch_size, src_len, src_len]
        '''
        enc_self_attn = self.enc_self_attn
        attNorm = self.attNorm
        attDrop = self.attDrop
        pos_ffn = self.pos_ffn
        ffnNorm = self.ffnNorm
        ffnDrop = self.ffnDrop

        # enc_outputs: [batch_size, src_len, d_model], attn: [batch_size, n_heads, src_len, src_len]
        att_outputs, attn = enc_self_attn(enc_inputs, enc_inputs, enc_inputs,
                                          enc_self_attn_mask)  # att_outputs to same Q,K,V
        enc_outputs = enc_inputs + att_outputs
        enc_outputs = attNorm(enc_outputs)
        enc_outputs = attDrop(enc_outputs)

        ffn_outputs = pos_ffn(enc_outputs)  # ffn_outputs: [batch_size, src_len, d_model]
        ffn_outputs = enc_outputs + ffn_outputs
        ffn_outputs = ffnNorm(ffn_outputs)
        ffn_outputs = ffnDrop(ffn_outputs)
        return ffn_outputs  # , attn


class FusionDense(nn.Module):
    def __init__(self):
        super(FusionDense, self).__init__()
        self.embedding = Embedding()
        self.dense = DenseNet1D(num_init_features=32, growth_rate=32, block_config=[3, 3, 3, 3], drop_rate=0.2)
        self.trans = EncoderLayer(25, 5, 184, 0.2, 'BatchNorm', 184)
        self.classification = nn.Sequential(
            nn.Linear(4600, 184),
            nn.Dropout(0.4),
            nn.ReLU(),
            nn.Linear(184, 2),
            nn.Softmax(dim=1),
        )

    def forward(self, seqs, device):
        Embed = self.embedding(seqs, device)
        se = self.dense(Embed)
        se = self.trans(se, None)
        x = se.reshape(se.size(0), -1)
        for layer in self.classification[:-1]:
            x = layer(x)
        embedding = x
        output = self.classification[-1](x)
        return output, embedding