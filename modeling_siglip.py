from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
class SiglipVisionConfig:
    def __init__(
            self,
            hidden_size=768, # embedding size of the ViT
            intermediate_size=3072, # size of the linear layer of the ffn
            num_hidden_layers=12,
            num_attention_heads=12,
            num_channels=3,
            image_size=224,
            patch_size=16,
            layer_norm_eps=1e-6,
            attention_dropout=0.0,
            num_image_tokens: int = None, # size of the vocabulary ?
            **kwargs

    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.num_image_tokens = num_image_tokens


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size, # no overlaping patches
            padding="valid" # no padding ?
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2 # number of embeddings within an image
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand((1, -1)),
            persistent=False
        )

    def forward(self, pixel_valeus: torch.FloatTensor) -> torch.Tensor:
        _, _, height, witdh = pixel_valeus.shape

        # [bs, C, H, W] -> [bs, embed_dim, num_patches_H, num_patches_W]
        patch_embeds = self.patch_embedding(pixel_valeus)

        # [bs, embed_dim, num_patches_H, num_patches_W] -> [bs, embed_dim, num_patches]
        embeddings = patch_embeds.flatten(2) 

        # [bs, num_embed, num_patches] -> [bs, num_patches, embed_dim]
        embeddings = embeddings.transpose(1, 2)

        embeddings = embeddings + self.position_embedding(self.position_ids)
        return embeddings


class SiglipAttention(nn.Module):

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5 
        self.dropout = config.attention_dropout

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # bs, num_patches, _
        batch_size, seq_len , _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # [bs, num_heads, num_patches, head_dim]
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        key_states = key_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        value_states = value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)

        # [bs , num_heads, num_patches, num_patches]
        attn_weights = (torch.matmul(query_states, key_states.transpose(2,3)) * self.scale)

        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, seq_len)}, but is"
                f" {attn_weights.size()}"
            )
        # softmax row by row
        # float32 to have good precision for the exponential calcul 
        # and then once we have the distribution [0, 1], can allow us to get back to query states dtype
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        # dropout during training
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        # Weighted sum : softmax(qkT) @ values_states
        # [bs, num_heads, num_patches, num_patches] -> [bs, num_heads, num_patches, head_dim] 
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (batch_size, self.num_heads, seq_len, self.head_dim):
            raise ValueError(
                f"Attention output should be of size {(batch_size, self.num_heads, seq_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        # [bs, num_heads, num_patches, head_dim] -> [bs, num_patches, num_heads, head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        # contiguous in memory so the reshape is done without any computation overhead (stride of the tensor)

        # Concatenation of all the heads
        # [bs, num_patches, num_heads, head_dim] -> [vs, num_patches, embed_dim]
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dim)
        # Mixing the heads outputs
        attn_output = self.out_proj(attn_output)
        
        return attn_output, attn_weights
        
        

class SiglipMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(in_features=config.hidden_size, out_features=config.intermediate_size)
        self.fc2 = nn.Linear(in_features=config.intermediate_size, out_features=config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        # [bs, num_patches, embed_dim] -> [bs, num_patches, intermediate_size]
        hidden_states = self.fc1(hidden_states)

        # same
        # non linearity function defines the flow of the grad?
        hidden_states = F.gelu(hidden_states, approximate='tanh')
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = SiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)


    def forward(
            self,
            hidden_states: torch.Tensor
    ) -> torch.Tensor:
        
        # [bs, num_patches, embed_dim] -> same
        residual = hidden_states

        # [bs, num_patches, embed_dim] -> same
        hidden_states = self.layer_norm1(hidden_states)

        # [bs, num_patches, embed_dim] -> same 
        # embeddings -> contextualized embeddings
        hidden_states, _ = self.self_attn(hidden_states)

        # skip connection
        # [bs, num_patches, embed_dim] -> same
        hidden_states = residual + hidden_states
        residual = hidden_states
        # [bs, num_patches, embed_dim] -> same
        hidden_states = self.layer_norm2(hidden_states)

        # same
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states

        return hidden_states


class SiglipEncoder(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        # inputs_embeds : [bs, num_patches, embed_dim]
        hidden_states = input_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states)
        
        # [bs, num_patches, embed_dim] -> [bs, num_patches, embed_dim]
        return hidden_states
    


class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)


    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # [bs, C, H, W] -> [bs, num_patches, embed_dim]
        
        hidden_state = self.embeddings(pixel_values)

        last_hidden_state = self.encoder(input_embeds=hidden_state)
        last_hidden_state = self.post_layernorm(last_hidden_state)
        return last_hidden_state

class SiglipVisionModel(nn.Module):

    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values) -> Tuple:
        # [bs, C, H, W] -> [bs, num_patches, embed_dim]
        return self.vision_model(pixel_values=pixel_values)