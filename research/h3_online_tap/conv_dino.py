import torch, timm
from safetensors.torch import load_file, save_file
from transformers import DINOv3ViTConfig, DINOv3ViTModel
b = load_file('w/dinov3splus_qkvb.safetensors')
c = DINOv3ViTConfig(hidden_size=384, intermediate_size=1536, num_hidden_layers=12, num_attention_heads=6, use_gated_mlp=True, patch_size=16, num_register_tokens=4, hidden_act="silu")
m = DINOv3ViTModel(c); sd = {}
sd['embeddings.cls_token'] = b['cls_token']; sd['embeddings.register_tokens'] = b['reg_token']
sd['embeddings.patch_embeddings.weight'] = b['patch_embed.proj.weight']; sd['embeddings.patch_embeddings.bias'] = b['patch_embed.proj.bias']
sd['embeddings.mask_token'] = m.state_dict()['embeddings.mask_token']
sd['norm.weight'] = b['norm.weight']; sd['norm.bias'] = b['norm.bias']
for i in range(12):
    p = f'blocks.{i}.'; q, k, v = b[p + 'attn.qkv.weight'].chunk(3)
    h = f'layer.{i}.'
    sd[h+'attention.q_proj.weight'] = q; sd[h+'attention.k_proj.weight'] = k; sd[h+'attention.v_proj.weight'] = v
    sd[h+'attention.q_proj.bias'] = b[p+'attn.q_bias']; sd[h+'attention.v_proj.bias'] = b[p+'attn.v_bias']
    sd[h+'attention.o_proj.weight'] = b[p+'attn.proj.weight']; sd[h+'attention.o_proj.bias'] = b[p+'attn.proj.bias']
    for n in '12': sd[h+f'norm{n}.weight'] = b[p+f'norm{n}.weight']; sd[h+f'norm{n}.bias'] = b[p+f'norm{n}.bias']; sd[h+f'layer_scale{n}.lambda1'] = b[p+f'gamma_{n}']
    sd[h+'mlp.gate_proj.weight'] = b[p+'mlp.fc1_g.weight']; sd[h+'mlp.gate_proj.bias'] = b[p+'mlp.fc1_g.bias']
    sd[h+'mlp.up_proj.weight'] = b[p+'mlp.fc1_x.weight']; sd[h+'mlp.up_proj.bias'] = b[p+'mlp.fc1_x.bias']
    sd[h+'mlp.down_proj.weight'] = b[p+'mlp.fc2.weight']; sd[h+'mlp.down_proj.bias'] = b[p+'mlp.fc2.bias']
print(m.load_state_dict(sd, strict=False))
m.eval()
t = timm.create_model('vit_small_plus_patch16_dinov3_qkvb', pretrained=False, num_classes=0); print(t.load_state_dict(b, strict=False)); t.eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    o = m(pixel_values=x).last_hidden_state; ft = t.forward_features(x)
print(o.shape, ft.shape, (o - ft).abs().max().item(), o.abs().mean().item())
m.save_pretrained('w/dinov3_splus_hf')
