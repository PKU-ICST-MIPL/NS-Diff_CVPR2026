num_frames = 113
fps = 24
frame_interval = 1
resolution = "720p"
aspect_ratio = "9:16"

save_dir = "samples/"
multi_resolution = "STDiT2"
seed = 42
batch_size = 1
dtype = "bf16"

model = dict(
    type="STDiT3-XL/2",
    from_pretrained="ckpts/OpenSora-STDiT-v4-360p",
    qk_norm=True,
    enable_flash_attn=True,
    enable_layernorm_kernel=False,
    kernel_size=(8, 8, -1),
    use_spatial_rope=True,
    force_huggingface=True,
)
vae = dict(
    type="OpenSoraVAE_V1_3",
    from_pretrained="ckpts/OpenSora-VAE-v1.3",
    z_channels=16,
    micro_batch_size=1,
    micro_batch_size_2d=4,
    micro_frame_size=17,
    use_tiled_conv3d=True,
    tile_size=4,
    normalization="video",
    temporal_overlap=True,
    force_huggingface=True,
)
text_encoder = dict(
    type="t5",
    from_pretrained="ckpts/t5-v1_1-xxl",
    model_max_length=300,
)
scheduler = dict(
    type="rflow",
    use_timestep_transform=True,
    num_sampling_steps=30,
    cfg_scale=7.5,
    use_oscillation_guidance=True,
    use_flaw_fix=True,
    # transform_scale=2.0,
)

nsdiff = dict(
    enabled=False,
    detector="latent",
    strength=0.15,
    start_ratio=0.25,
    end_ratio=1.0,
    update_interval=4,
    temporal_kernel=5,
    rgb_decode_interval=4,
    rgb_max_size=96,
    rgb_edge_weight=0.5,
    motion_threshold=0.25,
    fluid_threshold=0.75,
    rigid_weight=1.0,
    fluid_weight=1.0,
    viscosity=0.05,
    pressure_weight=0.01,
    advection_weight=0.5,
    max_delta_ratio=0.15,
    pcli=False,
    pcli_hidden_size=128,
    pcli_num_heads=4,
    pcli_token_t=4,
    pcli_token_h=8,
    pcli_token_w=8,
    pcli_text_dim=0,
    pcli_scale=0.05,
    pcli_init_scale=0.0,
    pcli_ckpt="",
    pcli_debug=False,
)
