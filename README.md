
## Install
```bash
conda create -n nsdiff python=3.10
conda activate nsdiff


pip install -v . 
pip install -r requirements.txt
pip install git+https://github.com/hpcaitech/TensorNVMe.git
pip install git+https://github.com/hpcaitech/ColossalAI.git
pip install git+https://github.com/openai/CLIP.git

```

(Optional, recommended for fast speed, especially for training) To enable `layernorm_kernel` and `flash_attn`, you need to install `apex` and `flash-attn` with the following commands.

```bash
# install flash attention
# set enable_flash_attn=False in config to disable flash attention
pip install packaging ninja
pip install flash-attn --no-build-isolation

# install apex
# set enable_layernorm_kernel=False in config to disable apex
pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext" git+https://github.com/NVIDIA/apex.git
```



## Pre-trained Model Weights

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download hpcai-tech/OpenSora-STDiT-v4-360p --local-dir ./ckpts/OpenSora-STDiT-v4-360p
huggingface-cli download hpcai-tech/OpenSora-VAE-v1.3 --local-dir ./ckpts/OpenSora-VAE-v1.3
huggingface-cli download google/t5-v1_1-xxl --local-dir ./ckpts/t5-v1_1-xxl
```


## Train

```bash
# stage 1: train text-conditioned PCLI adapter with frozen OpenSora/T5 modules
CUDA_VISIBLE_DEVICES=1 python scripts/train_pcli.py configs/opensora-v1-3/inference/t2v.py \
  --outputs outputs/nsdiff_pcli --save-name pcli.pt \
  --max-steps 1000 --batch-size 1 --lr 1e-4 \
  --prompt-path physvideobench.txt \
  --latent-size 15 45 80 --latent-channels 16 \
  --detector latent --pcli-hidden-size 128 --pcli-num-heads 4


# stage 2: PPO train text-conditioned PCLI with lightweight MLP policy/value modules
CUDA_VISIBLE_DEVICES=1 python scripts/train_pcli_ppo.py configs/opensora-v1-3/inference/t2v.py \
  --outputs outputs/nsdiff_pcli_ppo --save-name pcli_ppo.pt \
  --max-updates 1000 --rollout-steps 8 --ppo-epochs 4 --batch-size 1 \
  --prompt-path physvideobench.txt \
  --latent-size 15 45 80 --latent-channels 16 \
  --detector latent --pcli-hidden-size 128 --pcli-num-heads 4 \
  --sigma-p 0.1 --clip-eps 0.2 --gae-lambda 0.95

```


## Inference


```bash
# single prompt
CUDA_VISIBLE_DEVICES=1 python scripts/inference.py configs/opensora-v1-3/inference/t2v.py \
  --num-frames 49 --resolution 360p --aspect-ratio 9:16 --save-dir samples/nsdiff_pcli_ppo/ \
  --prompt "clear water pours from a tilted cup into a bowl in bright daylight, producing coherent flow, ripples, and continuous volume." \
  --nsdiff true --nsdiff-detector hybrid --nsdiff-pcli true \
  --nsdiff-pcli-ckpt outputs/nsdiff_pcli_ppo/pcli_ppo.pt

# physvideobench
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 scripts/inference.py configs/opensora-v1-3/inference/t2v.py \
  --num-frames 49 --resolution 360p --aspect-ratio 9:16 --save-dir samples/physvideo \
  --prompt-path physvideobench.txt --prompt-shard-strategy contiguous



```


## Evaluation

```bash
# PhysVideoBench-style physical metrics and self-contained VideoJAM/VBench proxy scores.
python metrics.py --text physvideobench.txt --video_dir samples/physvideo --metrics dJ L_div vbench_appearance vbench_motion


```
