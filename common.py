import os
import random
import time
import numpy as np
import torch




def setup_repro(seed: int = 7):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cuda.matmul.allow_tf32 = True
	# Prefer Flash/SDPA when available.
	if hasattr(torch.backends.cuda, "sdp_kernel"):
	torch.backends.cuda.sdp_kernel.enable_flash(True)
	torch.backends.cuda.sdp_kernel.enable_math(False)
	torch.backends.cuda.sdp_kernel.enable_mem_efficient(True)




def gen_prompt(n_tokens: int) -> str:
	# Synthetic prompt that roughly yields n_tokens after tokenization.
	# We repeat a base sentence; exact token count will vary by tokenizer.
	base = (
	"You are a helpful assistant. Provide concise, accurate information on the topic. "
	"Explain step by step and avoid unnecessary text. "
	)
	repeats = max(1, n_tokens // 16)
	return (base * repeats)[: n_tokens * 5] # generous chars to reach token budget




def cuda_sync():
	if torch.cuda.is_available():
	torch.cuda.synchronize()




def time_block(fn):
	start = time.perf_counter()
	result = fn()
	cuda_sync()
	end = time.perf_counter()
	return result, end - start