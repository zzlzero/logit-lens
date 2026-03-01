import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.font_manager as fm
import os
import urllib.request

# ==========================================
# 0. 字体与环境配置
# ==========================================
base_dir = "/data/zzl/logit-lens"
font_path = os.path.join(base_dir, "SimHei.ttf")

if not os.path.exists(base_dir):
    os.makedirs(base_dir)

# Download SimHei font if it doesn't exist
if not os.path.exists(font_path):
    print("Downloading SimHei font...")
    urllib.request.urlretrieve("https://github.com/StellarCN/scp_zh/raw/master/fonts/SimHei.ttf", font_path)

fm.fontManager.addfont(font_path)
my_font = fm.FontProperties(fname=font_path)

plt.rcParams['font.family'] = my_font.get_name()
plt.rcParams['axes.unicode_minus'] = False 

# ==========================================
# 1. 模型加载与配置 (原生 Hugging Face)
# ==========================================
size = "7b" # 你可以随意修改为 13b 或 34b
local_model_path = f"/data/zzl/model/CodeLlama-{size}-hf"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"正在从 {local_model_path} 加载模型...")

try:
    # 推荐使用 device_map="auto" 来自动分配多卡显存，特别是 34B
    hf_model = AutoModelForCausalLM.from_pretrained(
        local_model_path, 
        torch_dtype=torch.bfloat16,
        device_map="auto" 
    )
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
except OSError:
    print(f"错误: 找不到路径 {local_model_path}。请检查路径。")
    exit()

hf_model.eval()
print("模型加载完成。")

# ==========================================
# 2. 定义 Prompt
# ==========================================
prompt = '''def remove_Occ(s, ch): 
    """
    Write a python function to remove first and last occurrence of a given character from the string.
    assert remove_Occ("hello","l") == "heo"
    """
    # Your code here
'''

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(hf_model.device)
n_prompt_tokens = input_ids.shape[1]
print(f"Prompt token length: {n_prompt_tokens}")

# ==========================================
# 3. 第一步：生成文本 (Greedy Decoding)
# ==========================================
print("\n" + "="*50)
print("步骤 1: 模型生成 (Greedy Decoding)")
print("="*50)

with torch.no_grad():
    outputs = hf_model.generate(
        input_ids, 
        max_new_tokens=300, 
        do_sample=False, # Temperature=0 等效于 do_sample=False
        pad_token_id=tokenizer.eos_token_id
    )

# 提取生成的完整 token 序列
full_output_ids = outputs[0]
output_str = tokenizer.decode(full_output_ids, skip_special_tokens=True)

print("\n--- 生成结果 (仅显示生成部分) ---")
print(tokenizer.decode(full_output_ids[n_prompt_tokens:], skip_special_tokens=True))

# ==========================================
# 4. 第二步：原生 PyTorch Hooks Logit Lens 分析
# ==========================================
print("\n" + "="*50)
print("步骤 2: 原生 Logit Lens 分析 (挂载 Hooks)")
print("="*50)

# 解析 Token 字符串，用于可视化和逻辑判断
str_tokens = [tokenizer.decode([tok_id]) for tok_id in full_output_ids]

# 预计算每个 Token 对应的代码行号
token_line_nums = []
current_line = 1
for t in str_tokens:
    token_line_nums.append(current_line)
    if '\n' in t:
        current_line += 1

eos_token_id = tokenizer.eos_token_id

# 筛选逻辑：Prompt 之后，当前或下个Token为换行符
target_indices = []
start_index = max(0, n_prompt_tokens - 1)

for i in range(start_index, len(str_tokens)):
    if token_line_nums[i] > 19:
        break

    is_curr_newline = '\n' in str_tokens[i]
    is_next_newline = (i + 1 < len(str_tokens)) and ('\n' in str_tokens[i+1])
    
    if is_curr_newline or is_next_newline:
        target_indices.append(i)

print(f"在生成内容中找到了 {len(target_indices)} 个目标位置 (截至于第 19 行)。")

# --- 挂载 Hooks 提取残差流 ---
cache_hidden_states = {}

def get_hook(layer_idx):
    def hook(module, inputs, outputs):
        # outputs[0] 形状: (batch_size, seq_len, hidden_size)
        # 将张量转移到 CPU，防止 34B 规模下把显存撑爆
        cache_hidden_states[layer_idx] = outputs[0].detach().cpu()
    return hook

handles = []
# LLaMA 架构的标准层访问方式
for i, layer in enumerate(hf_model.model.layers):
    handles.append(layer.register_forward_hook(get_hook(i)))

print("正在通过模型进行前向传播以捕获隐藏状态...")
with torch.no_grad():
    # 只需要跑一次完整前向传播，触发所有 hook
    hf_model(full_output_ids.unsqueeze(0))

# 卸载 Hooks
for h in handles:
    h.remove()

# --- 计算 Logit Lens ---
n_layers = len(hf_model.model.layers)
layer_predictions = [] 
layer_probs = []
layer_eos_probs = [] 

# [修复点 1] 稳健地处理 EOS Token ID（兼容新版 transformers 返回列表的情况）
eos_token_id = tokenizer.eos_token_id
if isinstance(eos_token_id, list):
    # 如果有多个 EOS Token (例如 Llama 3 风格)，取第一个，或者你可以通过循环求和概率
    eos_token_ids = eos_token_id
elif eos_token_id is not None:
    eos_token_ids = [eos_token_id]
else:
    eos_token_ids = [2] # 默认回退到 CodeLlama 标准的 EOS ID

def clean_token(t):
    if not isinstance(t, str):
        return str(t)
    return (t.replace('\n', '⏎')
             .replace('\t', '→')
             .replace(' ', '·')       
             .replace('\u00a0', '·')  
             .replace(' ', '·') 
             .replace('\r', '↵'))     

print("正在计算每一层的 Unembedding 概率...")

final_norm = hf_model.model.norm
lm_head = hf_model.lm_head

for layer_idx in range(n_layers):
    row_preds = []
    row_probs = []
    row_eos = [] 
    
    # [修复点 2] 提取缓存状态时，显式保持 (1, seq_len, hidden_size) 3D 形状过 Norm
    # cache_hidden_states 存储的本身是 3D，不要在这里取 [0]，以防触发底层库的切片 Bug
    hidden_state_3d = cache_hidden_states[layer_idx].to(hf_model.device)
    
    with torch.no_grad():
        # 过 LayerNorm 和 LM Head，保持三维计算
        normed_state_3d = final_norm(hidden_state_3d)
        logits_3d = lm_head(normed_state_3d)
        
        # 将结果展平回 (seq_len, vocab_size) 用于提取 Token 概率
        logits = logits_3d.squeeze(0) 
        probs = torch.softmax(logits, dim=-1)
        
    for pos in target_indices:
        # 防御性判断：防止 target_indices 越界
        if pos >= probs.size(0):
            continue
            
        token_probs = probs[pos]
        
        # --- Top-1 预测 ---
        max_prob, max_id = token_probs.max(dim=-1)
        predicted_token = tokenizer.decode([max_id.item()])
        display_token = clean_token(predicted_token)
        
        if len(display_token) > 8:
            display_token = display_token[:7] + "…"
            
        row_preds.append(display_token)
        row_probs.append(max_prob.item())
        
        # --- EOS 概率 ---
        # 支持处理单个或多个 EOS token 的概率求和
        eos_prob = sum(token_probs[e_id].item() for e_id in eos_token_ids if e_id < token_probs.size(-1))
        row_eos.append(eos_prob)
        
    layer_predictions.append(row_preds)
    layer_probs.append(row_probs)
    layer_eos_probs.append(row_eos)
    
    del hidden_state_3d, logits_3d, logits, probs
    torch.cuda.empty_cache()
    
# 准备标签 (含行号)
top_labels = []     
bottom_labels = []  

for pos in target_indices:
    t_in = str_tokens[pos]
    line_num = token_line_nums[pos]
    
    label_in = f"L{line_num}: {clean_token(t_in)}"
    top_labels.append(label_in)
    
    if pos + 1 < len(str_tokens):
        t_out = str_tokens[pos+1]
        bottom_labels.append(clean_token(t_out))
    else:
        bottom_labels.append("EOS")

# ==========================================
# 5. 第三步：生成可视化图表
# ==========================================
print("\n" + "="*50)
print("步骤 3: 使用 Seaborn 生成两张独立热力图")
print("="*50)

model_label = f"CodeLlama-{size}"

column_labels = [f"Pos {i}" for i in range(len(target_indices))]
row_labels = [f"第 {i} 层" for i in range(n_layers)] 

df_probs = pd.DataFrame(layer_probs, index=row_labels, columns=column_labels)
df_tokens = pd.DataFrame(layer_predictions, index=row_labels, columns=column_labels)
df_eos = pd.DataFrame(layer_eos_probs, index=row_labels, columns=column_labels)

fig_width = max(12, len(target_indices) * 0.8)
fig_height = max(12, n_layers * 0.6)

# --- 图 1: Top-1 Prediction ---
output_filename1 = f"logit_lens_top1_{model_label}.png"
print(f"正在生成 {output_filename1} ...")

plt.figure(figsize=(fig_width, fig_height))
ax1 = sns.heatmap(
    df_probs,
    annot=df_tokens,
    fmt='', 
    cmap='Blues',
    xticklabels=bottom_labels,
    yticklabels=row_labels,
    linewidths=0.5,
    linecolor='lightgray',
    cbar=False, 
    annot_kws={"size": 8, "family": "monospace"}
)

cbar1 = plt.colorbar(ax1.collections[0], ax=ax1, location='top', shrink=0.7, pad=0.12)
cbar1.set_label('Top-1 置信度 (概率)', labelpad=10, fontsize=10)

ax1.set_title(f"Top-1 Logit Lens 预测 ({model_label})", fontsize=16, pad=60)
ax1.set_ylabel("Transformer 层", fontsize=12)
ax1.set_xlabel("实际输出 Token (Ground Truth)", fontsize=12, fontweight='bold')

plt.xticks(rotation=45, fontfamily='DejaVu Sans')
plt.yticks(rotation=0)

ax_top = ax1.twiny()
ax_top.set_xlim(ax1.get_xlim())
ax_top.set_xticks(ax1.get_xticks())
ax_top.set_xticklabels(top_labels, fontsize=10, rotation=45, color='darkred', fontfamily='DejaVu Sans')
ax_top.set_xlabel("行号与输入 Token (当前位置)", fontsize=12, labelpad=10, color='darkred')

plt.tight_layout()
plt.savefig(output_filename1, dpi=150)
print(f"已保存: {output_filename1}")
plt.show()

# --- 图 2: EOS Probability ---
output_filename2 = f"logit_lens_eos_{model_label}.png"
print(f"正在生成 {output_filename2} ...")

plt.figure(figsize=(fig_width, fig_height))
ax2 = sns.heatmap(
    df_eos,
    annot=True,      
    fmt='.2f',       
    cmap='Reds',    
    xticklabels=bottom_labels,
    yticklabels=row_labels,
    linewidths=0.5,
    linecolor='lightgray',
    cbar=False, 
    annot_kws={"size": 7, "family": "monospace"}
)

cbar2 = plt.colorbar(ax2.collections[0], ax=ax2, location='top', shrink=0.7, pad=0.12)
cbar2.set_label('EOS 概率', labelpad=10, fontsize=10)

ax2.set_title(f"EOS Token 概率 ({model_label})", fontsize=16, pad=60)
ax2.set_xlabel("实际输出 Token (下一位置)", fontsize=12, fontweight='bold')
ax2.set_ylabel("Transformer 层", fontsize=12)

plt.xticks(rotation=45, fontfamily='DejaVu Sans')
plt.yticks(rotation=0)

ax_top2 = ax2.twiny()
ax_top2.set_xlim(ax2.get_xlim())
ax_top2.set_xticks(ax2.get_xticks())
ax_top2.set_xticklabels(top_labels, fontsize=10, rotation=45, color='darkred', fontfamily='DejaVu Sans')
ax_top2.set_xlabel("行号与输入 Token (当前位置)", fontsize=12, labelpad=10, color='darkred')

plt.tight_layout()
plt.savefig(output_filename2, dpi=150)
print(f"已保存: {output_filename2}")
plt.show()