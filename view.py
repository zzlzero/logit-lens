import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer
import gc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
import urllib.request

base_dir = "/data/zzl/logit-lens"
font_path = os.path.join(base_dir, "SimHei.ttf")

# Download SimHei font if it doesn't exist
if not os.path.exists(font_path):
    print("Downloading SimHei font...")
    urllib.request.urlretrieve("https://github.com/StellarCN/scp_zh/raw/master/fonts/SimHei.ttf", font_path)

# 将下载的字体添加到 matplotlib 的字体系统中
fm.fontManager.addfont(font_path)

# Set the downloaded font
my_font = fm.FontProperties(fname=font_path)

# 全局应用 my_font，保证所有的 Seaborn 及 matplotlib 组件自动使用此中文字体
plt.rcParams['font.family'] = my_font.get_name()
plt.rcParams['axes.unicode_minus'] = False # For displaying minus signs correctly





# 设置 matplotlib 支持中文显示和正常显示负号
# plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Microsoft YaHei', 'sans-serif']
# plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 模型加载与配置
# ==========================================
size = "34b"
# [注意] 请确保此路径是你本地的真实路径
local_model_path = f"/data/zzl/model/CodeLlama-{size}-hf"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"正在从 {local_model_path} 加载模型...")

# 将 HF 模型加载到 CPU 内存中，防止 OOM
try:
    hf_model = AutoModelForCausalLM.from_pretrained(
        local_model_path, 
        torch_dtype=torch.bfloat16,
        # device_map="auto" # 注释掉以避免重复占用显存
    )
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
except OSError:
    print(f"错误: 找不到路径 {local_model_path}。请修改代码中的模型路径。")
    exit()

print("正在将模型注入 HookedTransformer 并移动到 GPU...")

# 解决官方不支持名称的问题：
# 使用白名单中存在的架构代理名称 (proxy_name)，真实权重和维度由传入的 hf_model 决定。
proxy_name = f"meta-llama/Llama-2-{size}-hf"

model = HookedTransformer.from_pretrained(
    proxy_name,            # 替换原先的 f"codellama/codellama-{size}-hf"    
    hf_model=hf_model,    
    tokenizer=tokenizer,  
    device=device,
    dtype=torch.bfloat16
)

del hf_model
gc.collect()
torch.cuda.empty_cache()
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

# 计算 Prompt 的 Token 长度，用于后续截取
prompt_tokens = model.to_tokens(prompt)
n_prompt_tokens = prompt_tokens.shape[1]
print(f"Prompt token length: {n_prompt_tokens}")

# ==========================================
# 3. 第一步：生成文本 (Greedy Decoding)
# ==========================================
print("\n" + "="*50)
print("步骤 1: 模型生成 (Greedy Decoding)")
print("="*50)

output_str = model.generate(
    prompt, 
    max_new_tokens=300, 
    temperature=0,      
    top_k=None,         
    top_p=None,         
    verbose=False       
)

print("\n--- 生成结果 (仅显示生成部分) ---")
print(output_str[len(prompt):])

# ==========================================
# 4. 第二步：全序列 Logit Lens 分析
# ==========================================
print("\n" + "="*50)
print("步骤 2: Logit Lens 分析 (含 EOS 概率与行号)")
print("="*50)

# 运行模型获取缓存
logits, cache = model.run_with_cache(output_str, remove_batch_dim=True)
str_tokens = model.to_str_tokens(output_str)

# 预计算每个 Token 对应的代码行号
token_line_nums = []
current_line = 1
for t in str_tokens:
    token_line_nums.append(current_line)
    if '\n' in t:
        current_line += 1

# 获取 EOS Token ID
eos_token_id = tokenizer.eos_token_id
print(f"EOS Token ID: {eos_token_id}")

# 筛选逻辑：Prompt 之后，当前或下个Token为换行符
target_indices = []
start_index = max(0, n_prompt_tokens - 1)

for i in range(start_index, len(str_tokens)):
    # [修改] 增加行号限制：如果行号超过 19，停止分析
    if token_line_nums[i] > 19:
        break

    is_curr_newline = '\n' in str_tokens[i]
    is_next_newline = (i + 1 < len(str_tokens)) and ('\n' in str_tokens[i+1])
    
    if is_curr_newline or is_next_newline:
        target_indices.append(i)

print(f"在生成内容中找到了 {len(target_indices)} 个目标位置 (截至于第 19 行)。")

n_layers = model.cfg.n_layers
layer_predictions = [] 
layer_probs = []
layer_eos_probs = [] 

# 辅助函数：清理Token字符串
def clean_token(t):
    if not isinstance(t, str):
        return str(t)
    return (t.replace('\n', '⏎')
             .replace('\t', '→')
             .replace(' ', '·')       
             .replace('\u00a0', '·')  
             .replace('\u2581', '·')  
             .replace('\r', '↵'))     

print("正在提取每层的 Logit Lens 预测...")

for layer in range(n_layers):
    row_preds = []
    row_probs = []
    row_eos = [] 
    
    for pos in target_indices:
        # 1. 提取残差流并 Unembed
        resid_post = cache[f"blocks.{layer}.hook_resid_post"][pos]
        layer_logits = model.unembed(resid_post)
        
        # 2. 获取概率分布
        probs = layer_logits.softmax(dim=-1)
        
        # --- Top-1 预测 ---
        max_prob, max_id = probs.max(dim=-1)
        predicted_token = model.to_string(max_id.item())
        display_token = clean_token(predicted_token)
        
        if len(display_token) > 8:
            display_token = display_token[:7] + "…"
            
        row_preds.append(display_token)
        row_probs.append(max_prob.item())
        
        # --- EOS 概率 ---
        eos_prob = probs[eos_token_id].item()
        row_eos.append(eos_prob)
        
    layer_predictions.append(row_preds)
    layer_probs.append(row_probs)
    layer_eos_probs.append(row_eos)

# 准备标签 (含行号)
top_labels = []     
bottom_labels = []  

for pos in target_indices:
    t_in = str_tokens[pos]
    line_num = token_line_nums[pos]
    
    # 顶部标签增加行号前缀，如 "L12: ⏎"
    label_in = f"L{line_num}: {clean_token(t_in)}"
    top_labels.append(label_in)
    
    if pos + 1 < len(str_tokens):
        t_out = str_tokens[pos+1]
        bottom_labels.append(clean_token(t_out))
    else:
        bottom_labels.append("EOS")

# ==========================================
# 5. 第三步：生成可视化图表 (拆分为两张图)
# ==========================================
print("\n" + "="*50)
print("步骤 3: 使用 Seaborn 生成两张独立热力图 (图例在上方)")
print("="*50)

# 定义模型标签，用于文件名和标题
model_label = f"CodeLlama-{size}"

column_labels = [f"Pos {i}" for i in range(len(target_indices))]
# 使用 第 x 层 格式
row_labels = [f"第 {i} 层" for i in range(n_layers)] 

# DataFrames
df_probs = pd.DataFrame(layer_probs, index=row_labels, columns=column_labels)
df_tokens = pd.DataFrame(layer_predictions, index=row_labels, columns=column_labels)
df_eos = pd.DataFrame(layer_eos_probs, index=row_labels, columns=column_labels)

# 设置基础大小
# 增加高度系数，从 0.35 改为 0.6，并将最小高度设为 12，使图表垂直方向拉长，更美观
fig_width = max(12, len(target_indices) * 0.8)
fig_height = max(12, n_layers * 0.6)

# --- 图 1: Top-1 Prediction ---
# 文件名包含模型名称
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
    cbar=False, # 关闭默认图例，手动添加
    annot_kws={"size": 8, "family": "monospace"}
)

# 手动添加图例到上方
# pad=0.12 是为了给 Top X-Axis (Input Token) 留出空间
# 调整 shrink 参数，让图例稍微宽一点点
cbar1 = plt.colorbar(ax1.collections[0], ax=ax1, location='top', shrink=0.7, pad=0.12)
cbar1.set_label('Top-1 置信度 (概率)', labelpad=10, fontsize=10)

# 设置轴标签
# 标题包含模型名称
ax1.set_title(f"Top-1 Logit Lens 预测 ({model_label})", fontsize=16, pad=60) # pad加大，避开colorabr
ax1.set_ylabel("Transformer 层", fontsize=12)
ax1.set_xlabel("实际输出 Token (Ground Truth)", fontsize=12, fontweight='bold')

# 独立设置英文兼容字体 fontfamily='DejaVu Sans'
plt.xticks(rotation=45, fontfamily='DejaVu Sans')

# Y轴标签水平放置
plt.yticks(rotation=0)

# 添加 Top X-Axis
ax_top = ax1.twiny()
ax_top.set_xlim(ax1.get_xlim())
ax_top.set_xticks(ax1.get_xticks())
# 独立设置英文兼容字体 fontfamily='DejaVu Sans' 
ax_top.set_xticklabels(top_labels, fontsize=10, rotation=45, color='darkred', fontfamily='DejaVu Sans')
ax_top.set_xlabel("行号与输入 Token (当前位置)", fontsize=12, labelpad=10, color='darkred')

plt.tight_layout()
plt.savefig(output_filename1, dpi=150)
print(f"已保存: {output_filename1}")
plt.show()


# --- 图 2: EOS Probability ---
# 文件名包含模型名称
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
    cbar=False, # 关闭默认图例
    annot_kws={"size": 7, "family": "monospace"}
)

# 手动添加图例到上方
# 调整 pad 参数为 0.12，为新增的 Top Axis 留出空间 (与图1保持一致)
cbar2 = plt.colorbar(ax2.collections[0], ax=ax2, location='top', shrink=0.7, pad=0.12)
cbar2.set_label('EOS 概率', labelpad=10, fontsize=10)

# 标题包含模型名称
ax2.set_title(f"EOS Token 概率 ({model_label})", fontsize=16, pad=60)
ax2.set_xlabel("实际输出 Token (下一位置)", fontsize=12, fontweight='bold')
ax2.set_ylabel("Transformer 层", fontsize=12)

# 独立设置英文兼容字体 fontfamily='DejaVu Sans'
plt.xticks(rotation=45, fontfamily='DejaVu Sans')

# Y轴标签水平放置
plt.yticks(rotation=0)

# [新增] 添加 Top X-Axis (Line Number & Input Token) - 与图1保持一致
ax_top2 = ax2.twiny()
ax_top2.set_xlim(ax2.get_xlim())
ax_top2.set_xticks(ax2.get_xticks())
# 独立设置英文兼容字体 fontfamily='DejaVu Sans'
ax_top2.set_xticklabels(top_labels, fontsize=10, rotation=45, color='darkred', fontfamily='DejaVu Sans')
ax_top2.set_xlabel("行号与输入 Token (当前位置)", fontsize=12, labelpad=10, color='darkred')

plt.tight_layout()
plt.savefig(output_filename2, dpi=150)
print(f"已保存: {output_filename2}")
plt.show()