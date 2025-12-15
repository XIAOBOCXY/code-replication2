import os
import cv2
import numpy as np
import torch
import lpips
import json
from tqdm import tqdm
from glob import glob
from facenet_pytorch import InceptionResnetV1
from scipy.spatial.distance import cosine
from PIL import Image
from torchvision import transforms

# =====================
# 1. 配置路径（请修改）
# =====================
# 项目根目录，请确保这是你的项目绝对路径
PROJECT_ROOT = "E:\cxy\code_reproduction\AvatarArtist\AvatarArtist"

# 生成的视频帧文件夹/FV拟合参数 的父目录
GEN_OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "data_process/demo_data/outputvideosprocess")

# 驱动视频参数输出/驱动帧 的父目录
DRIVE_DATA_ROOT = os.path.join(PROJECT_ROOT, "data_process/demo_data")

# 目标图片 的父目录
TARGET_IMG_ROOT = os.path.join(DRIVE_DATA_ROOT, "my_imgs")


# --- ！！！通用批量处理配置：重点修改下面两个变量 ！！！ ---

# 1. 生成文件夹名前缀：用于推导生成的文件夹名
GEN_PREFIX = "data_process_out_20251117_"

# 2. 实验配置列表：(Target_Image_Name, Drive_Video_Folder_Name)
EXPERIMENT_CONFIGS = [
    # 示例 1: 单个驱动视频 + 多个图片 (Scenario A)
    ("My_FFHQ_Img_1", "data_process_out_20251116_My_HDTF_video_1"),
    ("My_FFHQ_Img_2", "data_process_out_20251116_My_HDTF_video_1"),
    
    # 示例 2: 单个图片 + 多个驱动视频 (Scenario B)
    ("My_FFHQ_Img_1", "data_process_out_20251116_My_HDTF_video_2"),
    ("My_FFHQ_Img_1", "data_process_out_20251116_My_HDTF_video_3"), # 假设你有 video 3
]
# -------------------------------------------------------------

def get_gen_folder_name(target_name, drive_folder_name):
    # 当前假设：生成文件夹名只依赖于 Target ID。
    return f"{GEN_PREFIX}{target_name}_out"

# =====================
# 2. 初始化模型
# =====================
device = "cuda" if torch.cuda.is_available() else "cpu"

# LPIPS
lpips_model = lpips.LPIPS(net='alex').to(device)

# FaceNet (ID/CSIM)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# === 修改点 1: Normalize 参数改为 3 通道 ===
transform_id = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def load_image_tensor(path, size=256, is_id=False):
    img = Image.open(path).convert("RGB")
    if is_id:
        return transform_id(img).unsqueeze(0).to(device)
    else:
        img = img.resize((size, size))
        img = np.array(img).astype(np.float32)/255.0
        img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device)
        return img

# =====================
# 3. LPIPS 计算 (保持不变)
# =====================
def compute_lpips(gen_frames, drv_frames):
    values = []
    valid_pairs = []
    for g, d in zip(gen_frames, drv_frames):
        try:
            Image.open(g).close()
            Image.open(d).close()
            valid_pairs.append((g, d))
        except Exception:
            pass
            
    for g, d in tqdm(valid_pairs, total=len(valid_pairs), desc="LPIPS"):
        g_t = load_image_tensor(g) * 2 - 1
        d_t = load_image_tensor(d) * 2 - 1
        values.append(lpips_model(g_t, d_t).item())
        
    return float(np.mean(values)) if values else 0.0

# =====================
# 4. ID / CSIM 计算 (保持不变)
# =====================
def compute_id(gen_frames, target_img_path):
    if not os.path.exists(target_img_path):
        return "N/A"
        
    target_tensor = load_image_tensor(target_img_path, is_id=True)
    with torch.no_grad():
        target_emb = facenet(target_tensor).cpu().numpy()[0]
        
    values = []
    for g in tqdm(gen_frames, desc=f"ID/CSIM vs {os.path.basename(target_img_path)}"):
        try:
            gen_tensor = load_image_tensor(g, is_id=True)
            with torch.no_grad():
                gen_emb = facenet(gen_tensor).cpu().numpy()[0]
            sim = 1 - cosine(gen_emb.flatten(), target_emb.flatten())
            values.append(sim)
        except Exception:
            pass 
            
    return float(np.mean(values)) if values else 0.0

# =====================
# 5. 加载参数 (保持不变)
# =====================
def load_drive_params(data_folder):
    drv_coeffs = sorted(glob(os.path.join(data_folder, "coeffs/*.npy")))
    drv_motion = sorted(glob(os.path.join(data_folder, "motions/*.npy")))
    drv_landmk = sorted(glob(os.path.join(data_folder, "align_3d_landmark/*.npy")))
    return drv_coeffs, drv_motion, drv_landmk

def load_gen_params(GEN_FV_FOLDER):
    gen_coeffs = sorted(glob(os.path.join(GEN_FV_FOLDER, "coeffs/*.npy")))
    gen_motion = sorted(glob(os.path.join(GEN_FV_FOLDER, "motions/*.npy")))
    gen_landmk = sorted(glob(os.path.join(GEN_FV_FOLDER, "align_3d_landmark/*.npy")))
    return gen_coeffs, gen_motion, gen_landmk

# =====================
# 6. AED / APD / AKD 计算
# =====================
def compute_param_metric(gen_list, drv_list, name):
    values = []
    min_len = min(len(gen_list), len(drv_list))
    gen_list, drv_list = gen_list[:min_len], drv_list[:min_len]
    
    for g_path, d_path in tqdm(zip(gen_list, drv_list), total=len(gen_list), desc=name):
        try:
            ga = np.load(g_path)
            da = np.load(d_path)
            
            min_dim = min(ga.shape[0], da.shape[0])
            ga, da = ga[:min_dim], da[:min_dim]
            
            # === 修改点 2: 调整 APD/AED 的计算逻辑 (使用 L1 范数) ===
            if name in ["AED","APD"]:
                metric = np.mean(np.abs(ga - da)) # L1 范数
            elif name=="AKD":
                metric = np.mean(np.linalg.norm(ga - da, axis=-1)) # L2 范数
            else:
                metric = np.mean(np.abs(ga - da))
            values.append(metric)
        except Exception:
            pass
            
    return float(np.mean(values)) if values else 0.0

# =====================
# 7. 主流程 (封装和循环)
# =====================

def run_evaluation_for_pair(target_name, drive_folder_name, all_results):
    """评估单个 (Target_ID, Drive_ID) 实验对"""
    
    # 1. 路径推导
    GEN_FOLDER_NAME = get_gen_folder_name(target_name, drive_folder_name)
    
    GEN_FRAMES_FOLDER = os.path.join(GEN_OUTPUT_ROOT, GEN_FOLDER_NAME)
    DRIVE_DATA_FOLDER = os.path.join(DRIVE_DATA_ROOT, drive_folder_name)
    GEN_FV_FOLDER = GEN_FRAMES_FOLDER 
    
    print(f"\n--- 🚀 评估: ID: {target_name}, 驱动: {drive_folder_name} (生成目录: {GEN_FOLDER_NAME}) ---")
    
    if not os.path.exists(GEN_FRAMES_FOLDER):
        print(f"❌ 错误: 生成结果文件夹未找到: {GEN_FRAMES_FOLDER}. 跳过.")
        return

    # 2. 查找目标图片路径 (用于 ID/CSIM)
    TARGET_IMG_PATH = None
    for ext in ['.png', '.jpg', '.jpeg']:
        temp_path = os.path.join(TARGET_IMG_ROOT, f"{target_name}{ext}")
        if os.path.exists(temp_path):
            TARGET_IMG_PATH = temp_path
            break
            
    # 3. 读取生成帧
    gen_frames = sorted(glob(os.path.join(GEN_FRAMES_FOLDER, "*.png")) + glob(os.path.join(GEN_FRAMES_FOLDER, "*.jpg")))
    
    # 4. 驱动帧（用于 LPIPS）
    drv_frames_dir = os.path.join(DRIVE_DATA_ROOT, drive_folder_name, "frames")
    if not os.path.exists(drv_frames_dir):
        drv_frames_dir = os.path.join(DRIVE_DATA_ROOT, drive_folder_name, "raw_frames")
        
    drv_frames = sorted(glob(os.path.join(drv_frames_dir,"*.png")) + glob(os.path.join(drv_frames_dir,"*.jpg")))
    
    lpips_score = "N/A"
    id_score = "N/A"
    min_len = len(gen_frames)
    
    # LPIPS 计算
    if len(drv_frames) > 0:
        min_len = min(len(gen_frames), len(drv_frames))
        gen_frames_for_lpips = gen_frames[:min_len]
        drv_frames_for_lpips = drv_frames[:min_len]

        print("\n=== LPIPS ===")
        lpips_score = compute_lpips(gen_frames_for_lpips, drv_frames_for_lpips)
    else:
        print("⚠️ 警告: 驱动帧未找到，LPIPS 跳过.")


    # 5. ID/CSIM
    if TARGET_IMG_PATH:
        print("\n=== ID/CSIM ===")
        id_score = compute_id(gen_frames[:min_len], TARGET_IMG_PATH)
    else:
        print(f"❌ 错误: 目标图片 {target_name} 未找到，ID/CSIM 跳过.")
    
    
    # 6. AED/APD/AKD
    print("\n=== AED/APD/AKD ===")
    aed_score = apd_score = akd_score = "N/A"
    
    if os.path.exists(DRIVE_DATA_FOLDER) and os.path.exists(GEN_FV_FOLDER):
        drv_coeffs, drv_motion, drv_landmk = load_drive_params(DRIVE_DATA_FOLDER)
        gen_coeffs, gen_motion, gen_landmk = load_gen_params(GEN_FV_FOLDER)
        
        param_min_len = min(len(gen_coeffs), len(drv_coeffs), len(gen_motion), len(drv_motion), len(gen_landmk), len(drv_landmk))

        if param_min_len > 0:
            aed_score = compute_param_metric(gen_coeffs[:param_min_len], drv_coeffs[:param_min_len], "AED")
            apd_score = compute_param_metric(gen_motion[:param_min_len], drv_motion[:param_min_len], "APD")
            akd_score = compute_param_metric(gen_landmk[:param_min_len], drv_landmk[:param_min_len], "AKD")
        else:
            aed_score = apd_score = akd_score = "N/A (No Params)"
    else:
         aed_score = apd_score = akd_score = "N/A (Missing Params Folder)"

    # 7. 存储结果
    all_results.append({
        "Target_ID": target_name,
        "Drive_ID": drive_folder_name,
        "LPIPS": f"{lpips_score:.4f}" if isinstance(lpips_score, float) else lpips_score,
        "ID_SIM": f"{id_score:.4f}" if isinstance(id_score, float) else id_score,
        "AED": f"{aed_score:.6f}" if isinstance(aed_score, float) else aed_score,
        "APD": f"{apd_score:.6f}" if isinstance(apd_score, float) else apd_score,
        "AKD": f"{akd_score:.6f}" if isinstance(akd_score, float) else akd_score,
    })


def run_batch_evaluation():
    """主批量处理流程"""
    all_results = []
    
    if not EXPERIMENT_CONFIGS:
        print("错误: EXPERIMENT_CONFIGS 列表为空，请配置要运行的实验对。")
        return

    # 遍历所有实验对
    for target_name, drive_folder_name in EXPERIMENT_CONFIGS:
        run_evaluation_for_pair(target_name, drive_folder_name, all_results)

    # 打印最终表格
    print("\n\n=======================================================")
    print(" 🌟 最终批量评估结果:")
    print("=======================================================")
    
    if not all_results:
        print("没有可显示的结果。")
        return

    # 打印表格
    headers = list(all_results[0].keys())
    col_widths = {h: max(len(h), max(len(str(r[h])) for r in all_results)) + 2 for h in headers}
    
    def print_row(row, separator='|'):
        print(separator + separator.join(f"{str(row[h]):<{col_widths[h]}}" for h in headers) + separator)

    print_row({h: h for h in headers})
    print("|" + "|".join("-" * col_widths[h] for h in headers) + "|")

    for row in all_results:
        print_row(row)

    print("=======================================================")

# =====================
# 8. 主执行块
# =====================
if __name__ == "__main__":
    run_batch_evaluation()