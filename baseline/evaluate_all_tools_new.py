import pandas as pd
from pathlib import Path

# =========================
# 路径（按你实际改）
# =========================
BASELINE_DIR = Path("/root/mp4_frag_recovery/baseline_outputs")
PROPOSED_DIR = Path("/root/mp4_frag_recovery/output")

FOREMOST_CSV = BASELINE_DIR / "foremost_global_summary.csv"
PHOTOREC_CSV = BASELINE_DIR / "photorec_global_summary.csv"

OUT_CSV = BASELINE_DIR / "final_all_tools_eval.csv"

# =========================
# 1️⃣ 读取 baseline
# =========================
foremost = pd.read_csv(FOREMOST_CSV)
photorec = pd.read_csv(PHOTOREC_CSV)

# 标准化字段
foremost["tool"] = "foremost"
photorec["tool"] = "photorec"

baseline_df = pd.concat([foremost, photorec], ignore_index=True)

# 提取 Level（mode_A → A）
baseline_df["Level"] = baseline_df["mode"].str.replace("mode_", "", regex=False)

baseline_df = baseline_df[[
    "sample", "mode", "Level", "tool", "runtime_s"
]]

baseline_df = baseline_df.rename(columns={
    "runtime_s": "recovery_time_s"
})

# =========================
# 2️⃣ 读取 Proposed（重点）
# =========================
proposed_rows = []

for csv_file in PROPOSED_DIR.glob("test_sample*.csv"):
    df = pd.read_csv(csv_file)

    # 标准化字段
    df["tool"] = "proposed"

    # 统一列名
    df = df.rename(columns={
        "Mode": "Level"
    })

    df["mode"] = "mode_" + df["Level"].astype(str)

    # 加 sample 名（从文件名推断）
    sample_name = csv_file.stem.replace("test_", "video_")
    df["sample"] = sample_name

    df = df[[
        "sample", "mode", "Level", "tool", "Recovery_Time_s"
    ]]

    df = df.rename(columns={
        "Recovery_Time_s": "recovery_time_s"
    })

    proposed_rows.append(df)

proposed_df = pd.concat(proposed_rows, ignore_index=True)

# =========================
# 3️⃣ 合并
# =========================
final_df = pd.concat([proposed_df, baseline_df], ignore_index=True)

# 排序（论文更好看）
final_df = final_df.sort_values(by=["sample", "mode", "tool"])

# =========================
# 4️⃣ 输出
# =========================
final_df.to_csv(OUT_CSV, index=False)

print("✅ Final merged CSV saved to:", OUT_CSV)
print(final_df.head())
