# 指定 task
# 指定 work_type
# 指定 model_name
# 指定一个log文件名
# 然后读取./logs/task/{log文件名}.log
# 总共有n个fold
# 读取n行类似2025-12-11 11:24:32,392 - INFO - {"fold": 1, "labels":[0, 1, 2, 1, 2], "preds": [2, 0, 2, 2, 2], "probs": [[0.008089096285402775, 0.007842371240258217, 0.9840684533119202], [0.9772336483001709, 0.01018129289150238, 0.012584971264004707], [0.9772336483001709, 0.01018129289150238, 0.012584971264004707], [0.9772336483001709, 0.01018129289150238, 0.012584971264004707], [0.9772336483001709, 0.01018129289150238, 0.012584971264004707]]}
# 这样总共就有n行，然后创建一个csv文件，第一列为labels，第二列为preds，第三列probs[0]，第四列probs[1]，第五列probs[2]依次类推，这样就把n折验证结果拼接起来了
import json
import csv
import os

def merge_cv_logs(task, log_name):
    log_path = f"./logs/{task}/{log_name}.log"
    result_dir = os.path.join("results", task)
    os.makedirs(result_dir, exist_ok=True)

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")
    rows = []

    with open(log_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            if not ("labels" in line and "preds" in line and "probs" in line):
                continue

            pos = line.rfind("{")
            if pos == -1:
                continue

            json_str = line[pos:]

            try:
                data = json.loads(json_str)
            except Exception as e:
                print(f"[WARN] Skip invalid JSON at line {line_num}: {e}")
                continue

            labels = data["labels"]
            preds = data["preds"]
            probs = data["probs"]

            for label, pred, prob_vec in zip(labels, preds, probs):
                rows.append([label, pred] + prob_vec)

    prob_dim = len(rows[0]) - 2
    header = ["label", "pred"] + [f"prob_{i}" for i in range(prob_dim)]

    # 输出 CSV
    output_path = f"./results/{task}/{log_name}.csv"
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"CSV saved to: {output_path}")


if __name__ == "__main__":
    merge_cv_logs(
        # "NCvsProdromalvsPD" "NCvsProdromal" "NCvsPD" "ProdromalvsPD"
        # "CNvsEMCIvsLMCI" "CNvsEMCI" "CNvsLMCI" "EMCIvsLMCI"
        task="NCvsProdromalvsPD",
        log_name="3D_ResNet34_20260108_031030_70.90"   # 不含后缀
    )
