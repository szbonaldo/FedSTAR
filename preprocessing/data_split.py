import random


def split_txt_file(file_path, n, output_prefix="part"):
    # 读取所有行
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 打乱顺序
    random.shuffle(lines)

    # 均匀切分
    size = len(lines) // n
    remainder = len(lines) % n

    parts = []
    start = 0
    for i in range(n):
        # 分配多余的 remainder 行到前 remainder 份
        end = start + size + (1 if i < remainder else 0)
        part_lines = lines[start:end]
        parts.append(part_lines)

        # 保存到文件
        out_file = f"/data/BRATS2023_Training_none_npy/{output_prefix}_{i + 1}_num8.txt"
        with open(out_file, "w", encoding="utf-8") as f_out:
            f_out.writelines(part_lines)
        print(f"Saved {len(part_lines)} lines to {out_file}")

        start = end

    return parts


# 示例用法
if __name__ == "__main__":
    split_txt_file("/data/BRATS2023_Training_none_npy/train.txt", n=8, output_prefix="Client")
