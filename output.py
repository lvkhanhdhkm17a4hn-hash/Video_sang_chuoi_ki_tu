import os


class OutputWriter:

    @staticmethod
    def save(lines, path="output/result.txt"):
        folder = os.path.dirname(path)

        if folder:
            os.makedirs(folder, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")

        print(f"Đã lưu {len(lines)} dòng vào {path}")