import datetime
import json
import os
import re
import time
import urllib.parse
import urllib.request

# 64 chủ đề chia đều 4 nhóm: AI/ML (16), Lập trình & Thuật toán (16), Mạng & Bảo mật (16), CSDL & HĐH (16)
ARTICLES = [
    # --- Nhóm 1: AI & Machine Learning ---
    ("ai_01_machine_learning.txt", "Machine learning"),
    ("ai_02_deep_learning.txt", "Deep learning"),
    ("ai_03_neural_network.txt", "Artificial neural network"),
    ("ai_04_cnn.txt", "Convolutional neural network"),
    ("ai_05_nlp.txt", "Natural language processing"),
    ("ai_06_computer_vision.txt", "Computer vision"),
    ("ai_07_reinforcement_learning.txt", "Reinforcement learning"),
    ("ai_08_svm.txt", "Support vector machine"),
    ("ai_09_decision_tree.txt", "Decision tree learning"),
    ("ai_10_knn.txt", "K-nearest neighbors algorithm"),
    ("ai_11_gradient_descent.txt", "Gradient descent"),
    ("ai_12_large_language_model.txt", "Large language model"),
    ("ai_13_genetic_algorithm.txt", "Genetic algorithm"),
    ("ai_14_expert_system.txt", "Expert system"),
    ("ai_15_speech_recognition.txt", "Speech recognition"),
    ("ai_16_recommender_system.txt", "Recommender system"),

    # --- Nhóm 2: Lập trình & Thuật toán ---
    ("prog_01_cpp.txt", "C++"),
    ("prog_02_csharp.txt", "C Sharp (programming language)"),
    ("prog_03_python.txt", "Python (programming language)"),
    ("prog_04_java.txt", "Java (programming language)"),
    ("prog_05_javascript.txt", "JavaScript"),
    ("prog_06_oop.txt", "Object-oriented programming"),
    ("prog_07_functional_programming.txt", "Functional programming"),
    ("prog_08_sorting_algorithm.txt", "Sorting algorithm"),
    ("prog_09_quicksort.txt", "Quicksort"),
    ("prog_10_binary_search.txt", "Binary search"),
    ("prog_11_hash_table.txt", "Hash table"),
    ("prog_12_graph_theory.txt", "Graph theory"),
    ("prog_13_dynamic_programming.txt", "Dynamic programming"),
    ("prog_14_compiler.txt", "Compiler"),
    ("prog_15_version_control.txt", "Version control"),
    ("prog_16_git.txt", "Git"),

    # --- Nhóm 3: Mạng máy tính & Bảo mật ---
    ("net_01_computer_network.txt", "Computer network"),
    ("net_02_tcp.txt", "Transmission Control Protocol"),
    ("net_03_ip.txt", "Internet Protocol"),
    ("net_04_http.txt", "HTTP"),
    ("net_05_dns.txt", "Domain Name System"),
    ("net_06_routing.txt", "Routing"),
    ("net_07_firewall.txt", "Firewall (computing)"),
    ("net_08_public_key_crypto.txt", "Public-key cryptography"),
    ("net_09_tls.txt", "Transport Layer Security"),
    ("net_10_vpn.txt", "Virtual private network"),
    ("net_11_wifi.txt", "Wi-Fi"),
    ("net_12_ethernet.txt", "Ethernet"),
    ("net_13_cloud_computing.txt", "Cloud computing"),
    ("net_14_distributed_computing.txt", "Distributed computing"),
    ("net_15_computer_security.txt", "Computer security"),
    ("net_16_ddos.txt", "Denial-of-service attack"),

    # --- Nhóm 4: Cơ sở dữ liệu & Hệ điều hành ---
    ("dbos_01_database.txt", "Database"),
    ("dbos_02_relational_db.txt", "Relational database"),
    ("dbos_03_sql.txt", "SQL"),
    ("dbos_04_nosql.txt", "NoSQL"),
    ("dbos_05_db_index.txt", "Database index"),
    ("dbos_06_acid.txt", "ACID"),
    ("dbos_07_db_transaction.txt", "Database transaction"),
    ("dbos_08_data_warehouse.txt", "Data warehouse"),
    ("dbos_09_operating_system.txt", "Operating system"),
    ("dbos_10_linux_kernel.txt", "Linux kernel"),
    ("dbos_11_virtual_memory.txt", "Virtual memory"),
    ("dbos_12_process.txt", "Process (computing)"),
    ("dbos_13_thread.txt", "Thread (computing)"),
    ("dbos_14_file_system.txt", "File system"),
    ("dbos_15_scheduling.txt", "Scheduling (computing)"),
    ("dbos_16_deadlock.txt", "Deadlock (computer science)"),
]

HEADERS = {
    "User-Agent": "MiniSearchEngineCoursework/1.0 (Educational C++ TF-IDF project)"
}


def clean_to_ascii(text: str) -> str:
    """Chuẩn hóa dấu câu Unicode sang ASCII, bỏ ký tự lạ và làm gọn khoảng trắng."""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Xóa các tiêu đề mục kiểu "== History ==" nếu rơi vào fallback
    text = re.sub(r"=+\s*.*?\s*=+", "", text)
    # Chỉ giữ ký tự ASCII chuẩn
    text = text.encode("ascii", "ignore").decode("ascii")
    # Dọn các dấu ngoặc trống sinh ra sau khi xóa phiên âm IPA (vd: " () " hoặc " (; )")
    text = re.sub(r"\(\s*[;:,]*\s*\)", "", text)
    # Gộp nhiều khoảng trắng và dòng trống liên tiếp
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_wiki_extract(title: str, intro_only: bool = True) -> tuple[str, str, str]:
    """Gọi Wikipedia Action API trả về (tiêu đề chuẩn, URL đầy đủ, nội dung text)."""
    params = {
        "action": "query",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
        "titles": title,
    }
    if intro_only:
        params["exintro"] = "1"
    else:
        params["exchars"] = "2200"

    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        if page_id == "-1":
            return "", "", ""
        resolved_title = page.get("title", title)
        full_url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}")
        extract = page.get("extract", "")
        return resolved_title, full_url, extract
    return "", "", ""


def main() -> None:
    out_dir = os.path.join("data", "demo")
    os.makedirs(out_dir, exist_ok=True)
    today_str = datetime.date.today().isoformat()

    sources_rows = []
    success_count = 0

    print(f"Bat dau tai {len(ARTICLES)} bai viet tu Wikipedia vao '{out_dir}'...")
    for idx, (filename, title) in enumerate(ARTICLES, start=1):
        try:
            resolved_title, full_url, raw_text = fetch_wiki_extract(title, intro_only=True)
            cleaned = clean_to_ascii(raw_text)

            # Nếu phần mở đầu quá ngắn (< 400 ký tự), lấy thêm nội dung đầu bài
            if len(cleaned) < 400:
                resolved_title, full_url, raw_text = fetch_wiki_extract(title, intro_only=False)
                cleaned = clean_to_ascii(raw_text)

            if not cleaned:
                print(f"[{idx:02d}/{len(ARTICLES)}] BO QUA (khong co noi dung): {title}")
                continue

            filepath = os.path.join(out_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(cleaned + "\n")

            sources_rows.append((filename, resolved_title, full_url, today_str))
            success_count += 1
            print(f"[{idx:02d}/{len(ARTICLES)}] OK: {filename} ({len(cleaned.split())} tu)")
        except Exception as exc:
            print(f"[{idx:02d}/{len(ARTICLES)}] LOI khi tai '{title}': {exc}")

        time.sleep(15)  # Giữ nhịp gọi lịch sự với máy chủ Wikipedia

    # Tự động xuất file sources.md đúng chuẩn Mục 2.3
    with open("sources.md", "w", encoding="utf-8") as sf:
        sf.write("# Nguồn dữ liệu Corpus Demo\n\n")
        sf.write(
            "Tập dữ liệu demo gồm các đoạn tóm tắt tiếng Anh trích từ Wikipedia "
            "(giấy phép **CC BY-SA 4.0**), đã được làm sạch về dạng văn bản thuần ASCII "
            "và loại bỏ menu, quảng cáo cũng như chú thích thừa.\n\n"
        )
        sf.write("| STT | Tên file | Tiêu đề bài viết | Nguồn (Wikipedia - CC BY-SA 4.0) | Ngày lấy |\n")
        sf.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for i, (fname, rtitle, furl, dt) in enumerate(sources_rows, start=1):
            sf.write(f"| {i} | `{fname}` | {rtitle} | {furl} | {dt} |\n")

    print(f"\nHoan tat! Da tai {success_count}/{len(ARTICLES)} file vao '{out_dir}' va tao 'sources.md'.")


if __name__ == "__main__":
    main()