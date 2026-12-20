import datetime
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

# 200 chu de chia thanh 10 nhom (64 bai cu + 136 bai moi theo Phuong an A)
ARTICLES = [
    # --- Nhom 1: AI & Machine Learning (16) ---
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

    # --- Nhom 2: Lap trinh & Thuat toan (16) ---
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

    # --- Nhom 3: Mang may tinh & Bao mat co ban (16) ---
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

    # --- Nhom 4: Co so du lieu & He dieu hanh (16) ---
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

    # --- Nhom 5: Phan cung & Kien truc may tinh (22) ---
    ("hw_01_cpu.txt", "Central processing unit"),
    ("hw_02_gpu.txt", "Graphics processing unit"),
    ("hw_03_ram.txt", "Random-access memory"),
    ("hw_04_cpu_cache.txt", "CPU cache"),
    ("hw_05_ssd.txt", "Solid-state drive"),
    ("hw_06_motherboard.txt", "Motherboard"),
    ("hw_07_transistor.txt", "Transistor"),
    ("hw_08_semiconductor.txt", "Semiconductor"),
    ("hw_09_microprocessor.txt", "Microprocessor"),
    ("hw_10_instruction_set.txt", "Instruction set architecture"),
    ("hw_11_risc.txt", "Reduced instruction set computer"),
    ("hw_12_arm_architecture.txt", "ARM architecture family"),
    ("hw_13_x86.txt", "X86"),
    ("hw_14_von_neumann.txt", "Von Neumann architecture"),
    ("hw_15_fpga.txt", "Field-programmable gate array"),
    ("hw_16_asic.txt", "Application-specific integrated circuit"),
    ("hw_17_pipelining.txt", "Instruction pipelining"),
    ("hw_18_multicore.txt", "Multi-core processor"),
    ("hw_19_bios.txt", "BIOS"),
    ("hw_20_usb.txt", "USB"),
    ("hw_21_pcie.txt", "PCI Express"),
    ("hw_22_quantum_computing.txt", "Quantum computing"),

    # --- Nhom 6: Cong nghe phan mem, Web & DevOps (24) ---
    ("web_01_html.txt", "HTML"),
    ("web_02_css.txt", "CSS"),
    ("web_03_web_browser.txt", "Web browser"),
    ("web_04_rest.txt", "REST"),
    ("web_05_graphql.txt", "GraphQL"),
    ("web_06_json.txt", "JSON"),
    ("web_07_xml.txt", "XML"),
    ("web_08_api.txt", "API"),
    ("web_09_microservices.txt", "Microservices"),
    ("web_10_docker.txt", "Docker (software)"),
    ("web_11_kubernetes.txt", "Kubernetes"),
    ("web_12_devops.txt", "DevOps"),
    ("web_13_ci_cd.txt", "CI/CD"),
    ("web_14_agile.txt", "Agile software development"),
    ("web_15_software_testing.txt", "Software testing"),
    ("web_16_unit_testing.txt", "Unit testing"),
    ("web_17_design_pattern.txt", "Software design pattern"),
    ("web_18_mvc.txt", "Model-view-controller"),
    ("web_19_websocket.txt", "WebSocket"),
    ("web_20_load_balancing.txt", "Load balancing (computing)"),
    ("web_21_reverse_proxy.txt", "Reverse proxy"),
    ("web_22_cdn.txt", "Content delivery network"),
    ("web_23_serverless.txt", "Serverless computing"),
    ("web_24_webassembly.txt", "WebAssembly"),

    # --- Nhom 7: An toan thong tin & Mat ma hoc (22) ---
    ("sec_01_aes.txt", "Advanced Encryption Standard"),
    ("sec_02_rsa.txt", "RSA (cryptosystem)"),
    ("sec_03_sha2.txt", "SHA-2"),
    ("sec_04_digital_signature.txt", "Digital signature"),
    ("sec_05_zero_trust.txt", "Zero trust security model"),
    ("sec_06_sql_injection.txt", "SQL injection"),
    ("sec_07_xss.txt", "Cross-site scripting"),
    ("sec_08_csrf.txt", "Cross-site request forgery"),
    ("sec_09_phishing.txt", "Phishing"),
    ("sec_10_ransomware.txt", "Ransomware"),
    ("sec_11_malware.txt", "Malware"),
    ("sec_12_trojan_horse.txt", "Trojan horse (computing)"),
    ("sec_13_buffer_overflow.txt", "Buffer overflow"),
    ("sec_14_mitm_attack.txt", "Man-in-the-middle attack"),
    ("sec_15_oauth.txt", "OAuth"),
    ("sec_16_jwt.txt", "JSON Web Token"),
    ("sec_17_mfa.txt", "Multi-factor authentication"),
    ("sec_18_penetration_test.txt", "Penetration test"),
    ("sec_19_ids.txt", "Intrusion detection system"),
    ("sec_20_blockchain.txt", "Blockchain"),
    ("sec_21_elliptic_curve_crypto.txt", "Elliptic-curve cryptography"),
    ("sec_22_ssh.txt", "Secure Shell"),

    # --- Nhom 8: Toan hoc, Khoa hoc du lieu & Thuat toan (24) ---
    ("math_01_linear_algebra.txt", "Linear algebra"),
    ("math_02_calculus.txt", "Calculus"),
    ("math_03_probability_theory.txt", "Probability theory"),
    ("math_04_bayes_theorem.txt", "Bayes' theorem"),
    ("math_05_statistics.txt", "Statistics"),
    ("math_06_normal_distribution.txt", "Normal distribution"),
    ("math_07_linear_regression.txt", "Linear regression"),
    ("math_08_logistic_regression.txt", "Logistic regression"),
    ("math_09_pca.txt", "Principal component analysis"),
    ("math_10_kmeans.txt", "K-means clustering"),
    ("math_11_svd.txt", "Singular value decomposition"),
    ("math_12_eigenvalues.txt", "Eigenvalues and eigenvectors"),
    ("math_13_fourier_transform.txt", "Fourier transform"),
    ("math_14_information_theory.txt", "Information theory"),
    ("math_15_entropy.txt", "Entropy (information theory)"),
    ("math_16_tfidf.txt", "Tf-idf"),
    ("math_17_cosine_similarity.txt", "Cosine similarity"),
    ("math_18_dijkstra.txt", "Dijkstra's algorithm"),
    ("math_19_astar.txt", "A* search algorithm"),
    ("math_20_bfs.txt", "Breadth-first search"),
    ("math_21_dfs.txt", "Depth-first search"),
    ("math_22_red_black_tree.txt", "Red-black tree"),
    ("math_23_b_tree.txt", "B-tree"),
    ("math_24_bloom_filter.txt", "Bloom filter"),

    # --- Nhom 9: Khoa hoc tu nhien - Vat ly, Thien van & Sinh hoc (22) ---
    ("sci_01_quantum_mechanics.txt", "Quantum mechanics"),
    ("sci_02_general_relativity.txt", "General relativity"),
    ("sci_03_thermodynamics.txt", "Thermodynamics"),
    ("sci_04_electromagnetism.txt", "Electromagnetism"),
    ("sci_05_classical_mechanics.txt", "Classical mechanics"),
    ("sci_06_optics.txt", "Optics"),
    ("sci_07_nuclear_physics.txt", "Nuclear physics"),
    ("sci_08_superconductivity.txt", "Superconductivity"),
    ("sci_09_black_hole.txt", "Black hole"),
    ("sci_10_big_bang.txt", "Big Bang"),
    ("sci_11_solar_system.txt", "Solar System"),
    ("sci_12_exoplanet.txt", "Exoplanet"),
    ("sci_13_dark_matter.txt", "Dark matter"),
    ("sci_14_gravitational_wave.txt", "Gravitational wave"),
    ("sci_15_dna.txt", "DNA"),
    ("sci_16_crispr.txt", "CRISPR"),
    ("sci_17_photosynthesis.txt", "Photosynthesis"),
    ("sci_18_evolution.txt", "Evolution"),
    ("sci_19_immune_system.txt", "Immune system"),
    ("sci_20_neuroscience.txt", "Neuroscience"),
    ("sci_21_climate_change.txt", "Climate change"),
    ("sci_22_plate_tectonics.txt", "Plate tectonics"),

    # --- Nhom 10: Kinh te & Tai chinh (22) ---
    ("econ_01_macroeconomics.txt", "Macroeconomics"),
    ("econ_02_microeconomics.txt", "Microeconomics"),
    ("econ_03_inflation.txt", "Inflation"),
    ("econ_04_gdp.txt", "Gross domestic product"),
    ("econ_05_supply_and_demand.txt", "Supply and demand"),
    ("econ_06_monetary_policy.txt", "Monetary policy"),
    ("econ_07_fiscal_policy.txt", "Fiscal policy"),
    ("econ_08_central_bank.txt", "Central bank"),
    ("econ_09_stock_market.txt", "Stock market"),
    ("econ_10_bond_finance.txt", "Bond (finance)"),
    ("econ_11_interest_rate.txt", "Interest rate"),
    ("econ_12_exchange_rate.txt", "Exchange rate"),
    ("econ_13_international_trade.txt", "International trade"),
    ("econ_14_recession.txt", "Recession"),
    ("econ_15_unemployment.txt", "Unemployment"),
    ("econ_16_venture_capital.txt", "Venture capital"),
    ("econ_17_ipo.txt", "Initial public offering"),
    ("econ_18_accounting.txt", "Accounting"),
    ("econ_19_supply_chain.txt", "Supply chain"),
    ("econ_20_game_theory.txt", "Game theory"),
    ("econ_21_behavioral_economics.txt", "Behavioral economics"),
    ("econ_22_cryptocurrency.txt", "Cryptocurrency"),
]

HEADERS = {
    "User-Agent": "MiniSearchEngineCoursework/2.0 (Educational Python TF-IDF project)"
}

REQUEST_DELAY = 1.0  # Giu nhip goi lich su voi Wikipedia API (giay)


def clean_to_ascii(text: str) -> str:
    """Chuan hoa dau cau Unicode sang ASCII, bo ky tu la va lam gon khoang trang."""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"=+\s*.*?\s*=+", "", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\(\s*[;:,]*\s*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_wiki_extract(title: str, intro_only: bool = True, max_retries: int = 3) -> tuple[str, str, str]:
    """Goi Wikipedia Action API co thu lai khi bi gioi han toc do (429/503)."""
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

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as err:
            if err.code in (429, 503) and attempt < max_retries - 1:
                wait_sec = 15 * (attempt + 1)
                print(f"  [HTTP {err.code}] Cho {wait_sec}s roi thu lai '{title}'...")
                time.sleep(wait_sec)
                continue
            raise
        except urllib.error.URLError:
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            raise

    pages = data.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        if page_id == "-1":
            return "", "", ""
        resolved_title = page.get("title", title)
        full_url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
        extract = page.get("extract", "")
        return resolved_title, full_url, extract
    return "", "", ""


def load_existing_sources(sources_path: str) -> dict[str, tuple[str, str, str]]:
    """Doc thong tin nguon da co trong sources.md de giu nguyen cac dong cu khi bo qua file."""
    existing: dict[str, tuple[str, str, str]] = {}
    if not os.path.exists(sources_path):
        return existing

    pattern = re.compile(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*(.*?)\s*\|\s*(https?://\S+)\s*\|\s*(.*?)\s*\|")
    with open(sources_path, "r", encoding="utf-8") as sf:
        for line in sf:
            match = pattern.match(line.strip())
            if match:
                fname, rtitle, furl, dt = match.groups()
                existing[fname] = (rtitle, furl, dt)
    return existing


def main() -> None:
    out_dir = os.path.join("data", "demo")
    os.makedirs(out_dir, exist_ok=True)
    today_str = datetime.date.today().isoformat()

    existing_sources = load_existing_sources("sources.md")
    sources_rows = []
    downloaded_count = 0
    skipped_count = 0
    failed_count = 0

    print(f"Bat dau cap nhat {len(ARTICLES)} bai viet vao '{out_dir}'...")
    for idx, (filename, title) in enumerate(ARTICLES, start=1):
        filepath = os.path.join(out_dir, filename)

        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            if filename in existing_sources:
                rtitle, furl, dt = existing_sources[filename]
            else:
                rtitle = title
                furl = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                dt = today_str
            sources_rows.append((filename, rtitle, furl, dt))
            skipped_count += 1
            print(f"[{idx:03d}/{len(ARTICLES)}] DA CO -> BO QUA: {filename}")
            continue

        try:
            resolved_title, full_url, raw_text = fetch_wiki_extract(title, intro_only=True)
            cleaned = clean_to_ascii(raw_text)

            if len(cleaned) < 400:
                resolved_title, full_url, raw_text = fetch_wiki_extract(title, intro_only=False)
                cleaned = clean_to_ascii(raw_text)

            if not cleaned:
                print(f"[{idx:03d}/{len(ARTICLES)}] BO QUA (khong co noi dung): {title}")
                failed_count += 1
                continue

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(cleaned + "\n")

            sources_rows.append((filename, resolved_title, full_url, today_str))
            downloaded_count += 1
            print(f"[{idx:03d}/{len(ARTICLES)}] OK: {filename} ({len(cleaned.split())} tu)")
        except Exception as exc:
            failed_count += 1
            print(f"[{idx:03d}/{len(ARTICLES)}] LOI khi tai '{title}': {exc}")

        time.sleep(REQUEST_DELAY)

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

    print(
        f"\nHoan tat! Tai moi: {downloaded_count} | Da co san: {skipped_count} | "
        f"Loi: {failed_count} | Tong trong sources.md: {len(sources_rows)}/{len(ARTICLES)}."
    )


if __name__ == "__main__":
    main()