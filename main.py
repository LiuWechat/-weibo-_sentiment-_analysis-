# ====================== 1. 导入依赖库 ======================
import os
import re
import csv
import jieba
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from tqdm import tqdm
import platform
import warnings
# 屏蔽字体相关冗余警告
warnings.filterwarnings("ignore", category=UserWarning)
# 无界面后台渲染，不弹出窗口
import matplotlib
matplotlib.use("Agg")

# ====================== 2. 全局配置（适配你的桌面路径） ======================
# 根目录
BASE_PATH = r"C:\Users\Hidd\Desktop\weibo_senti_project"
# 文件完整路径
CSV_PATH = os.path.join(BASE_PATH, "weibo_senti_100k", "weibo_senti_100k.csv")
STOP_WORD_PATH = os.path.join(BASE_PATH, "data", "stopwords.txt")
MASK_IMG_PATH = os.path.join(BASE_PATH, "data", "background.jpg")
OUTPUT_DIR = os.path.join(BASE_PATH, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 分析参数
TOP_N = 20
MIN_WORD_FREQ = 3

# 自定义业务停用【过滤地名、无关名词、嘻嘻类歧义口语】
CUSTOM_STOPWORDS = [
    "t","正是", "而是", "我们", "那里", "你们", "如今", "说道", "知道",
    "老太太", "起来", "姑娘", "这里", "出来", "他们", "众人", "自己",
    "一面", "太太", "只见", "怎么", "奶奶", "两个", "这个", "听见",
    # 地域名词
    "北京","中国","武汉",
    # 中性场景名词
    "孩子","蜡烛",
    # 双向歧义语气词
    "嘻嘻", "呵呵", "哈哈", "好家伙", "哦", "喔", "行吧", "可真行"
]
# 否定词白名单，不从停用词过滤
NEG_WHITE_LIST = {"不", "没", "没有", "无", "不曾", "不必", "不要", "不是"}
# 仅单独统计、不展示在图表的歧义词
IRONIC_WORDS = {"偷笑"}

# 自动适配系统中文字体路径
def get_font_path():
    sys = platform.system()
    if sys == "Windows":
        return "C:/Windows/Fonts/simhei.ttf"
    elif sys == "Darwin":
        return "/System/Library/Fonts/PingFang.ttc"
    else:
        return "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc"
FONT_PATH = get_font_path()

# Matplotlib全局字体配置
plt.rcParams.update({
    "font.family": ["SimHei"],
    "axes.unicode_minus": False,
    'font.size': 14,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
})

# ====================== 3. 工具函数模块 ======================
# 正则使用原始字符串消除转义警告
RE_TEMPLATE = re.compile(r"\{%.+?%\}")
RE_AT = re.compile(r"@.+?( |$)")
RE_BRACKET = re.compile(r"【.+?】")
RE_TOPIC = re.compile(r"#.+?#")
RE_URL = re.compile(r"http[s]?://\S+")
RE_NUM = re.compile(r"\d+")
RE_CLEAN_CHAR = re.compile(r"[^\u4e00-\u9fa5a-zA-Z]")
RE_SPACE = re.compile(r"\s+")

def load_stopwords() -> set:
    stop_set = set()
    if os.path.exists(STOP_WORD_PATH):
        with open(STOP_WORD_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stop_set.add(word)
    stop_set.update(CUSTOM_STOPWORDS)
    stop_set.add(" ")
    # 保留否定语义词汇
    for word in NEG_WHITE_LIST:
        if word in stop_set:
            stop_set.remove(word)
    return stop_set

def text_processing(raw_text: str) -> list:
    text = RE_TEMPLATE.sub(" ", raw_text)
    text = RE_AT.sub(" ", text)
    text = RE_BRACKET.sub(" ", text)
    text = RE_TOPIC.sub(" ", text)
    text = RE_URL.sub(" ", text)
    text = RE_NUM.sub(" ", text)
    text = RE_CLEAN_CHAR.sub(" ", text)
    text = text.replace("\u200b", " ")
    text = RE_SPACE.sub(" ", text).strip()
    if not text:
        return []

    raw_words = jieba.lcut(text)
    words = [w.lower() for w in raw_words if w.isalpha()]

    # 合并否定词，保留否定情感
    new_words = []
    i = 0
    while i < len(words):
        if words[i] == "不" and i + 1 < len(words):
            new_words.append(words[i] + words[i+1])
            i += 2
        else:
            new_words.append(words[i])
    return new_words

def split_normal_ironic(word_list: list):
    """分离普通情感词、歧义语气词"""
    normal = []
    ironic = []
    for w in word_list:
        if w in IRONIC_WORDS:
            ironic.append(w)
        else:
            normal.append(w)
    return normal, ironic

def filter_words(word_list: list, stop_set: set) -> list:
    res = []
    for w in word_list:
        if w not in stop_set and len(w) >= 2:
            res.append(w)
    return res

def generate_wordcloud(word_freq: dict, save_name: str):
    """生成词云"""
    try:
        mask_img = plt.imread(MASK_IMG_PATH) if os.path.exists(MASK_IMG_PATH) else None
    except Exception:
        mask_img = None
        print("警告：遮罩图片不存在，使用默认矩形词云")

    wc = WordCloud(
        font_path=FONT_PATH,
        mask=mask_img,
        background_color="white",
        max_words=1000,
        width=1200,
        height=800,
        contour_width=1,
        contour_color="red"
    )
    wc.generate_from_frequencies(word_freq)
    save_path = os.path.join(OUTPUT_DIR, f"{save_name}_词云图.jpg")
    wc.to_file(save_path)
    print(f"词云已保存：{save_path}")

def draw_barh(top_list, title_prefix: str):
    """仅绘制横向条形图（唯一量化图表）"""
    words, counts = zip(*top_list)
    plt.figure(figsize=(12, 6), dpi=300)
    plt.barh(words, counts, color='lightgreen')
    plt.title(f"{title_prefix}词频前{TOP_N}横向条形图")
    plt.xlabel("出现词频")
    plt.ylabel("词语")
    # 标注数字
    for idx, cnt in enumerate(counts):
        plt.text(cnt + 10, idx, str(cnt), va='center', fontsize=10)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"{title_prefix}_横向条形图.jpg")
    plt.savefig(save_path)
    plt.close()
    print(f"条形图已保存：{save_path}")

def save_wordfreq_csv(top_list, name):
    """导出词频表格"""
    out_csv = os.path.join(OUTPUT_DIR, f"{name}_top20词频.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["词语", "词频"])
        writer.writerows(top_list)

def save_ironic_csv(counter, name):
    """单独导出歧义语气词统计"""
    ironic_list = counter.most_common()
    out_csv = os.path.join(OUTPUT_DIR, f"{name}_歧义语气词统计.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["词语", "出现次数"])
        writer.writerows(ironic_list)

# ====================== 4. 主执行入口 ======================
if __name__ == "__main__":
    stop_set = load_stopwords()
    # 普通情感词计数器
    pos_normal_counter = Counter()
    neg_normal_counter = Counter()
    # 歧义语气词单独计数器
    pos_ironic_counter = Counter()
    neg_ironic_counter = Counter()

    # 校验数据集
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"数据集文件不存在：{CSV_PATH}")

    # 读取CSV，跳过表头
    with open(CSV_PATH, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        rows = list(reader)
        if len(rows) > 0:
            rows = rows[1:]
        for row in tqdm(rows, desc="处理微博评论"):
            if len(row) < 2:
                continue
            try:
                label = int(row[0])
                text = row[1].strip()
            except ValueError:
                continue
            word_list = text_processing(text)
            filter_w = filter_words(word_list, stop_set)
            normal_words, ironic_words = split_normal_ironic(filter_w)
            if label == 1:
                pos_normal_counter.update(normal_words)
                pos_ironic_counter.update(ironic_words)
            elif label == 0:
                neg_normal_counter.update(normal_words)
                neg_ironic_counter.update(ironic_words)

    # 过滤低频词汇
    pos_filter = {k: v for k, v in pos_normal_counter.items() if v >= MIN_WORD_FREQ}
    neg_filter = {k: v for k, v in neg_normal_counter.items() if v >= MIN_WORD_FREQ}
    top_pos = Counter(pos_filter).most_common(TOP_N)
    top_neg = Counter(neg_filter).most_common(TOP_N)

    # 打印歧义词统计
    print("\n===== 正向评论歧义语气词 =====")
    print(pos_ironic_counter.most_common())
    print("\n===== 负向评论歧义语气词 =====")
    print(neg_ironic_counter.most_common())

    # 导出csv表格
    save_ironic_csv(pos_ironic_counter, "正向评论")
    save_ironic_csv(neg_ironic_counter, "负向评论")
    save_wordfreq_csv(top_pos, "正向评论")
    save_wordfreq_csv(top_neg, "负向评论")

    # 生成正向图表：词云 + 横向条形图
    print("\n===== 生成正向评论可视化 =====")
    generate_wordcloud(dict(top_pos), "正向评论")
    draw_barh(top_pos, "正向评论")

    # 生成负向图表：词云 + 横向条形图
    print("\n===== 生成负向评论可视化 =====")
    generate_wordcloud(dict(top_neg), "负向评论")
    draw_barh(top_neg, "负向评论")

    print(f"\n全部处理完成！文件输出路径：{OUTPUT_DIR}")
    print("输出文件清单：")
    print("1. 正向/负向词云图（直观展示核心情绪）")
    print("2. 正向/负向横向条形图（精准量化词频）")
    print("3. 正负向top20词频表格csv")
    print("4. 歧义语气词单独统计csv")
