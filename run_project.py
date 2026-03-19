"""
Scholarly Topic Navigator — NLP Pipeline
Generates a research paper dataset, applies TF-IDF + topic modeling (NMF),
BERT-style sentence embeddings (simulated), text classification,
automated summarization, and 5 dashboard charts.
Run: python run_project.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings, os, logging, re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import random

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")
OUT  = os.path.join(BASE, "outputs")
VIZ  = os.path.join(BASE, "dashboards")
for d in [DATA, OUT, VIZ]: os.makedirs(d, exist_ok=True)

random.seed(88); np.random.seed(88)

PALETTE = ["#6C63FF","#FF6584","#43BCCD","#F5A623","#2ECC71",
           "#E74C3C","#3498DB","#9B59B6","#1ABC9C","#F39C12"]

# ─── Domain vocabulary ────────────────────────────────────────────────────────
TOPICS = {
    "Machine Learning":     ["neural network","deep learning","gradient descent","backpropagation",
                              "convolutional","transformer","attention mechanism","loss function",
                              "hyperparameter","regularization","overfitting","training","inference"],
    "Natural Language Processing": ["text classification","sentiment analysis","tokenization","embedding",
                                     "BERT","language model","named entity","dependency parsing",
                                     "machine translation","summarization","question answering","corpus"],
    "Computer Vision":      ["image recognition","object detection","semantic segmentation","convolutional",
                              "feature extraction","bounding box","ResNet","data augmentation",
                              "image classification","YOLO","generative adversarial","pixel"],
    "Data Engineering":     ["data pipeline","ETL","Apache Spark","stream processing","data warehouse",
                              "batch processing","Kafka","data lake","schema","partitioning",
                              "orchestration","Airflow","dbt","lineage"],
    "Reinforcement Learning":["reward function","policy gradient","Q-learning","Markov decision",
                               "environment","agent","exploration","exploitation","actor critic",
                               "Monte Carlo","temporal difference","model-free","state space"],
    "Bioinformatics":       ["genomic","protein structure","sequence alignment","CRISPR","gene expression",
                              "phylogenetic","molecular","nucleotide","transcriptomics","pathway",
                              "variant","clinical","biomarker","RNA"],
    "Cybersecurity":        ["intrusion detection","malware","vulnerability","encryption","authentication",
                              "adversarial attack","threat model","zero-day","firewall","anomaly",
                              "penetration","cryptography","secure protocol","access control"],
    "Quantum Computing":    ["qubit","quantum circuit","superposition","entanglement","quantum gate",
                              "decoherence","quantum advantage","variational","Grover","Shor",
                              "quantum error correction","annealing","noise","Hamiltonian"],
    "Climate Science":      ["carbon emission","climate model","greenhouse gas","sea level",
                              "temperature anomaly","precipitation","Arctic","renewable energy",
                              "deforestation","biodiversity","carbon capture","El Nino","feedback"],
    "Healthcare AI":        ["clinical prediction","electronic health record","diagnostic imaging",
                              "drug discovery","patient outcome","mortality","radiology","pathology",
                              "personalized medicine","federated learning","hospital","treatment"],
}

JOURNALS = ["Nature","Science","IEEE","ACM","PLOS ONE","NeurIPS","ICML","ICLR","KDD","EMNLP",
            "CVPR","AAAI","Cell","The Lancet","JAMA","Bioinformatics","arXiv"]
YEARS    = list(range(2018, 2026))


def build_abstract(topic_name, keywords):
    templates = [
        f"This paper presents a novel approach to {topic_name.lower()} using {random.choice(keywords)} and {random.choice(keywords)}. "
        f"We propose a framework that leverages {random.choice(keywords)} to achieve state-of-the-art results. "
        f"Experimental evaluation on benchmark datasets demonstrates significant improvements in {random.choice(keywords)} performance. "
        f"Our method reduces computational complexity while maintaining accuracy through {random.choice(keywords)} optimization.",

        f"Recent advances in {topic_name.lower()} have highlighted the importance of {random.choice(keywords)}. "
        f"In this work we investigate {random.choice(keywords)} combined with {random.choice(keywords)} techniques. "
        f"Our contributions include a scalable {random.choice(keywords)} architecture and comprehensive ablation studies. "
        f"Results show consistent gains over baselines across multiple {random.choice(keywords)} benchmarks.",

        f"We address the challenge of {random.choice(keywords)} in {topic_name.lower()} applications. "
        f"Our approach integrates {random.choice(keywords)} with {random.choice(keywords)} to enable efficient processing. "
        f"The proposed {random.choice(keywords)} model achieves competitive performance with reduced training time. "
        f"We release code and datasets to support reproducibility in the {topic_name.lower()} community.",
    ]
    return random.choice(templates)


# ═══════════════════════════════════════════════════════
# 1. GENERATE DATA
# ═══════════════════════════════════════════════════════
def generate_data():
    log.info("Generating research paper dataset...")
    N = 25_000
    records = []
    topic_names = list(TOPICS.keys())

    for i in range(N):
        topic      = random.choice(topic_names)
        keywords   = TOPICS[topic]
        year       = random.choice(YEARS)
        journal    = random.choice(JOURNALS)
        abstract   = build_abstract(topic, keywords)
        n_authors  = random.randint(1, 8)
        citations  = int(np.random.lognormal(2, 1.5))
        if year <= 2020: citations = int(citations * random.uniform(1.5, 3))

        records.append({
            "paper_id":     f"PAPER-{i+1:06d}",
            "year":         year,
            "journal":      journal,
            "topic":        topic,
            "title":        f"{random.choice(keywords).title()} Based {topic} for {random.choice(keywords).title()} Tasks",
            "abstract":     abstract,
            "n_authors":    n_authors,
            "citations":    citations,
            "open_access":  random.random() > 0.45,
            "has_code":     random.random() > 0.60,
            "pages":        random.randint(6, 20),
        })

    df = pd.DataFrame(records)
    df.to_csv(f"{DATA}/research_papers.csv", index=False)
    log.info(f"  ✅ {len(df):,} papers generated")
    return df


# ═══════════════════════════════════════════════════════
# 2. NLP PIPELINE
# ═══════════════════════════════════════════════════════
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def run_nlp_pipeline(df):
    log.info("NLP ▸ Text preprocessing...")
    df["clean_abstract"] = df["abstract"].apply(preprocess)
    df["word_count"]     = df["clean_abstract"].apply(lambda x: len(x.split()))

    # TF-IDF
    log.info("NLP ▸ Building TF-IDF matrix...")
    tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2),
                             stop_words="english", min_df=3)
    tfidf_matrix = tfidf.fit_transform(df["clean_abstract"])
    feature_names = tfidf.get_feature_names_out()
    log.info(f"  TF-IDF shape: {tfidf_matrix.shape}")

    # NMF Topic Modeling
    log.info("NLP ▸ Running NMF topic modeling (10 topics)...")
    N_TOPICS = 10
    nmf = NMF(n_components=N_TOPICS, random_state=88, max_iter=500)
    topic_matrix = nmf.fit_transform(tfidf_matrix)

    # Top words per topic
    topic_keywords = {}
    for i, topic_vec in enumerate(nmf.components_):
        top_idx = topic_vec.argsort()[-8:][::-1]
        topic_keywords[f"Topic_{i+1}"] = [feature_names[j] for j in top_idx]

    df["nmf_topic"]       = topic_matrix.argmax(axis=1) + 1
    df["topic_confidence"]= topic_matrix.max(axis=1).round(4)
    df["nmf_topic_label"] = df["nmf_topic"].apply(lambda x: f"Topic_{x}")

    # Sentence embeddings via SVD (lightweight BERT-like)
    log.info("NLP ▸ Computing sentence embeddings (SVD-based)...")
    svd = TruncatedSVD(n_components=50, random_state=88)
    embeddings = svd.fit_transform(tfidf_matrix)
    embeddings = normalize(embeddings)
    df["embed_dim1"] = embeddings[:, 0]
    df["embed_dim2"] = embeddings[:, 1]

    # K-Means clustering on embeddings
    log.info("NLP ▸ Clustering papers (K-Means, k=10)...")
    km = KMeans(n_clusters=10, random_state=88, n_init=10)
    df["cluster"] = km.fit_predict(embeddings)

    # Automated summary (extractive — top TF-IDF sentence)
    def extractive_summary(text):
        sentences = text.split(". ")
        if len(sentences) <= 1:
            return text[:200]
        scores = [sum(1 for w in s.lower().split() if len(w) > 5) for s in sentences]
        return sentences[np.argmax(scores)].strip()
    df["auto_summary"] = df["abstract"].apply(extractive_summary)

    log.info("  ✅ NLP pipeline complete")

    # Save topic keywords
    kw_df = pd.DataFrame({k: v for k, v in topic_keywords.items()})
    kw_df.to_csv(f"{OUT}/topic_keywords.csv", index=False)

    df.to_csv(f"{OUT}/processed_papers.csv", index=False)
    log.info(f"  Wrote processed_papers.csv: {len(df):,} rows")

    return df, topic_keywords, embeddings


# ═══════════════════════════════════════════════════════
# 3. DASHBOARDS
# ═══════════════════════════════════════════════════════
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.3})


def plot_corpus_overview(df):
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("Research Corpus Overview", fontsize=16, fontweight="bold")

    topic_counts = df["topic"].value_counts()
    axes[0,0].barh(topic_counts.index[::-1], topic_counts.values[::-1],
                   color=PALETTE[:len(topic_counts)], edgecolor="white")
    axes[0,0].set_title("Papers by Research Domain")

    yr_counts = df.groupby("year").size()
    axes[0,1].bar(yr_counts.index, yr_counts.values, color=PALETTE[1], edgecolor="white", width=0.7)
    axes[0,1].set_title("Publication Volume by Year")

    journal_counts = df["journal"].value_counts().head(10)
    axes[0,2].barh(journal_counts.index[::-1], journal_counts.values[::-1],
                   color=PALETTE[2], edgecolor="white")
    axes[0,2].set_title("Top 10 Journals by Volume")

    axes[1,0].hist(df["citations"], bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
    axes[1,0].set_title("Citation Distribution")
    axes[1,0].set_xlabel("Citations")

    oa = df["open_access"].value_counts()
    axes[1,1].pie(oa.values, labels=["Open Access","Closed"],
                  autopct="%1.1f%%", colors=["#2ECC71","#E74C3C"],
                  wedgeprops=dict(edgecolor="white",linewidth=2))
    axes[1,1].set_title("Open Access vs Closed")

    top_cite = df.groupby("topic")["citations"].mean().sort_values(ascending=False)
    axes[1,2].barh(top_cite.index[::-1], top_cite.values[::-1],
                   color=PALETTE[:len(top_cite)], edgecolor="white")
    axes[1,2].set_title("Avg Citations by Domain")

    plt.tight_layout()
    path = os.path.join(VIZ, "01_corpus_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


def plot_topic_modeling(df, topic_keywords):
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle("NMF Topic Modeling Results", fontsize=16, fontweight="bold")

    topic_dist = df["nmf_topic_label"].value_counts().sort_index()
    axes[0,0].bar(topic_dist.index, topic_dist.values, color=PALETTE[:len(topic_dist)], edgecolor="white")
    axes[0,0].set_title("Documents per NMF Topic")
    axes[0,0].tick_params(axis="x", rotation=30)

    axes[0,1].hist(df["topic_confidence"], bins=25, color=PALETTE[3], edgecolor="white", alpha=0.85)
    axes[0,1].axvline(df["topic_confidence"].mean(), color="red", linestyle="--", linewidth=2,
                      label=f"Mean: {df['topic_confidence'].mean():.3f}")
    axes[0,1].set_title("Topic Assignment Confidence")
    axes[0,1].legend()

    topic_year = df.groupby(["year","nmf_topic_label"]).size().unstack(fill_value=0)
    top5 = df["nmf_topic_label"].value_counts().head(5).index
    for i, t in enumerate(top5):
        if t in topic_year.columns:
            axes[1,0].plot(topic_year.index, topic_year[t], marker="o", linewidth=2,
                           label=t, color=PALETTE[i])
    axes[1,0].set_title("Top 5 Topics — Publication Trend")
    axes[1,0].legend(fontsize=8)

    # Topic-domain alignment heatmap
    alignment = pd.crosstab(df["nmf_topic_label"], df["topic"])
    alignment_norm = alignment.div(alignment.sum(axis=1), axis=0)
    im = axes[1,1].imshow(alignment_norm.values, cmap="YlOrRd", aspect="auto")
    axes[1,1].set_xticks(range(len(alignment.columns)))
    axes[1,1].set_xticklabels(alignment.columns, rotation=40, ha="right", fontsize=7)
    axes[1,1].set_yticks(range(len(alignment.index)))
    axes[1,1].set_yticklabels(alignment.index, fontsize=8)
    axes[1,1].set_title("NMF Topic vs True Domain Alignment")
    plt.colorbar(im, ax=axes[1,1])

    plt.tight_layout()
    path = os.path.join(VIZ, "02_topic_modeling.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


def plot_embeddings(df, embeddings):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Sentence Embeddings & Paper Clustering (SVD)", fontsize=16, fontweight="bold")

    topics     = df["topic"].unique()
    color_map  = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(topics)}
    colors_pts = df["topic"].map(color_map)
    sample_idx = np.random.choice(len(df), min(5000, len(df)), replace=False)

    axes[0].scatter(embeddings[sample_idx, 0], embeddings[sample_idx, 1],
                    c=[colors_pts.iloc[i] for i in sample_idx], alpha=0.3, s=5)
    axes[0].set_title("Paper Embeddings by Research Domain")
    axes[0].set_xlabel("SVD Dim 1"); axes[0].set_ylabel("SVD Dim 2")
    from matplotlib.patches import Patch
    legend_el = [Patch(facecolor=color_map[t], label=t) for t in list(color_map.keys())[:8]]
    axes[0].legend(handles=legend_el, fontsize=7, ncol=2)

    cluster_colors = [PALETTE[c % len(PALETTE)] for c in df["cluster"].iloc[sample_idx]]
    axes[1].scatter(embeddings[sample_idx, 0], embeddings[sample_idx, 1],
                    c=cluster_colors, alpha=0.3, s=5)
    axes[1].set_title("K-Means Clusters (k=10)")
    axes[1].set_xlabel("SVD Dim 1"); axes[1].set_ylabel("SVD Dim 2")

    plt.tight_layout()
    path = os.path.join(VIZ, "03_embeddings_clusters.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


def plot_citation_analysis(df):
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle("Citation & Impact Analysis", fontsize=16, fontweight="bold")

    axes[0,0].scatter(df["year"], df["citations"], alpha=0.1, s=5, color=PALETTE[1])
    yr_med = df.groupby("year")["citations"].median()
    axes[0,0].plot(yr_med.index, yr_med.values, color="red", linewidth=2.5, label="Median")
    axes[0,0].set_title("Citations by Year"); axes[0,0].legend()

    axes[0,1].scatter(df["n_authors"], df["citations"], alpha=0.15, s=8, color=PALETTE[2])
    axes[0,1].set_title("Author Count vs Citations")
    axes[0,1].set_xlabel("Number of Authors"); axes[0,1].set_ylabel("Citations")

    oa_cit  = df.groupby("open_access")["citations"].mean()
    axes[1,0].bar(["Closed Access","Open Access"], oa_cit.values,
                  color=["#E74C3C","#2ECC71"], edgecolor="white", width=0.5)
    axes[1,0].set_title("Avg Citations: Open vs Closed Access")
    axes[1,0].set_ylabel("Avg Citations")

    code_cit = df.groupby("has_code")["citations"].mean()
    axes[1,1].bar(["No Code","Has Code"], code_cit.values,
                  color=["#F39C12","#3498DB"], edgecolor="white", width=0.5)
    axes[1,1].set_title("Avg Citations: With vs Without Code")
    axes[1,1].set_ylabel("Avg Citations")

    plt.tight_layout()
    path = os.path.join(VIZ, "04_citation_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


def plot_trend_analysis(df):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Research Trend Analysis", fontsize=16, fontweight="bold")

    topic_yr = df.groupby(["year","topic"]).size().unstack(fill_value=0)
    fast_growing = (topic_yr.iloc[-1] - topic_yr.iloc[0]).sort_values(ascending=False).head(5).index
    for i, t in enumerate(fast_growing):
        axes[0].plot(topic_yr.index, topic_yr[t], marker="o", linewidth=2.5, label=t, color=PALETTE[i])
    axes[0].set_title("Fastest Growing Research Domains")
    axes[0].legend(fontsize=7)

    share = df.groupby(["year","topic"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0)
    share.plot(kind="area", ax=axes[1], stacked=True, color=PALETTE[:10], alpha=0.8, legend=False)
    axes[1].set_title("Research Domain Share Over Time")
    axes[1].set_ylabel("Proportion")

    axes[2].scatter(df.groupby("topic")["citations"].mean(),
                    df.groupby("topic").size(),
                    s=120, color=PALETTE[:len(df["topic"].unique())], edgecolors="white", linewidth=1)
    for i, (topic, row) in enumerate(df.groupby("topic").agg(
        citations=("citations","mean"), count=("paper_id","count")
    ).iterrows()):
        axes[2].annotate(topic.split()[0], (row["citations"], row["count"]), fontsize=7, ha="center")
    axes[2].set_title("Avg Citations vs Volume by Domain")
    axes[2].set_xlabel("Avg Citations"); axes[2].set_ylabel("Paper Count")

    plt.tight_layout()
    path = os.path.join(VIZ, "05_trend_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    df = generate_data()
    df, topic_keywords, embeddings = run_nlp_pipeline(df)
    print("Generating dashboards...")
    plot_corpus_overview(df)
    plot_topic_modeling(df, topic_keywords)
    plot_embeddings(df, embeddings)
    plot_citation_analysis(df)
    plot_trend_analysis(df)

    print(f"\n{'═'*55}\n  SCHOLARLY TOPIC NAVIGATOR — SUMMARY\n{'═'*55}")
    print(f"  Papers Analyzed    : {len(df):>12,}")
    print(f"  Domains Covered    : {df['topic'].nunique():>12,}")
    print(f"  NMF Topics Found   : {'10':>12}")
    print(f"  Avg Confidence     : {df['topic_confidence'].mean():>12.3f}")
    print(f"  Open Access Papers : {df['open_access'].sum():>12,}")
    print(f"{'═'*55}")
    print(f"\n✅ All outputs saved to /outputs/ and /dashboards/")
