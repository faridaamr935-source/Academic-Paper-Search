
import streamlit as st
from pathlib import Path
from search_engine import SearchEngine

# Page configuration
st.set_page_config(
    page_title="Academic Paper Search",
    page_icon="📚",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "papers.json"

@st.cache_resource
def load_engine():
    return SearchEngine.from_json(str(DATA_PATH))

engine = load_engine()

# Header
st.title("📚 Academic Paper Search System")
st.write("Search and discover academic papers using different Information Retrieval models.")

st.divider()

# Search settings
with st.form("search_form"):
    query = st.text_input(
        "Enter your search query",
        placeholder="e.g. information retrieval"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        model = st.selectbox(
            "Search Model",
            ["BM25", "TF-IDF", "Boolean"]
        )

    with col2:
        field = st.selectbox(
            "Search Field",
            ["all", "title", "author", "abstract", "keywords"]
        )

    with col3:
        top_k = st.selectbox(
            "Number of Results",
            [5, 10, 15, 20]
        )

    search_button = st.form_submit_button(
        "🔍 Search Papers",
        use_container_width=True
    )

if search_button:
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        try:
            results = engine.search(
                query=query,
                model={"BM25": "bm25", "TF-IDF": "tfidf", "Boolean": "boolean"}[model],
                field=field,
                top_k=top_k
            )

            st.subheader(f"Search Results ({len(results)})")

            if not results:
                st.info("No papers found. Try another query.")

            for paper, score in results:
                with st.container(border=True):
                    st.markdown(f"### {paper['title']}")
                    st.write(f"**Author:** {paper['author']}")
                    st.write(f"**Year:** {paper['year']}")

                    if score is not None:
                        st.write(f"**Relevance Score:** {score:.4f}")

                    st.write(f"**Keywords:** {', '.join(paper.get('keywords', []))}")

                    with st.expander("Read Abstract"):
                        st.write(paper.get("abstract", "No abstract available."))

        except Exception as e:
            st.error(f"Search error: {e}")

st.divider()
st.caption("Academic Paper Search System | Information Retrieval Project")
