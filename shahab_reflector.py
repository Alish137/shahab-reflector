import streamlit as st
from groq import Groq
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
import os

# -------------------------------
# Load environment variables from .env
# -------------------------------
load_dotenv()

# -------------------------------
# Configuration
# -------------------------------
WORKSPACE_CAPACITY = 7

# -------------------------------
# Load the local embedding model
# -------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_embedding_model()

def get_embedding(text):
    """Get embedding using local sentence-transformers model."""
    return embed_model.encode(text).tolist()

# -------------------------------
# Global broadcast (LLM via Groq)
# -------------------------------
def global_broadcast(workspace_items, memory_items, client):
    items_text = "\n".join([f"- {item['content']}" for item in workspace_items])
    memory_text = (
        "\n".join([f"- [memory] {mem}" for mem in memory_items])
        if memory_items
        else "No relevant memories."
    )

    prompt = f"""You are a reflective consciousness. In your limited workspace, you currently hold these fragments:

{items_text}

You also recall these memories that may relate:

{memory_text}

Synthesize these into a single, unified insight. Then ask one profound question that remains unanswered. Write this as a short, personal note to the user, in second person ("you"). Keep it under 150 words."""

    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.1-8b-instant",
        temperature=0.7,
        max_tokens=300,
    )
    return chat_completion.choices[0].message.content

# -------------------------------
# Salience (novelty) computation
# -------------------------------
def compute_salience(new_item_embedding, workspace_embeddings):
    if not workspace_embeddings:
        return 1.0
    avg_embedding = np.mean(workspace_embeddings, axis=0)
    similarity = np.dot(new_item_embedding, avg_embedding) / (
        np.linalg.norm(new_item_embedding) * np.linalg.norm(avg_embedding) + 1e-9
    )
    return 1.0 - similarity  # higher = more novel

# -------------------------------
# Streamlit page config
# -------------------------------
st.set_page_config(page_title="Shahab Reflector", layout="wide")
st.title("🧠 Shahab Reflector")
st.caption("A brain-based global workspace for your thoughts")

# -------------------------------
# API Key handling
# -------------------------------
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    groq_api_key = st.sidebar.text_input("Groq API Key", type="password")
    if not groq_api_key:
        st.warning("Set GROQ_API_KEY in your environment or enter it in the sidebar.")
        st.stop()

client = Groq(api_key=groq_api_key)

# -------------------------------
# Initialize ChromaDB (persistent)
# -------------------------------
chroma_client = chromadb.PersistentClient(path="./chroma_db")
try:
    collection = chroma_client.create_collection(name="reflector_memory")
except Exception:
    collection = chroma_client.get_collection(name="reflector_memory")

# -------------------------------
# Session state for workspace and retrieved memories
# -------------------------------
if "workspace" not in st.session_state:
    st.session_state.workspace = []  # each item: {content, embedding, salience, time}
if "memories_retrieved" not in st.session_state:
    st.session_state.memories_retrieved = []

# -------------------------------
# Sidebar – Add a fragment
# -------------------------------
st.sidebar.header("Add a Fragment")
new_fragment = st.sidebar.text_area("Type a thought, idea, observation...", height=100)
if st.sidebar.button("Add to Workspace") and new_fragment.strip():
    with st.spinner("Encoding..."):
        embedding = get_embedding(new_fragment.strip())

    # Compute salience
    workspace_embeddings = [item["embedding"] for item in st.session_state.workspace]
    salience = compute_salience(embedding, workspace_embeddings)

    new_item = {
        "content": new_fragment.strip(),
        "embedding": embedding,
        "salience": salience,
        "time": datetime.now().strftime("%H:%M:%S"),
    }

    if len(st.session_state.workspace) < WORKSPACE_CAPACITY:
        st.session_state.workspace.append(new_item)
        st.sidebar.success(f"Added. Salience: {salience:.2f}")
    else:
        # Find item with lowest salience
        min_idx = min(
            range(len(st.session_state.workspace)),
            key=lambda i: st.session_state.workspace[i]["salience"],
        )
        if salience > st.session_state.workspace[min_idx]["salience"]:
            removed = st.session_state.workspace.pop(min_idx)
            st.session_state.workspace.append(new_item)
            st.sidebar.success(
                f"Replaced '{removed['content'][:30]}...' (salience {removed['salience']:.2f}) "
                f"with new fragment (salience {salience:.2f})"
            )
        else:
            st.sidebar.warning(
                f"New fragment not novel enough (salience {salience:.2f}). "
                "Workspace full. Rejected."
            )

# -------------------------------
# Main area – Workspace display
# -------------------------------
st.header("Current Workspace (conscious buffer)")
if not st.session_state.workspace:
    st.info("Your workspace is empty. Add fragments from the sidebar.")
else:
    cols = st.columns(len(st.session_state.workspace))
    for i, item in enumerate(st.session_state.workspace):
        with cols[i]:
            st.markdown(
                f"**{i+1}.** {item['content'][:80]}{'...' if len(item['content'])>80 else ''}"
            )
            st.caption(f"Salience: {item['salience']:.2f} | {item['time']}")

# -------------------------------
# Reflect button – Global broadcast
# -------------------------------
st.divider()
if st.button("💡 Reflect (Broadcast)", type="primary", use_container_width=True):
    if not st.session_state.workspace:
        st.error("Nothing to reflect on. Add fragments first.")
    else:
        # Retrieve relevant memories
        query_text = " ".join([item["content"] for item in st.session_state.workspace])
        memory_docs = []
        if collection.count() > 0:
            query_embedding = get_embedding(query_text)
            results = collection.query(query_embeddings=[query_embedding], n_results=3)
            memory_docs = results["documents"][0] if results["documents"] else []

        # Generate broadcast
        with st.spinner("Synthesizing..."):
            broadcast = global_broadcast(
                st.session_state.workspace, memory_docs, client
            )

        st.markdown("### 🔮 Broadcast Insight")
        st.write(broadcast)

        # Store current workspace and broadcast as memories (with embeddings)
        workspace_summary = " ".join([item["content"] for item in st.session_state.workspace])
        workspace_embedding = get_embedding(workspace_summary)
        collection.add(
            documents=[workspace_summary],
            embeddings=[workspace_embedding],
            metadatas=[{"timestamp": datetime.now().isoformat()}],
            ids=[str(datetime.now().timestamp())],
        )

        reflection_text = f"Reflection: {broadcast}"
        reflection_embedding = get_embedding(reflection_text)
        collection.add(
            documents=[reflection_text],
            embeddings=[reflection_embedding],
            metadatas=[{"timestamp": datetime.now().isoformat()}],
            ids=[str(datetime.now().timestamp() + 1)],
        )

        # Optional: clear workspace after reflection
        if st.checkbox("Clear workspace after reflection"):
            st.session_state.workspace = []
            st.rerun()