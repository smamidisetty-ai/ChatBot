import streamlit as st
import pandas as pd
import numpy as np
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Tuple
import json
from datetime import datetime
import warnings
from scipy import stats
import os
import re
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

load_dotenv()

# ==================== Streamlit Configuration ====================
st.set_page_config(
    page_title="FacilGo AI Analytics Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .chat-header {
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 2rem;
        border-radius: 0.5rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .stats-box {
        background-color: #f0f9ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== Helper Functions ====================

def make_numbers_clickable(text: str) -> str:
    """Convert numbers in text to clickable links"""
    pattern = r'\b(\d+(?:,\d{3})*(?:\.\d+)?)\b'
    
    def replace_with_link(match):
        number = match.group(1)
        clean_number = number.replace(',', '')
        link = f'<a href="https://example.com/number/{clean_number}" target="_blank" style="color: #3b82f6; text-decoration: underline;">{number}</a>'
        return link
    
    clickable_text = re.sub(pattern, replace_with_link, text)
    return clickable_text


# ==================== Advanced Analytics Class ====================

class AdvancedAnalytics:
    """Advanced statistical analysis and insights generation"""

    @staticmethod
    def calculate_percentage_change(old_value: float, new_value: float) -> float:
        """Calculate percentage change"""
        if old_value == 0:
            return float('inf') if new_value != 0 else 0
        return ((new_value - old_value) / abs(old_value)) * 100

    @staticmethod
    def detect_outliers(data: pd.Series, threshold: float = 3) -> Tuple[pd.Series, List]:
        clean_data = data.dropna()
        
        if len(clean_data) < 2:
            return pd.Series([False] * len(data), index=data.index), []
        
        z_scores = np.abs(stats.zscore(clean_data)) 
        outlier_mask_clean = z_scores > threshold
        outliers = clean_data[outlier_mask_clean].tolist()
        
        outlier_mask = pd.Series([False] * len(data), index=data.index)
        outlier_mask.loc[clean_data.index[outlier_mask_clean]] = True
        
        return outlier_mask, outliers

    @staticmethod
    def calculate_trend(data: pd.Series) -> Dict[str, Any]:
        """Calculate trend statistics"""
        if len(data) < 2:
            return {"trend": "insufficient_data", "slope": 0, "direction": "unknown"}
        
        x = np.arange(len(data))
        y = data.values
        
        valid_idx = ~np.isnan(y)
        if valid_idx.sum() < 2:
            return {"trend": "insufficient_data", "slope": 0, "direction": "unknown"}
        
        x_valid = x[valid_idx]
        y_valid = y[valid_idx]
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_valid, y_valid)
        
        direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable"
        strength = "strong" if abs(r_value) > 0.7 else "moderate" if abs(r_value) > 0.4 else "weak"
        
        return {
            "trend": f"{strength}_{direction}",
            "slope": slope,
            "r_squared": r_value**2,
            "direction": direction,
            "strength": strength
        }

    @staticmethod
    def generate_statistics(data: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Generate comprehensive statistics for a column"""
        if column not in data.columns:
            return {"error": f"Column '{column}' not found"}
        
        col_data = data[column]
        
        if pd.api.types.is_numeric_dtype(col_data):
            stats_dict = {
                "count": int(col_data.count()),
                "mean": float(col_data.mean()),
                "median": float(col_data.median()),
                "std": float(col_data.std()),
                "min": float(col_data.min()),
                "max": float(col_data.max()),
                "q25": float(col_data.quantile(0.25)),
                "q75": float(col_data.quantile(0.75)),
                "range": float(col_data.max() - col_data.min()),
                "cv": float(col_data.std() / col_data.mean() * 100) if col_data.mean() != 0 else 0
            }
            
            _, outliers = AdvancedAnalytics.detect_outliers(col_data)
            stats_dict["outliers"] = outliers
            stats_dict["outlier_count"] = len(outliers)
            
            return stats_dict
        else:
            value_counts = col_data.value_counts()
            return {
                "count": int(col_data.count()),
                "unique": int(col_data.nunique()),
                "top_value": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "top_count": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                "distribution": value_counts.head(10).to_dict()
            }

    @staticmethod
    def compare_groups(data: pd.DataFrame, group_col: str, value_col: str) -> Dict[str, Any]:
        """Compare groups and calculate differences"""
        if group_col not in data.columns or value_col not in data.columns:
            return {"error": "Columns not found"}
        
        grouped = data.groupby(group_col)[value_col].agg(['mean', 'sum', 'count', 'std']).round(2)
        
        comparisons = {}
        groups = grouped.index.tolist()
        
        for i, group1 in enumerate(groups):
            for group2 in groups[i+1:]:
                diff = grouped.loc[group1, 'mean'] - grouped.loc[group2, 'mean']
                pct_diff = AdvancedAnalytics.calculate_percentage_change(
                    grouped.loc[group2, 'mean'],
                    grouped.loc[group1, 'mean']
                )
                
                comparisons[f"{group1}_vs_{group2}"] = {
                    "difference": float(diff),
                    "percentage_difference": float(pct_diff),
                    "group1_mean": float(grouped.loc[group1, 'mean']),
                    "group2_mean": float(grouped.loc[group2, 'mean'])
                }
        
        return {
            "group_statistics": grouped.to_dict('index'),
            "comparisons": comparisons
        }


# ==================== Enhanced RAG System ====================

class EnhancedFacilGoRAG:
    """Enhanced RAG system with comprehensive analytics and multi-file support"""
    
    def __init__(self, groq_client):
        self.groq_client = groq_client
        self.dataframes = {}
        self.all_data = None
        self.collection = None
        self.conversation_history = []
        self.analytics = AdvancedAnalytics()
    
    def load_multiple_csvs(self, uploaded_files: List) -> bool:
        """Load multiple CSV files from Streamlit uploader"""
        loaded_count = 0
        
        for file in uploaded_files:
            try:
                df = pd.read_csv(file)
                df['_source_file'] = file.name
                self.dataframes[file.name] = df
                loaded_count += 1
            except Exception as e:
                st.error(f"Error loading {file.name}: {str(e)}")
                continue
        
        if loaded_count == 0:
            return False
        
        self.all_data = pd.concat(self.dataframes.values(), ignore_index=True)
        return True
    
    def get_data_summary(self) -> str:
        """Get summary of all loaded data"""
        if self.all_data is None:
            return "No data loaded"
        
        summary = f"""
MULTI-FILE DATA SUMMARY
{'='*60}

Total Files Loaded: {len(self.dataframes)}
Files: {', '.join(self.dataframes.keys())}

Combined Dataset:
- Total Rows: {self.all_data.shape[0]:,}
- Total Columns: {self.all_data.shape[1]}

Breakdown by File:
"""
        for filename, df in self.dataframes.items():
            row_count = len(df)
            pct = (row_count / len(self.all_data)) * 100
            summary += f"\n  • {filename}: {row_count:,} rows ({pct:.1f}%)"
        
        cols = [c for c in self.all_data.columns if c != '_source_file']
        summary += f"\n\nAll Columns:\n  {', '.join(cols)}"
        
        return summary
    
    def create_vector_store(self) -> bool:
        """Create vector embeddings from all loaded data"""
        if self.all_data is None or self.all_data.empty:
            return False
        
        try:
            chroma_client = chromadb.Client()
            try:
                chroma_client.delete_collection("facilgo_data")
            except:
                pass
            
            embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            
            self.collection = chroma_client.create_collection(
                name="facilgo_data",
                embedding_function=embedding_function
            )
            
            documents = []
            metadatas = []
            ids = []
            
            for idx, row in self.all_data.iterrows():
                doc_text = " | ".join([
                    f"{col}: {val}" for col, val in row.items()
                    if pd.notna(val) and col != '_source_file'
                ])
                
                documents.append(doc_text)
                metadata = {
                    str(k): str(v) for k, v in row.to_dict().items()
                    if pd.notna(v)
                }
                metadatas.append(metadata)
                ids.append(f"doc_{idx}")
            
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i+batch_size]
                batch_meta = metadatas[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                
                self.collection.add(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids
                )
            
            return True
        
        except Exception as e:
            st.error(f"Error creating vector store: {str(e)}")
            return False
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Enhanced query analysis with multi-file support"""
        if self.all_data is None:
            return {"error": "No data loaded"}
        
        analysis_results = {
            "total_rows": len(self.all_data),
            "files_analyzed": list(self.dataframes.keys()),
            "file_breakdown": {}
        }
        
        for filename, df in self.dataframes.items():
            analysis_results["file_breakdown"][filename] = {
                "rows": len(df),
                "percentage": (len(df) / len(self.all_data)) * 100
            }
        
        numeric_cols = self.all_data.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            stats = {}
            for col in numeric_cols[:5]:
                stats[col] = self.analytics.generate_statistics(self.all_data, col)
            analysis_results["numeric_statistics"] = stats
        
        return analysis_results
    
    def chat(self, query: str) -> str:
        """Enhanced chat with multi-file awareness and comprehensive analytics"""
        if self.collection is None:
            return "Please load and process CSV files first"
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=10
            )
            
            context_docs = results['documents'][0] if results['documents'] else []
            context_metadata = results['metadatas'][0] if results['metadatas'] else []
            
            source_files = set()
            for meta in context_metadata:
                if '_source_file' in meta:
                    source_files.add(meta['_source_file'])
            
            analysis = self.analyze_query(query)
            conversation_context = "\n".join(self.conversation_history[-6:]) if self.conversation_history else ""
            
            system_prompt = f"""You are an expert data analyst for FacilGo AI Analytics with access to MULTIPLE data files.

AVAILABLE DATA FILES:
{', '.join(self.dataframes.keys())}

TOTAL DATASET: {len(self.all_data):,} rows across {len(self.dataframes)} file(s)

FILE BREAKDOWN:
{chr(10).join([f'• {name}: {len(df):,} rows ({len(df)/len(self.all_data)*100:.1f}%)' for name, df in self.dataframes.items()])}

RELEVANT CONTEXT FROM FILES:
{chr(10).join([f'[Source: {meta.get("_source_file", "Unknown")}] {doc}' for doc, meta in zip(context_docs[:5], context_metadata[:5])])}

QUERY ANALYSIS:
{json.dumps(analysis, indent=2, default=str)}

INSTRUCTIONS:
1. Analyze the data thoroughly to answer the user's question
2. Provide ONLY a direct, concise answer in 1-3 sentences
3. Include specific numbers
4. Do NOT include sections, bullet points, or detailed breakdowns
5. Do NOT include headers like "Final Answer", "Concise Interpretation", etc.
6. Start directly with the answer
7.Answer those questions whose answers are in the document itself so if not just say there is no source for this.


USER QUESTION: {query}

Answer directly and concisely:"""
            
            if conversation_context:
                system_prompt += f"\n\nPREVIOUS CONVERSATION:\n{conversation_context}"
            
            response = self.groq_client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.3
            )
            
            ai_response = response.choices[0].message.content
            
            self.conversation_history.append(f"User: {query}")
            self.conversation_history.append(f"AI: {ai_response}")
            
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            return ai_response
        
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    def reset_conversation(self):
        """Reset conversation history"""
        self.conversation_history = []


# ==================== Streamlit App ====================

def initialize_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False


def main():
    initialize_session_state()
    
    # Header
    st.markdown("""
        <div class="chat-header">
            <h1>🤖 FacilGo AI Analytics Chatbot</h1>
            <p>Your intelligent assistant for data analysis and insights</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            value=os.getenv("GROQ_API_KEY", ""),
            help="Enter your Groq API key"
        )
        
        st.divider()
        
        # File upload
        st.header("📁 Upload Data")
        uploaded_files = st.file_uploader(
            "Upload CSV files",
            type=['csv'],
            accept_multiple_files=True,
            help="Upload one or more CSV files to analyze"
        )
        
        if uploaded_files and groq_api_key:
            if st.button("🚀 Load & Index Data", type="primary", use_container_width=True):
                with st.spinner("Processing data..."):
                    try:
                        # Initialize
                        groq_client = Groq(api_key=groq_api_key)
                        rag_system = EnhancedFacilGoRAG(groq_client)
                        
                        # Load files
                        if rag_system.load_multiple_csvs(uploaded_files):
                            st.success(f"✅ Loaded {len(rag_system.dataframes)} file(s)")
                            
                            # Create vector store
                            if rag_system.create_vector_store():
                                st.success("✅ Vector store created successfully")
                                
                                # Store in session
                                st.session_state.rag_system = rag_system
                                st.session_state.data_loaded = True
                                
                                # Show summary
                                with st.expander("📊 Data Summary"):
                                    st.text(rag_system.get_data_summary())
                            else:
                                st.error("Failed to create vector store")
                        else:
                            st.error("Failed to load files")
                    
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        
        st.divider()
        
        # Sample questions
        st.header("💡 Sample Questions")
        st.markdown("""
        - Give me a comprehensive overview
        - What are the top categories?
        - Show me trends over time
        - Identify anomalies or outliers
        - Compare performance metrics
        - Which action items have highest Emergency + Urgent volume?
        """)
        
        st.divider()
        
        # Reset
        if st.button("🔄 Reset Conversation", use_container_width=True):
            if st.session_state.rag_system:
                st.session_state.rag_system.reset_conversation()
            st.session_state.messages = []
            st.rerun()
    
    # Main chat
    if not st.session_state.data_loaded:
        st.info("👈 Please upload CSV files and click 'Load & Index Data' to begin")
        
        st.markdown("""
        ### Welcome to FacilGo AI Analytics! 🎉
        
        This intelligent chatbot helps you:
        - 📊 Analyze your data with advanced statistics
        - 📈 Identify trends and patterns
        - 🔍 Detect anomalies and outliers
        - 💡 Get actionable insights
        - 🎯 Compare metrics across datasets
        
        **Getting Started:**
        1. Enter your Groq API key in the sidebar
        2. Upload your CSV files
        3. Click "Load & Index Data"
        4. Start asking questions!
        """)
    
    else:
        # Display messages
        # Display messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    # Make numbers clickable in assistant responses
                    clickable_content = make_numbers_clickable(message["content"])
                    st.markdown(clickable_content, unsafe_allow_html=True)
                else:
                    st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask me anything about your data..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    response = st.session_state.rag_system.chat(prompt)
                    # Make numbers clickable
                    clickable_response = make_numbers_clickable(response)
                    st.markdown(clickable_response, unsafe_allow_html=True)
            
            # Add assistant message
            st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()