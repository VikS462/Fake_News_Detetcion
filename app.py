import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords', quiet=True)

@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def preprocess_text(content):
    port_stem = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if word not in stop_words]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

st.title("📰 Fake News Detection System")
st.markdown("### Analyze news articles to detect potential misinformation")

model, vectorizer = load_model()

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("#### Enter News Article Details")
    
    news_title = st.text_input("News Title", placeholder="Enter the headline or title of the news article...")
    
    news_text = st.text_area("News Content", height=200, 
                              placeholder="Paste the full text content of the news article here...")
    
    analyze_button = st.button("🔍 Analyze Article", type="primary", use_container_width=True)

with col2:
    st.markdown("#### About This Tool")
    st.info("""
    This tool uses machine learning to analyze news articles and predict whether they are likely to be real or fake.
    
    **How to use:**
    1. Enter the news title
    2. Paste the article content
    3. Click 'Analyze Article'
    
    **Note:** This is a prediction tool and should be used as one factor among many when evaluating news credibility.
    """)

if analyze_button:
    if news_title.strip() == "" or news_text.strip() == "":
        st.error("⚠️ Please enter both the news title and content to analyze.")
    else:
        with st.spinner("Analyzing the article..."):
            combined_content = news_title + ' ' + news_text
            
            processed_content = preprocess_text(combined_content)
            
            vectorized_content = vectorizer.transform([processed_content])
            
            prediction = model.predict(vectorized_content)[0]
            prediction_proba = model.predict_proba(vectorized_content)[0]
            
            confidence = max(prediction_proba) * 100
            
        st.markdown("---")
        st.markdown("### 📊 Analysis Results")
        
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            if prediction == 1:
                st.success("### ✅ REAL NEWS")
                st.markdown("The article appears to be **legitimate news**.")
            else:
                st.error("### ⚠️ FAKE NEWS")
                st.markdown("The article may contain **misinformation or fake content**.")
        
        with result_col2:
            st.metric("Confidence Level", f"{confidence:.1f}%")
            
            st.progress(confidence / 100)
        
        st.markdown("---")
        
        with st.expander("📈 Detailed Analysis"):
            st.markdown("#### Prediction Probabilities")
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.metric("Real News Probability", f"{prediction_proba[1]*100:.2f}%")
            
            with col_b:
                st.metric("Fake News Probability", f"{prediction_proba[0]*100:.2f}%")
            
            st.markdown("#### Article Statistics")
            word_count = len(news_text.split())
            char_count = len(news_text)
            
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            with stat_col1:
                st.metric("Word Count", word_count)
            with stat_col2:
                st.metric("Character Count", char_count)
            with stat_col3:
                st.metric("Title Length", len(news_title.split()))

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>Fake News Detection System | Powered by Machine Learning</small>
</div>
""", unsafe_allow_html=True)
