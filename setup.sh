mkdir -p ~/.streamlit/

# Configure Streamlit for Render
echo "\
[server]\n\
headless = true\n\
enableCORS = false\n\
port = $PORT\n\
" > ~/.streamlit/config.toml

# Download required NLTK data
python -m nltk.downloader punkt
python -m nltk.downloader punkt_tab
python -m nltk.downloader stopwords
python -m nltk.downloader wordnet
