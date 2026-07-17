"""
Book Recommendation System - Main Streamlit Application
A production-ready AI-powered book recommendation platform.
"""

import streamlit as st
import pandas as pd
import numpy as np
from streamlit_option_menu import option_menu
from streamlit_extras.colored_header import colored_header
import plotly.graph_objects as go
import time
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.recommender import BookRecommender
from src.visualization import Visualizer
from src.evaluation import ModelEvaluator
from src.utils import Utils
from src.logger import get_logger

# Page configuration
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
def apply_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    :root {
        --primary: #2563EB;
        --background: #0F172A;
        --card: #1E293B;
        --success: #22C55E;
        --warning: #F59E0B;
        --danger: #EF4444;
        --text: #F8FAFC;
        --text-secondary: #94A3B8;
    }
    
    .stApp {
        background-color: var(--background);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: var(--card);
        border-right: 1px solid #334155;
    }
    
    [data-testid="stSidebar"] [data-testid="stSidebarNav"] {
        background-color: transparent;
    }
    
    /* Main content styling */
    .main {
        background-color: var(--background);
    }
    
    /* Card styling */
    .metric-card {
        background-color: var(--card);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px -2px rgba(0, 0, 0, 0.2);
    }
    
    /* Button styling */
    .stButton > button {
        background-color: var(--primary);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        font-weight: 500;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        background-color: #1D4ED8;
        transform: translateY(-1px);
    }
    
    /* Input styling */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select {
        background-color: var(--card);
        color: var(--text);
        border: 1px solid #334155;
        border-radius: 8px;
    }
    
    /* DataFrame styling */
    .dataframe {
        background-color: var(--card);
        border-radius: 8px;
        overflow: hidden;
    }
    
    .dataframe th {
        background-color: #334155;
        color: var(--text);
        font-weight: 600;
    }
    
    .dataframe td {
        color: var(--text);
        border-bottom: 1px solid #334155;
    }
    
    /* Plotly chart styling */
    .js-plotly-plot {
        background-color: var(--card);
        border-radius: 12px;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: var(--text);
        font-weight: 600;
    }
    
    /* Success message */
    .stSuccess {
        background-color: rgba(34, 197, 94, 0.1);
        border-left: 4px solid var(--success);
    }
    
    /* Info message */
    .stInfo {
        background-color: rgba(37, 99, 235, 0.1);
        border-left: 4px solid var(--primary);
    }
    
    /* Warning message */
    .stWarning {
        background-color: rgba(245, 158, 11, 0.1);
        border-left: 4px solid var(--warning);
    }
    
    /* Error message */
    .stError {
        background-color: rgba(239, 68, 68, 0.1);
        border-left: 4px solid var(--danger);
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--background);
    }
    
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }
    
    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .fade-in {
        animation: fadeIn 0.3s ease-in-out;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    if 'recommender' not in st.session_state:
        st.session_state.recommender = None
    if 'is_initialized' not in st.session_state:
        st.session_state.is_initialized = False
    if 'is_initializing' not in st.session_state:
        st.session_state.is_initializing = False
    if 'favorites' not in st.session_state:
        st.session_state.favorites = []
    if 'recent_recommendations' not in st.session_state:
        st.session_state.recent_recommendations = []
    if 'dark_mode' not in st.session_state:
        st.session_state.dark_mode = True
    if 'page' not in st.session_state:
        st.session_state.page = 'Dashboard'

# Sidebar navigation
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align: center; padding: 20px 0;'>
            <h1 style='font-size: 2rem; margin: 0;'>📚</h1>
            <h2 style='font-size: 1.2rem; margin: 10px 0 0 0; color: #2563EB;'>BookRec</h2>
            <p style='color: #94A3B8; font-size: 0.9rem; margin: 5px 0 0 0;'>AI-Powered Recommendations</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Quick start guide
        if not st.session_state.is_initialized:
            st.markdown("""
            <div style='padding: 15px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155; margin: 15px 0;'>
                <p style='margin: 0; color: #F8FAFC; font-weight: 600; font-size: 0.9rem;'>🚀 Quick Start</p>
                <p style='margin: 5px 0 0 0; color: #94A3B8; font-size: 0.8rem;'>1. Click Initialize below</p>
                <p style='margin: 5px 0 0 0; color: #94A3B8; font-size: 0.8rem;'>2. Wait for system to load</p>
                <p style='margin: 5px 0 0 0; color: #94A3B8; font-size: 0.8rem;'>3. Start exploring books!</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        page = option_menu(
            menu_title=None,
            options=[
                "🏠 Dashboard",
                "🤖 Recommend Books",
                "⭐ Popular Books",
                "🔍 Search Books",
                "📚 Browse Books",
                "❤️ Favorites",
                "� Analytics",
                "⚙️ Settings",
                "ℹ️ About"
            ],
            icons=["house", "robot", "star", "search", "book", "heart", "graph-up", "gear", "info-circle"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0px", "background-color": "transparent"},
                "icon": {"color": "#F8FAFC", "font-size": "18px"},
                "nav-link": {
                    "color": "#94A3B8",
                    "font-size": "14px",
                    "margin": "5px",
                    "padding": "10px 15px",
                    "border-radius": "8px",
                    "transition": "all 0.2s"
                },
                "nav-link-selected": {
                    "background-color": "#2563EB",
                    "color": "#F8FAFC",
                    "font-weight": "600"
                }
            }
        )
        
        st.markdown("---")
        
        # System status
        if st.session_state.is_initialized and st.session_state.recommender:
            stats = st.session_state.recommender.get_statistics()
            st.markdown("### 📊 System Status")
            st.markdown(f"""
            <div style='padding: 10px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155;'>
                <p style='margin: 5px 0; color: #22C55E; font-size: 0.9rem;'>✓ System Online</p>
                <p style='margin: 5px 0; color: #94A3B8; font-size: 0.8rem;'>Books: {stats['total_books']:,}</p>
                <p style='margin: 5px 0; color: #94A3B8; font-size: 0.8rem;'>Users: {stats['total_users']:,}</p>
                <p style='margin: 5px 0; color: #94A3B8; font-size: 0.8rem;'>Ratings: {stats['total_ratings']:,}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("### 📊 System Status")
            st.markdown("""
            <div style='padding: 10px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155;'>
                <p style='margin: 5px 0; color: #F59E0B; font-size: 0.9rem;'>⚠ System Offline</p>
                <p style='margin: 5px 0; color: #94A3B8; font-size: 0.8rem;'>Click Initialize below</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Auto-initialize button (if not already initializing)
        if not st.session_state.is_initialized and not st.session_state.is_initializing:
            if st.button("🚀 Initialize System", use_container_width=True):
                st.session_state.is_initializing = True
                st.rerun()
        
        # Show initialization status
        if st.session_state.is_initializing:
            st.info("🔄 System is initializing... This will happen automatically on first run.")
    
    return page

# Initialize system
def initialize_system():
    try:
        # Step 1: Loading data
        with st.spinner("📚 Loading book data..."):
            time.sleep(0.5)
            recommender = BookRecommender()
            recommender.initialize()
        
        # Step 2: Training models
        with st.spinner("🤖 Training recommendation models..."):
            time.sleep(0.5)
            training_results = recommender.train_models()
        
        # Step 3: Complete
        st.session_state.recommender = recommender
        st.session_state.is_initialized = True
        st.session_state.is_initializing = False
        
        st.success("✅ System initialized successfully!")
        st.info("🎉 You can now explore books and get recommendations!")
        time.sleep(2)
        st.rerun()
    except Exception as e:
        st.session_state.is_initializing = False
        st.error(f"❌ Error initializing system: {str(e)}")

# Dashboard page
def render_dashboard():
    colored_header(
        label="📊 Dashboard",
        description="Overview of the book recommendation system",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ System is initializing... Please wait a moment.")
        return
    
    recommender = st.session_state.recommender
    stats = recommender.get_statistics()
    
    # Welcome message
    st.markdown("""
    <div style='padding: 20px; background-color: #1E293B; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px;'>
        <h3 style='margin-top: 0; color: #F8FAFC;'>🎉 Welcome to Book Recommendation System!</h3>
        <p style='color: #94A3B8; margin-bottom: 15px;'>Your AI-powered book recommendation platform is ready. Here's what you can do:</p>
        <ul style='color: #94A3B8; line-height: 1.8;'>
            <li>🔍 <strong>Search</strong> for books by title, author, or publisher</li>
            <li>⭐ <strong>Discover</strong> popular and trending books</li>
            <li>🤖 <strong>Get recommendations</strong> based on your preferences</li>
            <li>📊 <strong>Explore</strong> analytics and insights</li>
            <li>❤️ <strong>Save</strong> your favorite books</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Statistics cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <h3 style='margin: 0; font-size: 2rem;'>📚</h3>
            <p style='margin: 10px 0; color: #94A3B8; font-size: 0.9rem;'>Total Books</p>
            <p style='margin: 0; font-size: 1.8rem; font-weight: 600; color: #2563EB;'>{stats['total_books']:,}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='metric-card'>
            <h3 style='margin: 0; font-size: 2rem;'>👥</h3>
            <p style='margin: 10px 0; color: #94A3B8; font-size: 0.9rem;'>Total Users</p>
            <p style='margin: 0; font-size: 1.8rem; font-weight: 600; color: #22C55E;'>{stats['total_users']:,}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='metric-card'>
            <h3 style='margin: 0; font-size: 2rem;'>⭐</h3>
            <p style='margin: 10px 0; color: #94A3B8; font-size: 0.9rem;'>Total Ratings</p>
            <p style='margin: 0; font-size: 1.8rem; font-weight: 600; color: #F59E0B;'>{stats['total_ratings']:,}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_rating = stats.get('average_rating', 0)
        st.markdown(f"""
        <div class='metric-card'>
            <h3 style='margin: 0; font-size: 2rem;'>📊</h3>
            <p style='margin: 10px 0; color: #94A3B8; font-size: 0.9rem;'>Average Rating</p>
            <p style='margin: 0; font-size: 1.8rem; font-weight: 600; color: #EF4444;'>{avg_rating:.2f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Recent recommendations
    st.subheader("🤖 Recent Recommendations")
    if st.session_state.recent_recommendations:
        for rec in st.session_state.recent_recommendations[:5]:
            st.markdown(f"""
            <div style='padding: 15px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155; margin-bottom: 10px;'>
                <p style='margin: 0; font-weight: 600; color: #F8FAFC;'>{rec['title']}</p>
                <p style='margin: 5px 0 0 0; color: #94A3B8; font-size: 0.9rem;'>{rec['author']}</p>
                <p style='margin: 5px 0 0 0; color: #2563EB; font-size: 0.8rem;'>Strategy: {rec['strategy']}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No recent recommendations. Start exploring books!")
    
    st.markdown("---")
    
    # Quick actions
    st.subheader("⚡ Quick Actions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔍 Search Books", use_container_width=True):
            st.session_state.page = "🔍 Search Books"
            st.rerun()
    
    with col2:
        if st.button("⭐ Popular Books", use_container_width=True):
            st.session_state.page = "⭐ Popular Books"
            st.rerun()
    
    with col3:
        if st.button("🤖 Get Recommendations", use_container_width=True):
            st.session_state.page = "🤖 Recommend Books"
            st.rerun()

# Browse Books page
def render_browse_books():
    colored_header(
        label="📚 Browse Books",
        description="Explore the book collection",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ Please initialize the system first from the sidebar.")
        return
    
    recommender = st.session_state.recommender
    books_df = recommender.books_df
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        search_author = st.text_input("Filter by Author")
    
    with col2:
        search_publisher = st.text_input("Filter by Publisher")
    
    with col3:
        year_range = st.slider("Year Range", 1800, 2024, (1900, 2024))
    
    # Apply filters
    filtered_books = books_df.copy()
    
    if search_author:
        filtered_books = filtered_books[
            filtered_books['Book-Author'].str.contains(search_author, case=False, na=False)
        ]
    
    if search_publisher:
        filtered_books = filtered_books[
            filtered_books['Publisher'].str.contains(search_publisher, case=False, na=False)
        ]
    
    filtered_books = filtered_books[
        (filtered_books['Year-Of-Publication'] >= year_range[0]) &
        (filtered_books['Year-Of-Publication'] <= year_range[1])
    ]
    
    # Pagination
    items_per_page = 20
    total_items = len(filtered_books)
    total_pages = (total_items + items_per_page - 1) // items_per_page
    
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
    
    start_idx = (page_num - 1) * items_per_page
    end_idx = start_idx + items_per_page
    
    paginated_books = filtered_books.iloc[start_idx:end_idx]
    
    # Display books
    st.markdown(f"Showing {len(paginated_books)} of {total_items} books")
    
    for idx, book in paginated_books.iterrows():
        with st.expander(f"{book['Book-Title']} - {book['Book-Author']}"):
            col1, col2 = st.columns([1, 3])
            
            with col1:
                # Placeholder for book cover
                st.markdown(f"""
                <div style='width: 100px; height: 150px; background-color: #334155; border-radius: 8px; display: flex; align-items: center; justify-content: center;'>
                    <span style='font-size: 2rem;'>📖</span>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"**Title:** {book['Book-Title']}")
                st.markdown(f"**Author:** {book['Book-Author']}")
                st.markdown(f"**Publisher:** {book['Publisher']}")
                st.markdown(f"**Year:** {book['Year-Of-Publication']}")
                
                # Add to favorites button
                if st.button(f"❤️ Add to Favorites", key=f"fav_{idx}"):
                    add_to_favorites(book)

# Search Books page
def render_search_books():
    colored_header(
        label="🔍 Search Books",
        description="Find books by title, author, or publisher",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ System is initializing... Please wait a moment.")
        return
    
    recommender = st.session_state.recommender
    
    st.info("💡 Type anything to search - it's that simple!")
    
    # Simple search interface
    search_query = st.text_input("🔎 Search", placeholder="Enter book title, author, or publisher...", value="")
    
    # Auto-search when user types (with a search button for clarity)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        search_by = st.selectbox("Search By", ["Title", "Author", "Publisher"], index=0)
    
    with col2:
        n_results = st.slider("Results", 5, 50, 20)
    
    with col3:
        search_button = st.button("� Search", use_container_width=True)
    
    if search_query and (search_button or len(search_query) > 2):
        with st.spinner("Searching..."):
            search_by_lower = search_by.lower()
            results = recommender.search_books(search_query, search_by_lower, n=n_results)
            
            if not results.empty:
                st.success(f"✅ Found {len(results)} books matching '{search_query}'")
                
                for idx, book in results.iterrows():
                    with st.expander(f"{book['Book-Title']} - {book['Book-Author']}"):
                        st.markdown(f"**Title:** {book['Book-Title']}")
                        st.markdown(f"**Author:** {book['Book-Author']}")
                        st.markdown(f"**Publisher:** {book['Publisher']}")
                        st.markdown(f"**Year:** {book['Year-Of-Publication']}")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            if st.button(f"🤖 Similar Books", key=f"similar_{idx}"):
                                show_similar_books(book['ISBN'])
                        
                        with col2:
                            if st.button(f"❤️ Add to Favorites", key=f"search_fav_{idx}"):
                                add_to_favorites(book)
                        
                        with col3:
                            if st.button(f"📋 Details", key=f"details_{idx}"):
                                show_book_details(book['ISBN'])
            else:
                st.warning(f"😕 No books found matching '{search_query}'. Try a different search term!")
    elif not search_query:
        st.info("👆 Start typing to search for books!")

# Popular Books page
def render_popular_books():
    colored_header(
        label="⭐ Popular Books",
        description="Discover the most popular books",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ System is initializing... Please wait a moment.")
        return
    
    recommender = st.session_state.recommender
    
    st.info("💡 These books are automatically loaded based on ratings and popularity!")
    
    # Metric selector
    metric = st.selectbox(
        "Sort By",
        ["Weighted-Rating (Recommended)", "Mean-Rating", "Rating-Count"],
        index=0
    )
    
    n_books = st.slider("Number of Books", 5, 50, 20)
    
    # Auto-load on page visit
    with st.spinner("Loading popular books..."):
        popular_books = recommender.recommend_popular(n=n_books)
        
        if not popular_books.empty:
            st.success(f"✅ Found {len(popular_books)} popular books!")
            
            for idx, book in popular_books.iterrows():
                with st.expander(f"#{book['Rank']} - {book['Book-Title']}"):
                    st.markdown(f"**Title:** {book['Book-Title']}")
                    st.markdown(f"**Author:** {book['Book-Author']}")
                    st.markdown(f"**Publisher:** {book['Publisher']}")
                    st.markdown(f"**Year:** {book['Year-Of-Publication']}")
                    st.markdown(f"**Rating Count:** {book['Rating-Count']}")
                    st.markdown(f"**Mean Rating:** {book['Mean-Rating']:.2f}")
                    st.markdown(f"**Weighted Rating:** {book['Weighted-Rating']:.2f}")
                    st.markdown(f"**Confidence:** {book['Confidence']:.2%}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if st.button(f"❤️ Add to Favorites", key=f"pop_fav_{idx}"):
                            add_to_favorites(book)
                    
                    with col2:
                        if st.button(f"🤖 Similar Books", key=f"pop_similar_{idx}"):
                            show_similar_books(book['ISBN'])
        else:
            st.warning("No popular books available.")

# Recommend Books page
def render_recommend_books():
    colored_header(
        label="🤖 Recommend Books",
        description="Get personalized book recommendations",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ System is initializing... Please wait a moment.")
        return
    
    recommender = st.session_state.recommender
    
    # Simple mode toggle
    simple_mode = st.toggle("🎯 Simple Mode (Recommended)", value=True, help="Get recommendations with just one click!")
    
    if simple_mode:
        st.markdown("""
        <div style='padding: 20px; background-color: #1E293B; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px;'>
            <h3 style='margin-top: 0; color: #F8FAFC;'>🎯 Quick Recommendations</h3>
            <p style='color: #94A3B8; margin-bottom: 15px;'>Click any button below to get instant recommendations!</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("⭐ Popular Books", use_container_width=True, help="Get the most popular books"):
                with st.spinner("Finding popular books..."):
                    recommendations = recommender.recommend_popular(n=10)
                    display_recommendations(recommendations, "Popular")
        
        with col2:
            if st.button("🎲 Random Picks", use_container_width=True, help="Get random book suggestions"):
                with st.spinner("Finding random books..."):
                    # Get popular books and shuffle
                    recommendations = recommender.recommend_popular(n=50)
                    recommendations = recommendations.sample(n=min(10, len(recommendations)))
                    display_recommendations(recommendations, "Random")
        
        with col3:
            if st.button("🔥 Trending Now", use_container_width=True, help="Get trending books"):
                with st.spinner("Finding trending books..."):
                    recommendations = recommender.recommend_popular(n=10)
                    display_recommendations(recommendations, "Trending")
    
    else:
        # Advanced mode
        st.markdown("""
        <div style='padding: 20px; background-color: #1E293B; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px;'>
            <h3 style='margin-top: 0; color: #F8FAFC;'>⚙️ Advanced Options</h3>
            <p style='color: #94A3B8; margin-bottom: 15px;'>Customize your recommendation strategy</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Recommendation strategy selection
        strategy = st.selectbox(
            "Recommendation Strategy",
            ["Hybrid (Best Results)", "Popularity-Based", "Content-Based", "Collaborative Filtering"],
            index=0
        )
        
        st.markdown("---")
        
        if strategy == "Hybrid (Best Results)":
            st.subheader("🎯 Hybrid Recommendations")
            st.info("💡 Hybrid combines all strategies for the best results!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                user_id = st.number_input("User ID (optional)", min_value=1, value=1, help="Enter a user ID for personalized recommendations")
            
            with col2:
                isbn_input = st.text_input("ISBN (optional)", placeholder="Enter ISBN of a book you like", help="Leave empty for general recommendations")
            
            n_recs = st.slider("Number of Recommendations", 5, 30, 10)
            
            if st.button("🚀 Get Recommendations", use_container_width=True):
                with st.spinner("Generating recommendations..."):
                    recommendations = recommender.recommend_hybrid(
                        isbn=isbn_input if isbn_input else None,
                        user_id=user_id,
                        n=n_recs
                    )
                    
                    display_recommendations(recommendations, "Hybrid")
        
        elif strategy == "Popularity-Based":
            st.subheader("⭐ Popularity-Based Recommendations")
            st.info("💡 Get the highest-rated and most popular books!")
            
            n_recs = st.slider("Number of Recommendations", 5, 30, 10)
            
            if st.button("🚀 Get Recommendations", use_container_width=True):
                with st.spinner("Generating recommendations..."):
                    recommendations = recommender.recommend_popular(n=n_recs)
                    display_recommendations(recommendations, "Popularity-Based")
        
        elif strategy == "Content-Based":
            st.subheader("📖 Content-Based Recommendations")
            st.info("💡 Find books similar to one you like!")
            
            isbn_input = st.text_input("Enter ISBN", placeholder="Enter ISBN of a book you like")
            
            if isbn_input:
                # Show book details
                book_details = recommender.get_book_details(isbn_input)
                if book_details:
                    st.markdown(f"""
                    <div style='padding: 15px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155;'>
                        <p style='margin: 0; font-weight: 600; color: #F8FAFC;'>{book_details.get('Book-Title', 'Unknown')}</p>
                        <p style='margin: 5px 0 0 0; color: #94A3B8;'>{book_details.get('Book-Author', 'Unknown')}</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            n_recs = st.slider("Number of Recommendations", 5, 30, 10)
            
            if st.button("🚀 Get Recommendations", use_container_width=True):
                if isbn_input:
                    with st.spinner("Generating recommendations..."):
                        recommendations = recommender.recommend_similar(isbn_input, n=n_recs)
                        display_recommendations(recommendations, "Content-Based")
                else:
                    st.warning("Please enter an ISBN.")
        
        elif strategy == "Collaborative Filtering":
            st.subheader("👥 Collaborative Filtering Recommendations")
            st.info("💡 Get recommendations based on user preferences!")
            
            user_id = st.number_input("User ID", min_value=1, value=1, help="Enter a user ID")
            n_recs = st.slider("Number of Recommendations", 5, 30, 10)
            
            if st.button("🚀 Get Recommendations", use_container_width=True):
                with st.spinner("Generating recommendations..."):
                    recommendations = recommender.recommend_for_user(user_id, n=n_recs)
                    display_recommendations(recommendations, "Collaborative Filtering")

# Analytics page
def render_analytics():
    colored_header(
        label="📊 Analytics",
        description="Explore data visualizations and insights",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ Please initialize the system first from the sidebar.")
        return
    
    recommender = st.session_state.recommender
    visualizer = Visualizer()
    
    # Chart selection
    chart_type = st.selectbox(
        "Select Chart",
        [
            "Top Authors",
            "Top Publishers",
            "Books by Year",
            "Rating Distribution",
            "Most Rated Books",
            "Top Books by Rating",
            "User Activity",
            "Genre Distribution"
        ]
    )
    
    if st.button("📈 Generate Chart", use_container_width=True):
        with st.spinner("Generating chart..."):
            try:
                if chart_type == "Top Authors":
                    fig = visualizer.plot_top_authors(recommender.books_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Top Publishers":
                    fig = visualizer.plot_top_publishers(recommender.books_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Books by Year":
                    fig = visualizer.plot_books_by_year(recommender.books_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Rating Distribution":
                    fig = visualizer.plot_rating_distribution(recommender.ratings_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Most Rated Books":
                    fig = visualizer.plot_most_rated_books(recommender.book_stats, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Top Books by Rating":
                    fig = visualizer.plot_top_books_by_rating(recommender.book_stats, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "User Activity":
                    fig = visualizer.plot_user_activity(recommender.ratings_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                elif chart_type == "Genre Distribution":
                    fig = visualizer.plot_genre_distribution(recommender.books_df, save=False)
                    st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error generating chart: {str(e)}")

# Model Evaluation page
def render_model_evaluation():
    colored_header(
        label="📈 Model Evaluation",
        description="Compare and evaluate recommendation models",
        color_name="blue-70"
    )
    
    if not st.session_state.is_initialized:
        st.warning("⚠️ Please initialize the system first from the sidebar.")
        return
    
    recommender = st.session_state.recommender
    evaluator = ModelEvaluator()
    
    st.subheader("🔬 Model Performance Metrics")
    
    # Evaluate collaborative model
    if st.button("🧪 Evaluate Collaborative Model", use_container_width=True):
        with st.spinner("Evaluating collaborative filtering model..."):
            try:
                metrics = evaluator.evaluate_collaborative_model(
                    recommender.collaborative_recommender
                )
                
                if 'error' not in metrics:
                    st.success("✅ Evaluation completed!")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("RMSE", f"{metrics['RMSE']['mean']:.4f}")
                    
                    with col2:
                        st.metric("MAE", f"{metrics['MAE']['mean']:.4f}")
                    
                    st.metric("Training Time", f"{metrics['fit_time']:.2f}s")
                    st.metric("Prediction Time", f"{metrics['test_time']:.2f}s")
                else:
                    st.error(f"Error: {metrics['error']}")
            except Exception as e:
                st.error(f"Error evaluating model: {str(e)}")
    
    st.markdown("---")
    
    st.subheader("📊 Model Comparison")
    
    st.info("Model comparison requires evaluation results from multiple models. Run individual evaluations first.")
    
    st.markdown("---")
    
    st.subheader("📝 Evaluation Metrics Explanation")
    
    st.markdown("""
    <div style='padding: 20px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155;'>
        <p style='margin: 10px 0; color: #F8FAFC;'><strong>RMSE (Root Mean Square Error):</strong> Measures the average magnitude of error. Lower is better.</p>
        <p style='margin: 10px 0; color: #F8FAFC;'><strong>MAE (Mean Absolute Error):</strong> Measures the average absolute error. Lower is better.</p>
        <p style='margin: 10px 0; color: #F8FAFC;'><strong>Precision@K:</strong> Fraction of recommended items that are relevant. Higher is better.</p>
        <p style='margin: 10px 0; color: #F8FAFC;'><strong>Recall@K:</strong> Fraction of relevant items that are recommended. Higher is better.</p>
        <p style='margin: 10px 0; color: #F8FAFC;'><strong>NDCG@K:</strong> Measures ranking quality. Higher is better.</p>
    </div>
    """, unsafe_allow_html=True)

# Favorites page
def render_favorites():
    colored_header(
        label="❤️ Favorites",
        description="Your saved books",
        color_name="blue-70"
    )
    
    if not st.session_state.favorites:
        st.info("No favorites yet. Start exploring and add books to your favorites!")
        return
    
    st.markdown(f"You have {len(st.session_state.favorites)} favorite books.")
    
    for idx, book in enumerate(st.session_state.favorites):
        with st.expander(f"{book['Book-Title']} - {book['Book-Author']}"):
            st.markdown(f"**Title:** {book['Book-Title']}")
            st.markdown(f"**Author:** {book['Book-Author']}")
            st.markdown(f"**Publisher:** {book['Publisher']}")
            
            if st.button(f"🗑️ Remove", key=f"remove_fav_{idx}"):
                st.session_state.favorites.pop(idx)
                st.rerun()

# Settings page
def render_settings():
    colored_header(
        label="⚙️ Settings",
        description="Configure application settings",
        color_name="blue-70"
    )
    
    st.subheader("🎨 Appearance")
    
    dark_mode = st.toggle("Dark Mode", value=st.session_state.dark_mode)
    st.session_state.dark_mode = dark_mode
    
    st.markdown("---")
    
    st.subheader("💾 Data Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("💾 Save Models", use_container_width=True):
            if st.session_state.is_initialized:
                with st.spinner("Saving models..."):
                    st.session_state.recommender.save_models()
                    st.success("✅ Models saved successfully!")
            else:
                st.warning("⚠️ Please initialize the system first.")
    
    with col2:
        if st.button("📂 Load Models", use_container_width=True):
            with st.spinner("Loading models..."):
                try:
                    recommender = BookRecommender()
                    recommender.load_models()
                    st.session_state.recommender = recommender
                    st.session_state.is_initialized = True
                    st.success("✅ Models loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading models: {str(e)}")
    
    st.markdown("---")
    
    st.subheader("🔄 System")
    
    if st.button("🔄 Reinitialize System", use_container_width=True):
        st.session_state.is_initialized = False
        st.session_state.recommender = None
        st.rerun()
    
    if st.button("🗑️ Clear Favorites", use_container_width=True):
        st.session_state.favorites = []
        st.success("✅ Favorites cleared!")

# About page
def render_about():
    colored_header(
        label="ℹ️ About",
        description="Information about the Book Recommendation System",
        color_name="blue-70"
    )
    
    st.markdown("""
    <div style='padding: 30px; background-color: #1E293B; border-radius: 12px; border: 1px solid #334155;'>
        <h2 style='margin-top: 0;'>📚 Book Recommendation System</h2>
        <p style='color: #94A3B8; font-size: 1.1rem; margin-bottom: 20px;'>
            An AI-powered book recommendation platform using multiple recommendation strategies.
        </p>
        
        <h3 style='color: #F8FAFC;'>Features</h3>
        <ul style='color: #94A3B8; line-height: 1.8;'>
            <li>🤖 Multiple recommendation algorithms (Popularity, Content-Based, Collaborative, Hybrid)</li>
            <li>🔍 Advanced book search and filtering</li>
            <li>📊 Interactive data visualizations</li>
            <li>📈 Model evaluation and comparison</li>
            <li>❤️ Personal favorites collection</li>
            <li>🎨 Modern, responsive UI design</li>
        </ul>
        
        <h3 style='color: #F8FAFC; margin-top: 30px;'>Tech Stack</h3>
        <ul style='color: #94A3B8; line-height: 1.8;'>
            <li><strong>Backend:</strong> Python, Pandas, NumPy, Scikit-learn</li>
            <li><strong>ML:</strong> Surprise (Collaborative Filtering), TF-IDF, Cosine Similarity</li>
            <li><strong>Frontend:</strong> Streamlit</li>
            <li><strong>Visualization:</strong> Plotly, Matplotlib</li>
        </ul>
        
        <h3 style='color: #F8FAFC; margin-top: 30px;'>Recommendation Strategies</h3>
        <ul style='color: #94A3B8; line-height: 1.8;'>
            <li><strong>Popularity-Based:</strong> Recommends highly-rated books</li>
            <li><strong>Content-Based:</strong> Uses TF-IDF and cosine similarity</li>
            <li><strong>Collaborative Filtering:</strong> Uses SVD and KNN algorithms</li>
            <li><strong>Hybrid:</strong> Combines all strategies for best results</li>
        </ul>
        
        <p style='color: #94A3B8; margin-top: 30px; font-style: italic;'>
            Built with ❤️ for book lovers everywhere.
        </p>
    </div>
    """, unsafe_allow_html=True)

# Helper functions
def display_recommendations(recommendations, strategy):
    """Display recommendations in a formatted way."""
    if recommendations is None or recommendations.empty:
        st.warning("No recommendations generated.")
        return
    
    st.success(f"✅ Generated {len(recommendations)} recommendations using {strategy}")
    
    for idx, book in recommendations.iterrows():
        with st.expander(f"#{book.get('Rank', idx + 1)} - {book['Book-Title']}"):
            st.markdown(f"**Title:** {book['Book-Title']}")
            st.markdown(f"**Author:** {book['Book-Author']}")
            st.markdown(f"**Publisher:** {book['Publisher']}")
            st.markdown(f"**Year:** {book['Year-Of-Publication']}")
            
            if 'Predicted-Rating' in book:
                st.markdown(f"**Predicted Rating:** {book['Predicted-Rating']:.2f}")
            
            if 'Similarity-Score' in book:
                st.markdown(f"**Similarity Score:** {book['Similarity-Score']:.4f}")
            
            if 'Weighted-Rating' in book:
                st.markdown(f"**Weighted Rating:** {book['Weighted-Rating']:.2f}")
            
            if 'Confidence' in book:
                st.markdown(f"**Confidence:** {book['Confidence']:.2%}")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button(f"❤️ Add to Favorites", key=f"rec_fav_{idx}"):
                    add_to_favorites(book)
            
            with col2:
                if st.button(f"🤖 Similar Books", key=f"rec_similar_{idx}"):
                    show_similar_books(book['ISBN'])
            
            with col3:
                if st.button(f"📋 Details", key=f"rec_details_{idx}"):
                    show_book_details(book['ISBN'])
    
    # Add to recent recommendations
    if not recommendations.empty:
        top_book = recommendations.iloc[0]
        st.session_state.recent_recommendations.insert(0, {
            'title': top_book['Book-Title'],
            'author': top_book['Book-Author'],
            'strategy': strategy
        })
        st.session_state.recent_recommendations = st.session_state.recent_recommendations[:10]

def add_to_favorites(book):
    """Add a book to favorites."""
    book_dict = book.to_dict() if hasattr(book, 'to_dict') else book
    st.session_state.favorites.append(book_dict)
    st.success("✅ Added to favorites!")

def show_similar_books(isbn):
    """Show similar books for a given ISBN."""
    if st.session_state.is_initialized:
        with st.spinner("Finding similar books..."):
            similar_books = st.session_state.recommender.recommend_similar(isbn, n=10)
            display_recommendations(similar_books, "Content-Based")

def show_book_details(isbn):
    """Show detailed information about a book."""
    if st.session_state.is_initialized:
        details = st.session_state.recommender.get_book_details(isbn)
        if details:
            st.markdown(f"""
            <div style='padding: 20px; background-color: #1E293B; border-radius: 8px; border: 1px solid #334155;'>
                <h3 style='margin-top: 0; color: #F8FAFC;'>{details.get('Book-Title', 'Unknown')}</h3>
                <p style='color: #94A3B8;'><strong>Author:</strong> {details.get('Book-Author', 'Unknown')}</p>
                <p style='color: #94A3B8;'><strong>Publisher:</strong> {details.get('Publisher', 'Unknown')}</p>
                <p style='color: #94A3B8;'><strong>Year:</strong> {details.get('Year-Of-Publication', 'Unknown')}</p>
                {'<p style="color: #94A3B8;"><strong>Rating Count:</strong> ' + str(int(details.get('Rating-Count', 0))) + '</p>' if 'Rating-Count' in details else ''}
                {'<p style="color: #94A3B8;"><strong>Mean Rating:</strong> ' + str(details.get('Mean-Rating', 0)) + '</p>' if 'Mean-Rating' in details else ''}
                {'<p style="color: #94A3B8;"><strong>Weighted Rating:</strong> ' + str(details.get('Weighted-Rating', 0)) + '</p>' if 'Weighted-Rating' in details else ''}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Book details not found.")

# Main app
def main():
    apply_custom_css()
    initialize_session_state()
    
    # Auto-initialize on first load
    if not st.session_state.is_initialized and not st.session_state.is_initializing:
        st.session_state.is_initializing = True
        initialize_system()
    
    page = render_sidebar()
    
    # Page routing
    if page == "🏠 Dashboard":
        render_dashboard()
    elif page == "🤖 Recommend Books":
        render_recommend_books()
    elif page == "⭐ Popular Books":
        render_popular_books()
    elif page == "🔍 Search Books":
        render_search_books()
    elif page == "📚 Browse Books":
        render_browse_books()
    elif page == "❤️ Favorites":
        render_favorites()
    elif page == "� Analytics":
        render_analytics()
    elif page == "⚙️ Settings":
        render_settings()
    elif page == "ℹ️ About":
        render_about()

if __name__ == "__main__":
    main()
