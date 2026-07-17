# 📚 Book Recommendation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production--Ready-success.svg)

**An AI-Powered Book Recommendation Platform**

[Features](#-features) • [Architecture](#-architecture) • [Installation](#-installation) • [Usage](#-usage) • [Demo](#-demo)

</div>

---

## 🎯 Project Overview

The Book Recommendation System is a production-ready, end-to-end Machine Learning application that provides intelligent book recommendations using multiple recommendation strategies. Built with a modern, responsive UI inspired by platforms like Goodreads, Amazon Kindle, and Netflix, this system demonstrates advanced ML techniques including collaborative filtering, content-based filtering, and hybrid approaches.

### 🌟 Key Highlights

- **Multiple Recommendation Algorithms**: Popularity-based, Content-based, Collaborative Filtering, and Hybrid
- **Modern UI/UX**: Streamlit-based interface with dark theme, smooth animations, and responsive design
- **Interactive Visualizations**: Plotly charts for data exploration and analytics
- **Model Evaluation**: Comprehensive metrics including RMSE, MAE, Precision@K, Recall@K, and NDCG
- **Production-Ready**: Clean architecture, logging, error handling, and model persistence
- **Portfolio-Ready**: Suitable for GitHub showcase, placement interviews, and resume demonstration

---

## ✨ Features

### 🤖 Recommendation Strategies

1. **Popularity-Based Recommendation**
   - Recommends books based on weighted ratings and popularity scores
   - Bayesian average for fair ranking
   - Filter by author, publisher, year, and year ranges

2. **Content-Based Recommendation**
   - TF-IDF vectorization for feature extraction
   - Cosine similarity for book matching
   - Author, publisher, and year-based features

3. **Collaborative Filtering**
   - SVD (Singular Value Decomposition)
   - KNN (K-Nearest Neighbors) with means
   - NMF (Non-negative Matrix Factorization)
   - User-based and item-based approaches

4. **Hybrid Recommendation**
   - Combines all strategies with configurable weights
   - Adaptive for new users (cold-start problem)
   - Strategy comparison and selection

### 📊 Application Pages

- **🏠 Dashboard**: System statistics, recent recommendations, quick actions
- **📚 Browse Books**: Explore collection with filters and pagination
- **🔍 Search Books**: Advanced search by title, author, or publisher
- **⭐ Popular Books**: Discover trending and highly-rated books
- **🤖 Recommend Books**: Get personalized recommendations
- **📊 Analytics**: Interactive charts and data visualizations
- **📈 Model Evaluation**: Compare algorithm performance
- **❤️ Favorites**: Save and manage favorite books
- **⚙️ Settings**: Configure system and manage models
- **ℹ️ About**: System information and documentation

### 🎨 UI/UX Features

- Modern dark theme with light mode toggle
- Gradient buttons and hover animations
- Responsive layout for all screen sizes
- Interactive charts with Plotly
- Toast notifications and loading states
- Professional typography and icons
- Smooth page transitions

---

## 🏗️ Architecture

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend                      │
│  (Dashboard, Search, Recommendations, Analytics, etc.)       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  BookRecommender Interface                   │
│         (Unified API for all recommendation strategies)       │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Popularity  │ │   Content    │ │ Collaborative │
│   Based      │ │    Based     │ │   Filtering  │
└──────────────┘ └──────────────┘ └──────────────┘
        │            │            │
        └────────────┼────────────┘
                     ▼
            ┌──────────────┐
            │    Hybrid    │
            │  Recommender │
            └──────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              Data Processing Pipeline                        │
│  DataLoader → Preprocessor → Feature Engineering → Stats     │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Data Storage                              │
│  Books.csv | Ratings.csv | Users.csv | Models | Charts      │
└─────────────────────────────────────────────────────────────┘
```

### Project Structure

```
book-recommendation-system/
├── app.py                          # Main Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
├── dataset/                        # Dataset directory
│   ├── Books.csv                   # Books dataset
│   ├── Ratings.csv                 # Ratings dataset
│   └── Users.csv                   # Users dataset
├── models/                         # Trained models
│   ├── popularity_model.pkl        # Popularity model
│   ├── content_model.pkl           # Content-based model
│   ├── collaborative_model.pkl     # Collaborative filtering model
│   └── hybrid_model.json           # Hybrid model config
├── outputs/                        # Output files
│   ├── charts/                     # Generated visualizations
│   ├── reports/                    # Evaluation reports
│   └── logs/                       # Application logs
├── assets/                         # Static assets
│   ├── logo/                       # Logo files
│   └── images/                     # Image files
├── notebooks/                      # Jupyter notebooks
└── src/                            # Source code
    ├── data_loader.py              # Data loading utilities
    ├── preprocessing.py            # Data preprocessing
    ├── recommender.py              # Main recommender interface
    ├── popularity.py               # Popularity-based recommendations
    ├── content_based.py            # Content-based recommendations
    ├── collaborative.py            # Collaborative filtering
    ├── hybrid.py                   # Hybrid recommendations
    ├── visualization.py            # Data visualization
    ├── evaluation.py               # Model evaluation
    ├── logger.py                   # Logging system
    └── utils.py                    # Utility functions
```

---

## 🛠️ Tech Stack

### Backend & ML

- **Python 3.12+**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning utilities
- **Surprise**: Collaborative filtering library
- **Joblib**: Model persistence

### Visualization

- **Matplotlib**: Static visualizations
- **Plotly**: Interactive charts
- **Seaborn**: Statistical visualizations

### Frontend

- **Streamlit**: Web application framework
- **streamlit-option-menu**: Navigation menu
- **streamlit-extras**: Additional Streamlit components
- **streamlit-lottie**: Lottie animations

### Utilities

- **Pillow**: Image processing
- **ReportLab**: PDF generation
- **Python-dotenv**: Environment variables
- **Cachetools**: Caching utilities

---

## 📦 Dataset

The system uses the Book Recommendation Dataset from Kaggle, containing:

- **Books.csv**: Book information (ISBN, title, author, publisher, year, image URLs)
- **Ratings.csv**: User ratings (User-ID, ISBN, Book-Rating)
- **Users.csv**: User information (User-ID, location, age)

### Dataset Statistics

- **Books**: ~270,000 books
- **Ratings**: ~1.1 million ratings
- **Users**: ~278,000 users
- **Rating Scale**: 1-10 (implicit ratings are 0)

### Automatic Loading

The system automatically loads the dataset if present in the `dataset/` directory. If no dataset is found, it creates sample data for demonstration purposes.

---

## 🚀 Installation

### Prerequisites

- Python 3.12 or higher
- pip (Python package manager)
- Git (optional, for cloning)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/book-recommendation-system.git
cd book-recommendation-system
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare Dataset

1. Download the Book Recommendation Dataset from Kaggle
2. Place the CSV files in the `dataset/` directory:
   - `Books.csv`
   - `Ratings.csv`
   - `Users.csv`

**Note**: The system will work with sample data if no dataset is provided.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

---

## 📖 Usage

### Getting Started

1. **Launch the Application**
   ```bash
   streamlit run app.py
   ```

2. **Initialize the System**
   - Click "🚀 Initialize System" in the sidebar
   - The system will load data and train models
   - Wait for initialization to complete

3. **Explore the Dashboard**
   - View system statistics
   - Check recent recommendations
   - Use quick actions to navigate

### Using Recommendations

#### Popularity-Based

1. Navigate to "⭐ Popular Books"
2. Select sorting metric (Weighted Rating, Mean Rating, Rating Count)
3. Choose number of recommendations
4. Click "🔄 Refresh" to load recommendations

#### Content-Based

1. Navigate to "🤖 Recommend Books"
2. Select "Content-Based" strategy
3. Enter an ISBN of a book you like
4. Click "🚀 Get Recommendations"

#### Collaborative Filtering

1. Navigate to "🤖 Recommend Books"
2. Select "Collaborative Filtering" strategy
3. Enter a User ID
4. Click "🚀 Get Recommendations"

#### Hybrid

1. Navigate to "🤖 Recommend Books"
2. Select "Hybrid" strategy
3. Optionally enter User ID and/or ISBN
4. Click "🚀 Get Recommendations"

### Searching Books

1. Navigate to "🔍 Search Books"
2. Enter search query
3. Select search field (Title, Author, Publisher)
4. Click "🔎 Search"
5. View results and take actions (Similar Books, Add to Favorites, Details)

### Managing Favorites

1. Navigate to "❤️ Favorites"
2. View your saved books
3. Remove books from favorites

### Viewing Analytics

1. Navigate to "📊 Analytics"
2. Select chart type
3. Click "📈 Generate Chart"
4. Explore interactive visualizations

### Evaluating Models

1. Navigate to "📈 Model Evaluation"
2. Click "🧪 Evaluate Collaborative Model"
3. View performance metrics (RMSE, MAE, Training Time, etc.)

### Settings

1. Navigate to "⚙️ Settings"
2. Save/Load trained models
3. Reinitialize the system
4. Clear favorites

---

## 🎨 Customization

### Color Palette

The application uses the following color palette (defined in `src/utils.py`):

```python
{
    'primary': '#2563EB',      # Blue
    'background': '#0F172A',   # Dark background
    'card': '#1E293B',         # Card background
    'success': '#22C55E',     # Green
    'warning': '#F59E0B',     # Orange
    'danger': '#EF4444',       # Red
    'text': '#F8FAFC',        # White text
    'text_secondary': '#94A3B8'  # Gray text
}
```

### Model Parameters

Adjust model parameters in the respective modules:

- **SVD**: `n_factors`, `n_epochs`, `lr_all`, `reg_all` (in `src/collaborative.py`)
- **KNN**: `k`, `sim_options` (in `src/collaborative.py`)
- **TF-IDF**: `max_features`, `ngram_range` (in `src/content_based.py`)
- **Hybrid Weights**: Adjust in `src/hybrid.py`

---

## 📊 Model Evaluation

### Metrics

- **RMSE (Root Mean Square Error)**: Measures average error magnitude
- **MAE (Mean Absolute Error)**: Measures average absolute error
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Measures ranking quality
- **Coverage**: Percentage of catalog items recommended
- **Diversity**: Average pairwise dissimilarity

### Algorithm Comparison

The system provides built-in comparison of different algorithms based on:
- Accuracy metrics (RMSE, MAE)
- Ranking metrics (Precision@K, Recall@K, NDCG@K)
- Performance metrics (Training time, Prediction time)

---

## 🚢 Deployment

### Streamlit Community Cloud

1. Push code to GitHub
2. Create account at [share.streamlit.io](https://share.streamlit.io)
3. Connect repository
4. Deploy with one click

### Render

1. Create `requirements.txt` (already included)
2. Create `.streamlit/config.toml`:
   ```toml
   [server]
   port = 8501
   enableCORS = false
   enableXsrfProtection = false
   ```
3. Deploy to Render

### Docker (Optional)

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t book-recommendation-system .
docker run -p 8501:8501 book-recommendation-system
```

---

## 🧪 Testing

The system includes comprehensive error handling and logging. To test:

1. **Initialize System**: Verify data loading and model training
2. **Test Each Strategy**: Try all recommendation methods
3. **Test Search**: Verify search functionality
4. **Test Analytics**: Generate various charts
5. **Test Evaluation**: Run model evaluation
6. **Test Persistence**: Save and load models

---

## 📝 Future Scope

### Planned Features

- [ ] User authentication and personalization
- [ ] Social features (follow users, share recommendations)
- [ ] Book reviews and comments
- [ ] Reading progress tracking
- [ ] Book clubs and discussions
- [ ] Mobile app (React Native)
- [ ] API integration for external services
- [ ] Real-time recommendations with WebSocket
- [ ] Advanced NLP for book descriptions
- [ ] Image recognition for book covers

### Performance Improvements

- [ ] Caching layer (Redis)
- [ ] Database integration (PostgreSQL)
- [ ] Asynchronous processing (Celery)
- [ ] Model optimization and quantization
- [ ] Distributed computing (Dask, Ray)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Add docstrings
- Write clean, modular code
- Include error handling

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Your Name**

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Portfolio: [Your Portfolio](https://yourportfolio.com)

---

## 🙏 Acknowledgments

- Book Recommendation Dataset from Kaggle
- Surprise library for collaborative filtering
- Streamlit team for the amazing framework
- Open-source community

---

## 📞 Support

For issues, questions, or suggestions:

- Open an issue on GitHub
- Email: your.email@example.com
- Twitter: [@yourhandle](https://twitter.com/yourhandle)

---

## 🌟 Star History

If you find this project helpful, please consider giving it a star ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/book-recommendation-system&type=Date)](https://star-history.com/#yourusername/book-recommendation-system&Date)

---

<div align="center">

**Built with ❤️ for book lovers everywhere**

[⬆ Back to Top](#-book-recommendation-system)

</div>
