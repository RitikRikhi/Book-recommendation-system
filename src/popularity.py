"""
Popularity-based recommendation module for the Book Recommendation System.
Recommends books based on their popularity metrics.
"""

import pandas as pd
from typing import List, Dict, Optional, Tuple
from src.logger import get_logger
from src.utils import Utils


class PopularityRecommender:
    """
    A class to generate popularity-based book recommendations.
    """
    
    def __init__(self, book_stats: pd.DataFrame):
        """
        Initialize the PopularityRecommender.
        
        Args:
            book_stats: DataFrame containing book statistics
        """
        self.book_stats = book_stats
        self.logger = get_logger('popularity_recommender')
        self.model_name = "Popularity-Based"
    
    def recommend_top_books(
        self, 
        n: int = 10,
        metric: str = 'Weighted-Rating'
    ) -> pd.DataFrame:
        """
        Recommend top books based on specified metric.
        
        Args:
            n: Number of recommendations
            metric: Metric to sort by ('Weighted-Rating', 'Mean-Rating', 'Rating-Count')
            
        Returns:
            DataFrame of top recommended books
        """
        self.logger.info(f"Generating top {n} recommendations using {metric}")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Sort by the specified metric
        if metric == 'Rating-Count':
            top_books = self.book_stats.sort_values('Rating-Count', ascending=False)
        else:
            top_books = self.book_stats.sort_values(metric, ascending=False)
        
        # Get top n books
        recommendations = top_books.head(n).copy()
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        # Add confidence score based on rating count
        max_count = recommendations['Rating-Count'].max()
        recommendations['Confidence'] = recommendations['Rating-Count'] / max_count
        
        self.logger.info(f"Generated {len(recommendations)} recommendations")
        return recommendations
    
    def recommend_by_author(
        self, 
        author: str, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend top books by a specific author.
        
        Args:
            author: Author name
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books by author
        """
        self.logger.info(f"Generating recommendations for author: {author}")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Filter by author (case-insensitive)
        author_books = self.book_stats[
            self.book_stats['Book-Author'].str.contains(author, case=False, na=False)
        ]
        
        if author_books.empty:
            self.logger.warning(f"No books found for author: {author}")
            return pd.DataFrame()
        
        # Sort by weighted rating
        recommendations = author_books.sort_values('Weighted-Rating', ascending=False).head(n)
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Generated {len(recommendations)} recommendations for {author}")
        return recommendations
    
    def recommend_by_publisher(
        self, 
        publisher: str, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend top books from a specific publisher.
        
        Args:
            publisher: Publisher name
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books by publisher
        """
        self.logger.info(f"Generating recommendations for publisher: {publisher}")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Filter by publisher (case-insensitive)
        publisher_books = self.book_stats[
            self.book_stats['Publisher'].str.contains(publisher, case=False, na=False)
        ]
        
        if publisher_books.empty:
            self.logger.warning(f"No books found for publisher: {publisher}")
            return pd.DataFrame()
        
        # Sort by weighted rating
        recommendations = publisher_books.sort_values('Weighted-Rating', ascending=False).head(n)
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Generated {len(recommendations)} recommendations for {publisher}")
        return recommendations
    
    def recommend_by_year(
        self, 
        year: int, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend top books from a specific year.
        
        Args:
            year: Publication year
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books by year
        """
        self.logger.info(f"Generating recommendations for year: {year}")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Filter by year
        year_books = self.book_stats[self.book_stats['Year-Of-Publication'] == year]
        
        if year_books.empty:
            self.logger.warning(f"No books found for year: {year}")
            return pd.DataFrame()
        
        # Sort by weighted rating
        recommendations = year_books.sort_values('Weighted-Rating', ascending=False).head(n)
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Generated {len(recommendations)} recommendations for {year}")
        return recommendations
    
    def recommend_by_year_range(
        self, 
        start_year: int, 
        end_year: int, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend top books from a year range.
        
        Args:
            start_year: Start year
            end_year: End year
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books by year range
        """
        self.logger.info(f"Generating recommendations for years {start_year}-{end_year}")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Filter by year range
        year_books = self.book_stats[
            (self.book_stats['Year-Of-Publication'] >= start_year) &
            (self.book_stats['Year-Of-Publication'] <= end_year)
        ]
        
        if year_books.empty:
            self.logger.warning(f"No books found for years {start_year}-{end_year}")
            return pd.DataFrame()
        
        # Sort by weighted rating
        recommendations = year_books.sort_values('Weighted-Rating', ascending=False).head(n)
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Generated {len(recommendations)} recommendations for years {start_year}-{end_year}")
        return recommendations
    
    def get_top_authors(self, n: int = 10) -> pd.DataFrame:
        """
        Get top authors by average book rating.
        
        Args:
            n: Number of authors
            
        Returns:
            DataFrame of top authors
        """
        self.logger.info(f"Getting top {n} authors")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Group by author and calculate statistics
        author_stats = self.book_stats.groupby('Book-Author').agg({
            'Weighted-Rating': 'mean',
            'Rating-Count': 'sum',
            'ISBN': 'count'
        }).reset_index()
        
        author_stats.columns = ['Author', 'Avg-Rating', 'Total-Ratings', 'Book-Count']
        
        # Filter authors with minimum books
        author_stats = author_stats[author_stats['Book-Count'] >= 3]
        
        # Sort by average rating
        top_authors = author_stats.sort_values('Avg-Rating', ascending=False).head(n)
        
        self.logger.info(f"Retrieved {len(top_authors)} top authors")
        return top_authors
    
    def get_top_publishers(self, n: int = 10) -> pd.DataFrame:
        """
        Get top publishers by average book rating.
        
        Args:
            n: Number of publishers
            
        Returns:
            DataFrame of top publishers
        """
        self.logger.info(f"Getting top {n} publishers")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Group by publisher and calculate statistics
        publisher_stats = self.book_stats.groupby('Publisher').agg({
            'Weighted-Rating': 'mean',
            'Rating-Count': 'sum',
            'ISBN': 'count'
        }).reset_index()
        
        publisher_stats.columns = ['Publisher', 'Avg-Rating', 'Total-Ratings', 'Book-Count']
        
        # Filter publishers with minimum books
        publisher_stats = publisher_stats[publisher_stats['Book-Count'] >= 5]
        
        # Sort by average rating
        top_publishers = publisher_stats.sort_values('Avg-Rating', ascending=False).head(n)
        
        self.logger.info(f"Retrieved {len(top_publishers)} top publishers")
        return top_publishers
    
    def get_trending_books(self, n: int = 10) -> pd.DataFrame:
        """
        Get trending books (high rating count and high rating).
        
        Args:
            n: Number of books
            
        Returns:
            DataFrame of trending books
        """
        self.logger.info(f"Getting {n} trending books")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Filter books with minimum ratings
        min_ratings = self.book_stats['Rating-Count'].quantile(0.75)
        trending_books = self.book_stats[self.book_stats['Rating-Count'] >= min_ratings]
        
        # Sort by weighted rating
        trending = trending_books.sort_values('Weighted-Rating', ascending=False).head(n)
        
        # Add rank
        trending['Rank'] = range(1, len(trending) + 1)
        
        self.logger.info(f"Retrieved {len(trending)} trending books")
        return trending
    
    def get_new_releases(self, n: int = 10) -> pd.DataFrame:
        """
        Get new releases (most recent years).
        
        Args:
            n: Number of books
            
        Returns:
            DataFrame of new releases
        """
        self.logger.info(f"Getting {n} new releases")
        
        if self.book_stats is None or self.book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return pd.DataFrame()
        
        # Sort by year (descending) and then by rating
        new_releases = self.book_stats.sort_values(
            ['Year-Of-Publication', 'Weighted-Rating'],
            ascending=[False, False]
        ).head(n)
        
        # Add rank
        new_releases['Rank'] = range(1, len(new_releases) + 1)
        
        self.logger.info(f"Retrieved {len(new_releases)} new releases")
        return new_releases
    
    def save_model(self, filepath: str) -> None:
        """
        Save the popularity model.
        
        Args:
            filepath: Path to save the model
        """
        self.logger.info(f"Saving popularity model to {filepath}")
        Utils.save_model(self.book_stats, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'PopularityRecommender':
        """
        Load a popularity model.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            PopularityRecommender instance
        """
        logger = get_logger('popularity_recommender')
        logger.info(f"Loading popularity model from {filepath}")
        
        book_stats = Utils.load_model(filepath)
        return cls(book_stats)
