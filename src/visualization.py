"""
Visualization module for the Book Recommendation System.
Creates interactive charts and visualizations using Plotly and Matplotlib.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Dict, List
import os
from src.logger import get_logger
from src.utils import Utils


class Visualizer:
    """
    A class to create visualizations for the book recommendation system.
    """
    
    def __init__(self, output_dir: str = 'outputs/charts'):
        """
        Initialize the Visualizer.
        
        Args:
            output_dir: Directory to save charts
        """
        self.output_dir = output_dir
        self.logger = get_logger('visualizer')
        Utils.create_directory(output_dir)
        
        # Set matplotlib style
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # Color palette
        self.colors = Utils.get_color_palette()
    
    def plot_top_authors(
        self, 
        books_df: pd.DataFrame, 
        n: int = 20,
        save: bool = True
    ) -> go.Figure:
        """
        Create a bar chart of top authors by book count.
        
        Args:
            books_df: Books DataFrame
            n: Number of top authors to show
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info(f"Creating top {n} authors chart")
        
        if books_df is None or books_df.empty:
            self.logger.warning("Books data is empty")
            return None
        
        # Count books per author
        author_counts = books_df['Book-Author'].value_counts().head(n)
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=author_counts.values,
                y=author_counts.index,
                orientation='h',
                marker_color=self.colors['primary'],
                text=author_counts.values,
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f'Top {n} Authors by Book Count',
            xaxis_title='Number of Books',
            yaxis_title='Author',
            height=600,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card']),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'top_authors.png')
        
        return fig
    
    def plot_top_publishers(
        self, 
        books_df: pd.DataFrame, 
        n: int = 20,
        save: bool = True
    ) -> go.Figure:
        """
        Create a bar chart of top publishers by book count.
        
        Args:
            books_df: Books DataFrame
            n: Number of top publishers to show
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info(f"Creating top {n} publishers chart")
        
        if books_df is None or books_df.empty:
            self.logger.warning("Books data is empty")
            return None
        
        # Count books per publisher
        publisher_counts = books_df['Publisher'].value_counts().head(n)
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=publisher_counts.values,
                y=publisher_counts.index,
                orientation='h',
                marker_color=self.colors['success'],
                text=publisher_counts.values,
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f'Top {n} Publishers by Book Count',
            xaxis_title='Number of Books',
            yaxis_title='Publisher',
            height=600,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card']),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'top_publishers.png')
        
        return fig
    
    def plot_books_by_year(
        self, 
        books_df: pd.DataFrame,
        save: bool = True
    ) -> go.Figure:
        """
        Create a line chart of books published by year.
        
        Args:
            books_df: Books DataFrame
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info("Creating books by year chart")
        
        if books_df is None or books_df.empty:
            self.logger.warning("Books data is empty")
            return None
        
        # Filter valid years
        valid_years = books_df[
            (books_df['Year-Of-Publication'] >= 1800) & 
            (books_df['Year-Of-Publication'] <= 2024)
        ]
        
        # Count books per year
        year_counts = valid_years['Year-Of-Publication'].value_counts().sort_index()
        
        # Create line chart
        fig = go.Figure(data=[
            go.Scatter(
                x=year_counts.index,
                y=year_counts.values,
                mode='lines+markers',
                line=dict(color=self.colors['primary'], width=2),
                marker=dict(size=6)
            )
        ])
        
        fig.update_layout(
            title='Books Published by Year',
            xaxis_title='Year',
            yaxis_title='Number of Books',
            height=500,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card']),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'books_by_year.png')
        
        return fig
    
    def plot_rating_distribution(
        self, 
        ratings_df: pd.DataFrame,
        save: bool = True
    ) -> go.Figure:
        """
        Create a histogram of rating distribution.
        
        Args:
            ratings_df: Ratings DataFrame
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info("Creating rating distribution chart")
        
        if ratings_df is None or ratings_df.empty:
            self.logger.warning("Ratings data is empty")
            return None
        
        # Create histogram
        fig = go.Figure(data=[
            go.Histogram(
                x=ratings_df['Book-Rating'],
                nbinsx=10,
                marker_color=self.colors['warning'],
                opacity=0.7
            )
        ])
        
        fig.update_layout(
            title='Rating Distribution',
            xaxis_title='Rating',
            yaxis_title='Count',
            height=400,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card']),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'rating_distribution.png')
        
        return fig
    
    def plot_most_rated_books(
        self, 
        book_stats: pd.DataFrame, 
        n: int = 20,
        save: bool = True
    ) -> go.Figure:
        """
        Create a bar chart of most rated books.
        
        Args:
            book_stats: Book statistics DataFrame
            n: Number of top books to show
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info(f"Creating most rated {n} books chart")
        
        if book_stats is None or book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return None
        
        # Get top rated books
        top_books = book_stats.nlargest(n, 'Rating-Count')
        
        # Truncate titles
        top_books['Short-Title'] = top_books['Book-Title'].str[:30] + '...'
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=top_books['Short-Title'],
                y=top_books['Rating-Count'],
                marker_color=self.colors['danger'],
                text=top_books['Rating-Count'],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f'Top {n} Most Rated Books',
            xaxis_title='Book Title',
            yaxis_title='Number of Ratings',
            height=500,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card'], tickangle=-45),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'most_rated_books.png')
        
        return fig
    
    def plot_top_books_by_rating(
        self, 
        book_stats: pd.DataFrame, 
        n: int = 20,
        save: bool = True
    ) -> go.Figure:
        """
        Create a bar chart of top books by weighted rating.
        
        Args:
            book_stats: Book statistics DataFrame
            n: Number of top books to show
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info(f"Creating top {n} books by rating chart")
        
        if book_stats is None or book_stats.empty:
            self.logger.warning("Book statistics is empty")
            return None
        
        # Get top books by weighted rating (with minimum ratings)
        min_ratings = book_stats['Rating-Count'].quantile(0.5)
        top_books = book_stats[book_stats['Rating-Count'] >= min_ratings].nlargest(n, 'Weighted-Rating')
        
        # Truncate titles
        top_books['Short-Title'] = top_books['Book-Title'].str[:30] + '...'
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=top_books['Short-Title'],
                y=top_books['Weighted-Rating'],
                marker_color=self.colors['success'],
                text=top_books['Weighted-Rating'].round(2),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f'Top {n} Books by Weighted Rating',
            xaxis_title='Book Title',
            yaxis_title='Weighted Rating',
            height=500,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card'], tickangle=-45),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'top_books_by_rating.png')
        
        return fig
    
    def plot_user_activity(
        self, 
        ratings_df: pd.DataFrame,
        save: bool = True
    ) -> go.Figure:
        """
        Create a histogram of user activity (ratings per user).
        
        Args:
            ratings_df: Ratings DataFrame
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info("Creating user activity chart")
        
        if ratings_df is None or ratings_df.empty:
            self.logger.warning("Ratings data is empty")
            return None
        
        # Count ratings per user
        user_counts = ratings_df['User-ID'].value_counts()
        
        # Create histogram
        fig = go.Figure(data=[
            go.Histogram(
                x=user_counts,
                nbinsx=50,
                marker_color=self.colors['primary'],
                opacity=0.7
            )
        ])
        
        fig.update_layout(
            title='User Activity Distribution',
            xaxis_title='Number of Ratings per User',
            yaxis_title='Number of Users',
            height=400,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text'],
            xaxis=dict(gridcolor=self.colors['card']),
            yaxis=dict(gridcolor=self.colors['card'])
        )
        
        if save:
            self._save_chart(fig, 'user_activity.png')
        
        return fig
    
    def plot_rating_heatmap(
        self, 
        merged_df: pd.DataFrame,
        save: bool = True
    ) -> go.Figure:
        """
        Create a heatmap of ratings by year.
        
        Args:
            merged_df: Merged DataFrame
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info("Creating rating heatmap")
        
        if merged_df is None or merged_df.empty:
            self.logger.warning("Merged data is empty")
            return None
        
        # Filter valid years
        valid_data = merged_df[
            (merged_df['Year-Of-Publication'] >= 1990) & 
            (merged_df['Year-Of-Publication'] <= 2024)
        ]
        
        # Create pivot table
        pivot_table = valid_data.pivot_table(
            values='Book-Rating',
            index='Year-Of-Publication',
            columns='Book-Author',
            aggfunc='mean'
        )
        
        # Limit to top authors
        top_authors = merged_df['Book-Author'].value_counts().head(10).index
        pivot_table = pivot_table[top_authors]
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=pivot_table.values,
            x=pivot_table.columns,
            y=pivot_table.index,
            colorscale='Viridis'
        ))
        
        fig.update_layout(
            title='Average Rating Heatmap by Year and Author',
            xaxis_title='Author',
            yaxis_title='Year',
            height=500,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text']
        )
        
        if save:
            self._save_chart(fig, 'rating_heatmap.png')
        
        return fig
    
    def plot_genre_distribution(
        self, 
        books_df: pd.DataFrame,
        save: bool = True
    ) -> go.Figure:
        """
        Create a pie chart of genre distribution (using publisher as proxy).
        
        Args:
            books_df: Books DataFrame
            save: Whether to save the chart
            
        Returns:
            Plotly Figure object
        """
        self.logger.info("Creating genre distribution chart")
        
        if books_df is None or books_df.empty:
            self.logger.warning("Books data is empty")
            return None
        
        # Use publisher as genre proxy
        publisher_counts = books_df['Publisher'].value_counts().head(10)
        
        # Create pie chart
        fig = go.Figure(data=[
            go.Pie(
                labels=publisher_counts.index,
                values=publisher_counts.values,
                hole=0.3,
                marker=dict(colors=[self.colors['primary'], self.colors['success'], 
                                   self.colors['warning'], self.colors['danger'],
                                   '#8B5CF6', '#EC4899', '#14B8A6', '#F97316',
                                   '#6366F1', '#84CC16'])
            )
        ])
        
        fig.update_layout(
            title='Top 10 Publishers Distribution',
            height=500,
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text']
        )
        
        if save:
            self._save_chart(fig, 'genre_distribution.png')
        
        return fig
    
    def create_dashboard_charts(
        self,
        books_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        book_stats: pd.DataFrame,
        merged_df: pd.DataFrame
    ) -> Dict[str, go.Figure]:
        """
        Create all dashboard charts.
        
        Args:
            books_df: Books DataFrame
            ratings_df: Ratings DataFrame
            book_stats: Book statistics DataFrame
            merged_df: Merged DataFrame
            
        Returns:
            Dictionary of chart names to Figure objects
        """
        self.logger.info("Creating dashboard charts")
        
        charts = {}
        
        try:
            charts['top_authors'] = self.plot_top_authors(books_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating top authors chart: {str(e)}")
        
        try:
            charts['top_publishers'] = self.plot_top_publishers(books_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating top publishers chart: {str(e)}")
        
        try:
            charts['books_by_year'] = self.plot_books_by_year(books_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating books by year chart: {str(e)}")
        
        try:
            charts['rating_distribution'] = self.plot_rating_distribution(ratings_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating rating distribution chart: {str(e)}")
        
        try:
            charts['most_rated_books'] = self.plot_most_rated_books(book_stats, save=True)
        except Exception as e:
            self.logger.error(f"Error creating most rated books chart: {str(e)}")
        
        try:
            charts['top_books_by_rating'] = self.plot_top_books_by_rating(book_stats, save=True)
        except Exception as e:
            self.logger.error(f"Error creating top books by rating chart: {str(e)}")
        
        try:
            charts['user_activity'] = self.plot_user_activity(ratings_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating user activity chart: {str(e)}")
        
        try:
            charts['genre_distribution'] = self.plot_genre_distribution(books_df, save=True)
        except Exception as e:
            self.logger.error(f"Error creating genre distribution chart: {str(e)}")
        
        self.logger.info(f"Created {len(charts)} dashboard charts")
        return charts
    
    def _save_chart(self, fig: go.Figure, filename: str) -> None:
        """
        Save a chart to file.
        
        Args:
            fig: Plotly Figure object
            filename: Name of the file to save
        """
        try:
            filepath = os.path.join(self.output_dir, filename)
            fig.write_image(filepath)
            self.logger.info(f"Chart saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Error saving chart: {str(e)}")
    
    def create_statistics_cards(
        self,
        stats: Dict
    ) -> List[Dict]:
        """
        Create statistics card data for dashboard.
        
        Args:
            stats: Dictionary containing statistics
            
        Returns:
            List of card dictionaries
        """
        cards = [
            {
                'title': 'Total Books',
                'value': stats.get('total_books', 0),
                'icon': '📚',
                'color': self.colors['primary']
            },
            {
                'title': 'Total Users',
                'value': stats.get('total_users', 0),
                'icon': '👥',
                'color': self.colors['success']
            },
            {
                'title': 'Total Ratings',
                'value': stats.get('total_ratings', 0),
                'icon': '⭐',
                'color': self.colors['warning']
            },
            {
                'title': 'Average Rating',
                'value': f"{stats.get('average_rating', 0):.2f}",
                'icon': '📊',
                'color': self.colors['danger']
            }
        ]
        
        return cards
