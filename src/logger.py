"""
Logger module for the Book Recommendation System.
Provides centralized logging functionality with file and console handlers.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


class Logger:
    """
    A custom logger class that provides file and console logging capabilities.
    """
    
    _instance: Optional['Logger'] = None
    _loggers: dict = {}
    
    def __new__(cls, name: str = 'book_recommendation', log_dir: str = 'outputs/logs'):
        """
        Singleton pattern to ensure only one logger instance per name.
        
        Args:
            name: Logger name
            log_dir: Directory to store log files
            
        Returns:
            Logger instance
        """
        if name not in cls._loggers:
            cls._loggers[name] = super(Logger, cls).__new__(cls)
            cls._loggers[name]._initialize(name, log_dir)
        return cls._loggers[name]
    
    def _initialize(self, name: str, log_dir: str) -> None:
        """
        Initialize the logger with handlers.
        
        Args:
            name: Logger name
            log_dir: Directory to store log files
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if self.logger.handlers:
            return
        
        # Create log directory if it doesn't exist
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # File handler for all logs
        log_file = os.path.join(log_dir, f'{name}_{datetime.now().strftime("%Y%m%d")}.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        self.logger.addHandler(file_handler)
        
        # File handler for errors only
        error_file = os.path.join(log_dir, f'{name}_error_{datetime.now().strftime("%Y%m%d")}.log')
        error_handler = logging.FileHandler(error_file, encoding='utf-8')
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        self.logger.addHandler(error_handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(simple_formatter)
        self.logger.addHandler(console_handler)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log critical message."""
        self.logger.critical(message)
    
    def exception(self, message: str) -> None:
        """Log exception with traceback."""
        self.logger.exception(message)


def get_logger(name: str = 'book_recommendation', log_dir: str = 'outputs/logs') -> Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name
        log_dir: Directory to store log files
        
    Returns:
        Logger instance
    """
    return Logger(name, log_dir)
