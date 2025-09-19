import os
import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Dict, Union, Optional, Any
from datetime import datetime, timedelta
import logging
import time
import requests
from abc import ABC, abstractmethod
from pathlib import Path
import json

# Set up logging
logger = logging.getLogger(__name__)

class MarketDataCollector(ABC):
    """
    Abstract base class for market data collection.
    
    This class defines the common interface and functionality for all data collectors,
    including caching mechanisms and retry logic.
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "./data/cache"):
        """
        Initialize market data collector.
        
        Parameters:
            api_key (str, optional): API key for data source
            cache_dir (str): Directory for caching data
        """
        self.api_key = api_key
        self.cache_dir = cache_dir
        
        # Create cache directory if it doesn't exist
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        logger.info(f"Initialized {self.__class__.__name__} with cache at {cache_dir}")
    
    @abstractmethod
    def fetch_data(self, *args, **kwargs):
        """
        Fetch data from source. To be implemented by subclasses.
        """
        pass
    
    def _get_cache_path(self, identifier: str) -> str:
        """
        Get path for cached data file.
        
        Parameters:
            identifier (str): Unique identifier for the data
            
        Returns:
            str: Path to cache file
        """
        cache_file = f"{identifier}.parquet"
        return os.path.join(self.cache_dir, cache_file)
    
    def _load_from_cache(self, identifier: str, max_age_days: int = None) -> Optional[pd.DataFrame]:
        """
        Load data from cache if available and not expired.
        
        Parameters:
            identifier (str): Unique identifier for the data
            max_age_days (int, optional): Maximum age of cache in days
            
        Returns:
            pd.DataFrame or None: Cached data or None if not available/expired
        """
        cache_path = self._get_cache_path(identifier)
        if os.path.exists(cache_path):
            # Check if cache is expired
            if max_age_days is not None:
                file_mod_time = os.path.getmtime(cache_path)
                file_mod_date = datetime.fromtimestamp(file_mod_time)
                now = datetime.now()
                age = now - file_mod_date
                
                if age > timedelta(days=max_age_days):
                    logger.info(f"Cache expired for {identifier} (age: {age.days} days)")
                    return None
            
            try:
                logger.info(f"Loading data from cache: {cache_path}")
                return pd.read_parquet(cache_path)
            except Exception as e:
                logger.warning(f"Error loading from cache: {e}")
        return None
    
    def _save_to_cache(self, data: pd.DataFrame, identifier: str) -> bool:
        """
        Save data to cache.
        
        Parameters:
            data (pd.DataFrame): Data to cache
            identifier (str): Unique identifier for the data
            
        Returns:
            bool: Success status
        """
        if data is None or data.empty:
            logger.warning("No data to cache")
            return False
        
        try:
            cache_path = self._get_cache_path(identifier)
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            
            data.to_parquet(cache_path)
            logger.info(f"Data cached at: {cache_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving to cache: {e}")
            return False
    
    def _retry_request(self, request_func, max_retries: int = 3, retry_delay: int = 2):
        """
        Retry a request with exponential backoff.
        
        Parameters:
            request_func: Function to retry
            max_retries (int): Maximum number of retry attempts
            retry_delay (int): Initial delay between retries in seconds
            
        Returns:
            Result of the request function or None if all retries fail
        """
        retries = 0
        while retries < max_retries:
            try:
                return request_func()
            except Exception as e:
                retries += 1
                if retries < max_retries:
                    delay = retry_delay * (2 ** (retries - 1))  # Exponential backoff
                    logger.warning(f"Request failed: {e}. Retrying in {delay} seconds (attempt {retries}/{max_retries})...")
                    time.sleep(delay)
                else:
                    logger.error(f"Request failed after {max_retries} attempts: {e}")
                    return None


class YahooFinanceCollector(MarketDataCollector):
    """
    Collects financial market data from Yahoo Finance.
    
    This class provides methods to fetch stock price data and market indices
    from Yahoo Finance API with caching and error handling.
    """
    
    def fetch_data(self, tickers: Union[List[str], str], start_date: str, end_date: str, 
                 interval: str = "1d", use_cache: bool = True, cache_age_days: int = 1,
                 retry_failed: bool = True) -> pd.DataFrame:
        """
        Base method to fetch data from Yahoo Finance.
        
        Parameters:
            tickers (list or str): Ticker symbols to fetch
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data frequency ('1d', '1wk', '1mo')
            use_cache (bool): Whether to use cached data if available
            cache_age_days (int): Maximum age of cache in days
            retry_failed (bool): Whether to retry failed requests
            
        Returns:
            pd.DataFrame: DataFrame with price data
        """
        # Generate cache identifier
        if isinstance(tickers, list):
            tickers_str = '-'.join(sorted(tickers))
        else:
            tickers_str = tickers
        
        cache_id = f"yahoo_{tickers_str}_{start_date}_{end_date}_{interval}"
        
        # Try loading from cache
        if use_cache:
            cached_data = self._load_from_cache(cache_id, max_age_days=cache_age_days)
            if cached_data is not None:
                return cached_data
        
        # Fetch data from Yahoo Finance
        try:
            logger.info(f"Fetching data from Yahoo Finance: {tickers}")
            
            # Define request function for retry mechanism
            def get_data():
                return yf.download(tickers, start=start_date, end=end_date, interval=interval, group_by='ticker')
            
            # Fetch data with retry if enabled
            if retry_failed:
                data = self._retry_request(get_data)
                if data is None:
                    logger.error("All attempts to fetch data failed")
                    return pd.DataFrame()
            else:
                data = get_data()
            
            # Handle data validation - make sure we got some data
            if data.empty:
                logger.error("No data returned from Yahoo Finance")
                return pd.DataFrame()
                
            # Count missing values properly for both MultiIndex and regular columns
            missing_ratio = data.isna().sum().sum() / data.size
            
            if missing_ratio > 0.5:  # If more than 50% of data is missing
                logger.warning(f"High proportion of missing values: {missing_ratio:.2%}")
                
            logger.info(f"Data fetched with {data.isna().sum().sum()} missing values out of {data.size} total values")
            
            # Handle single ticker case (yfinance returns different format)
            if isinstance(tickers, str) or len(tickers) == 1:
                # For single ticker, yfinance doesn't use MultiIndex for columns
                # Convert to MultiIndex for consistency
                if not isinstance(data.columns, pd.MultiIndex):
                    ticker_name = tickers if isinstance(tickers, str) else tickers[0]
                    # Create MultiIndex columns
                    data.columns = pd.MultiIndex.from_product([data.columns, [ticker_name]])
            
            # Cache the data
            self._save_to_cache(data, cache_id)
            
            return data
        except Exception as e:
            logger.error(f"Error fetching data from Yahoo Finance: {e}")
            return pd.DataFrame()
    
    def fetch_stock_data(self, tickers: List[str], start_date: str, end_date: str, 
                         interval: str = "1d", use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch stock price data for specified tickers.
        
        Parameters:
            tickers (list): List of stock tickers
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data frequency ('1d', '1wk', '1mo')
            use_cache (bool): Whether to use cached data if available
            
        Returns:
            pd.DataFrame: DataFrame with stock price data
        """
        # Check that tickers are not None or empty
        if not tickers:
            logger.error("No tickers provided")
            return pd.DataFrame()
        
        # Limit batch size to avoid request errors (Yahoo has limitations)
        MAX_BATCH_SIZE = 100
        
        if len(tickers) <= MAX_BATCH_SIZE:
            return self.fetch_data(tickers, start_date, end_date, interval, use_cache)
        else:
            # Split into batches
            all_data = []
            for i in range(0, len(tickers), MAX_BATCH_SIZE):
                batch = tickers[i:i+MAX_BATCH_SIZE]
                logger.info(f"Fetching batch {i//MAX_BATCH_SIZE + 1} of {(len(tickers) + MAX_BATCH_SIZE - 1) // MAX_BATCH_SIZE}")
                batch_data = self.fetch_data(batch, start_date, end_date, interval, use_cache)
                if not batch_data.empty:
                    all_data.append(batch_data)
            
            # Combine all batches
            if all_data:
                try:
                    combined_data = pd.concat(all_data, axis=1)
                    return combined_data
                except Exception as e:
                    logger.error(f"Error combining batch data: {e}")
                    return pd.DataFrame()
            else:
                return pd.DataFrame()
    
    def fetch_index_data(self, indices: List[str], start_date: str, end_date: str, 
                         interval: str = "1d", use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch data for specified market indices.
        
        Parameters:
            indices (list): List of index symbols (e.g., "^GSPC" for S&P 500)
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data frequency ('1d', '1wk', '1mo')
            use_cache (bool): Whether to use cached data if available
            
        Returns:
            pd.DataFrame: DataFrame with index data
        """
        # Convert index symbols to Yahoo Finance format if needed
        yahoo_indices = []
        for idx in indices:
            if not idx.startswith('^') and idx.upper() in ['SP500', 'S&P500', 'S&P', 'SPX']:
                yahoo_indices.append('^GSPC')
            elif not idx.startswith('^') and idx.upper() in ['NASDAQ', 'NASDAQ100', 'NDX']:
                yahoo_indices.append('^IXIC')
            elif not idx.startswith('^') and idx.upper() in ['DOW', 'DOWJONES', 'DJI']:
                yahoo_indices.append('^DJI')
            else:
                yahoo_indices.append(idx)
        
        return self.fetch_data(yahoo_indices, start_date, end_date, interval, use_cache)
    
    def fetch_sector_data(self, start_date: str, end_date: str, interval: str = "1d", 
                         use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch data for market sectors using sector ETFs.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data frequency ('1d', '1wk', '1mo')
            use_cache (bool): Whether to use cached data if available
            
        Returns:
            pd.DataFrame: DataFrame with sector ETF data
        """
        # Sector ETFs
        sector_etfs = [
            'XLK',  # Technology
            'XLF',  # Financials
            'XLV',  # Healthcare
            'XLE',  # Energy
            'XLY',  # Consumer Discretionary
            'XLP',  # Consumer Staples
            'XLI',  # Industrials
            'XLB',  # Materials
            'XLU',  # Utilities
            'XLRE'  # Real Estate
        ]
        
        logger.info(f"Fetching sector ETF data: {sector_etfs}")
        return self.fetch_data(sector_etfs, start_date, end_date, interval, use_cache)
    
    def fetch_commodity_data(self, start_date: str, end_date: str, interval: str = "1d", 
                            use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch data for key commodities.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data frequency ('1d', '1wk', '1mo')
            use_cache (bool): Whether to use cached data if available
            
        Returns:
            pd.DataFrame: DataFrame with commodity data
        """
        # Commodity ETFs and tickers
        commodity_tickers = [
            'GC=F',   # Gold
            'SI=F',   # Silver
            'CL=F',   # Crude Oil
            'NG=F',   # Natural Gas
            'ZC=F',   # Corn
            'ZW=F',   # Wheat
            'ZS=F',   # Soybeans
            'HG=F',   # Copper
        ]
        
        logger.info(f"Fetching commodity data: {commodity_tickers}")
        return self.fetch_data(commodity_tickers, start_date, end_date, interval, use_cache)
    
    def fetch_sp500_constituents(self, use_cache: bool = True, cache_age_days: int = 30) -> List[str]:
        """
        Fetch current S&P 500 constituents.
        
        Parameters:
            use_cache (bool): Whether to use cached data if available
            cache_age_days (int): Maximum age of cache in days
            
        Returns:
            List[str]: List of S&P 500 ticker symbols
        """
        cache_id = "sp500_constituents"
        
        # Try loading from cache
        if use_cache:
            cache_path = self._get_cache_path(cache_id)
            if os.path.exists(cache_path):
                # Check cache age
                file_mod_time = os.path.getmtime(cache_path)
                file_mod_date = datetime.fromtimestamp(file_mod_time)
                now = datetime.now()
                age = now - file_mod_date
                
                if age <= timedelta(days=cache_age_days):
                    try:
                        df = pd.read_parquet(cache_path)
                        if 'Symbol' in df.columns:
                            logger.info(f"Loaded S&P 500 constituents from cache: {len(df)} companies")
                            return df['Symbol'].tolist()
                    except Exception as e:
                        logger.warning(f"Error loading constituents from cache: {e}")
        
        try:
            # There are multiple sources for S&P 500 constituents
            # Wikipedia is commonly used, but we can also try to use yfinance's built-in method
            try:
                logger.info("Fetching S&P 500 constituents from Wikipedia")
                # URL for Wikipedia's S&P 500 companies page
                url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
                tables = pd.read_html(url)
                df = tables[0]
                sp500_list = df['Symbol'].tolist()
            except Exception as wiki_e:
                logger.warning(f"Error fetching from Wikipedia: {wiki_e}. Trying alternative source.")
                try:
                    # Alternative source - download from GitHub
                    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
                    df = pd.read_csv(url)
                    sp500_list = df['Symbol'].tolist()
                except Exception as github_e:
                    logger.warning(f"Error fetching from GitHub: {github_e}. Using manual list.")
                    # Fallback to a manual list of large-cap stocks as an approximation
                    sp500_list = self._get_fallback_largecap_stocks()
            
            # Clean tickers (sometimes there are special characters)
            sp500_list = [ticker.replace('.', '-') for ticker in sp500_list]
            
            # Cache the results
            df = pd.DataFrame({'Symbol': sp500_list})
            self._save_to_cache(df, cache_id)
            
            logger.info(f"Fetched S&P 500 constituents: {len(sp500_list)} companies")
            return sp500_list
        
        except Exception as e:
            logger.error(f"Error fetching S&P 500 constituents: {e}")
            return self._get_fallback_largecap_stocks()
    
    def _get_fallback_largecap_stocks(self) -> List[str]:
        """
        Return a fallback list of large-cap U.S. stocks.
        
        Returns:
            List[str]: List of common large-cap ticker symbols
        """
        # This is a fallback list of common large-cap stocks
        # It's not the complete S&P 500 but provides a reasonable substitute
        largecap_stocks = [
            # Technology
            'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'GOOG', 'META', 'NVDA', 'TSLA', 'AVGO', 'ORCL',
            'CSCO', 'ADBE', 'CRM', 'INTC', 'AMD', 'IBM', 'QCOM', 'TXN', 'ACN', 'PYPL',
            # Financial
            'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BLK', 'AXP', 'V', 'MA', 
            'PNC', 'SCHW', 'USB', 'TFC', 'CME', 'CB', 'PGR', 'MMC', 'AON', 'MET',
            # Healthcare
            'UNH', 'JNJ', 'PFE', 'ABBV', 'MRK', 'LLY', 'TMO', 'ABT', 'DHR', 'BMY',
            'AMGN', 'MDT', 'ISRG', 'GILD', 'CVS', 'CI', 'HUM', 'VRTX', 'ZTS', 'BSX',
            # Consumer
            'PG', 'KO', 'PEP', 'COST', 'WMT', 'HD', 'MCD', 'NKE', 'SBUX', 'DIS',
            'LOW', 'TGT', 'EL', 'CL', 'GIS', 'KMB', 'K', 'HSY', 'SYY', 'MO',
            # Energy and Utilities
            'XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'OXY', 'PXD', 'KMI', 'WMB',
            'NEE', 'DUK', 'SO', 'D', 'AEP', 'EXC', 'SRE', 'PCG', 'XEL', 'PEG'
        ]
        
        logger.warning(f"Using fallback list of {len(largecap_stocks)} large-cap stocks")
        return largecap_stocks


class FREDCollector(MarketDataCollector):
    """
    Collects macroeconomic data from the Federal Reserve Economic Data (FRED).
    
    This class provides methods to fetch various macroeconomic indicators from
    the FRED database with caching and error handling.
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "./data/cache"):
        """
        Initialize FRED data collector.
        
        Parameters:
            api_key (str): FRED API key
            cache_dir (str): Directory for caching data
        """
        super().__init__(api_key, cache_dir)
        
        # Check if API key is provided
        if not api_key:
            logger.warning("FRED API key not provided. Using limited functionality.")
            self.fred = None
        else:
            try:
                from fredapi import Fred
                self.fred = Fred(api_key=api_key)
                logger.info("FRED API initialized successfully")
            except ImportError:
                logger.error("fredapi package not found. Please install with 'pip install fredapi'")
                self.fred = None

    def fetch_data(self, indicators: List[str], start_date: str, end_date: str, 
                 use_cache: bool = True, cache_age_days: int = 7) -> pd.DataFrame:
        """
        Base method to fetch data from FRED.
        
        Parameters:
            indicators (list): List of FRED indicator codes
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            use_cache (bool): Whether to use cached data if available
            cache_age_days (int): Maximum age of cache in days
            
        Returns:
            pd.DataFrame: DataFrame with macroeconomic indicators
        """
        if self.fred is None:
            # Try fallback method if API not initialized
            return self.fetch_data_without_api(indicators, start_date, end_date, use_cache, cache_age_days)
        
        # Generate cache identifier
        indicators_str = '-'.join(sorted(indicators))
        cache_id = f"fred_{indicators_str}_{start_date}_{end_date}"
        
        # Try loading from cache
        if use_cache:
            cached_data = self._load_from_cache(cache_id, max_age_days=cache_age_days)
            if cached_data is not None:
                return cached_data
        
        # Fetch data from FRED
        try:
            logger.info(f"Fetching data from FRED: {indicators}")
            data_frames = []
            
            for indicator in indicators:
                series = self.fred.get_series(indicator, start_date, end_date)
                if not series.empty:
                    series = series.to_frame(name=indicator)
                    data_frames.append(series)
            
            if data_frames:
                # Combine all indicators
                data = pd.concat(data_frames, axis=1)
                
                # Cache the data
                self._save_to_cache(data, cache_id)
                
                logger.info(f"Fetched {data.shape[1]} indicators with {data.shape[0]} time points")
                return data
            else:
                logger.warning("No data retrieved from FRED")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error fetching data from FRED: {e}")
            return pd.DataFrame()
    
    def fetch_data_without_api(self, indicators: List[str], start_date: str, end_date: str, 
                             use_cache: bool = True, cache_age_days: int = 7) -> pd.DataFrame:
        """
        Fetch data from FRED without using the official API (fallback method).
        
        Parameters:
            indicators (list): List of FRED indicator codes
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            use_cache (bool): Whether to use cached data if available
            cache_age_days (int): Maximum age of cache in days
            
        Returns:
            pd.DataFrame: DataFrame with macroeconomic indicators
        """
        # Generate cache identifier
        indicators_str = '-'.join(sorted(indicators))
        cache_id = f"fred_noapi_{indicators_str}_{start_date}_{end_date}"
        
        # Try loading from cache
        if use_cache:
            cached_data = self._load_from_cache(cache_id, max_age_days=cache_age_days)
            if cached_data is not None:
                return cached_data
        
        # Fetch data from FRED using web scraping
        try:
            logger.info(f"Fetching data from FRED without API: {indicators}")
            data_frames = []
            
            for indicator in indicators:
                try:
                    # Construct URL for CSV download
                    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={indicator}"
                    
                    # Download CSV
                    df = pd.read_csv(url, parse_dates=True, index_col=0)
                    
                    # Rename column to indicator code
                    df.columns = [indicator]
                    
                    # Filter by date
                    df = df.loc[start_date:end_date]
                    
                    if not df.empty:
                        data_frames.append(df)
                        logger.info(f"Successfully fetched {indicator} data")
                    else:
                        logger.warning(f"Empty data for {indicator}")
                except Exception as e:
                    logger.warning(f"Error fetching {indicator}: {e}")
            
            if data_frames:
                # Combine all indicators
                data = pd.concat(data_frames, axis=1)
                
                # Cache the data
                self._save_to_cache(data, cache_id)
                
                logger.info(f"Fetched {data.shape[1]} indicators with {data.shape[0]} time points")
                return data
            else:
                logger.warning("No data retrieved from FRED")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error fetching data from FRED: {e}")
            return pd.DataFrame()
    
    def fetch_macro_data(self, indicators: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch macroeconomic indicators from FRED.
        
        Parameters:
            indicators (list): List of indicator codes
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pd.DataFrame: DataFrame with macroeconomic indicators
        """
        return self.fetch_data(indicators, start_date, end_date)
    
    def fetch_gdp_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch GDP-related data from FRED.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pd.DataFrame: DataFrame with GDP indicators
        """
        gdp_indicators = [
            'GDP',              # Gross Domestic Product
            'GDPC1',            # Real Gross Domestic Product
            'A191RL1Q225SBEA',  # GDP Growth Rate
            'GDPPOT',           # Real Potential Gross Domestic Product
            'GDICD',            # Gross Domestic Income
        ]
        
        logger.info(f"Fetching GDP data: {gdp_indicators}")
        return self.fetch_data(gdp_indicators, start_date, end_date)
    
    def fetch_inflation_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch inflation-related data from FRED.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pd.DataFrame: DataFrame with inflation indicators
        """
        inflation_indicators = [
            'CPIAUCSL',         # Consumer Price Index for All Urban Consumers: All Items
            'CPILFESL',         # CPI for All Urban Consumers: All Items Less Food & Energy
            'PCEPI',            # Personal Consumption Expenditures Price Index
            'PCEPILFE',         # PCE Price Index Less Food & Energy
            'CPIHOSSL',         # CPI for All Urban Consumers: Housing
            'CPIMEDSL',         # CPI for All Urban Consumers: Medical Care
            'CPIENGSL',         # CPI for All Urban Consumers: Energy
        ]
        
        logger.info(f"Fetching inflation data: {inflation_indicators}")
        return self.fetch_data(inflation_indicators, start_date, end_date)
    
    def fetch_employment_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch employment-related data from FRED.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pd.DataFrame: DataFrame with employment indicators
        """
        employment_indicators = [
            'UNRATE',           # Unemployment Rate
            'PAYEMS',           # All Employees: Total Nonfarm
            'CIVPART',          # Labor Force Participation Rate
            'EMRATIO',          # Employment-Population Ratio
            'AWHNONAG',         # Average Weekly Hours of All Employees: Total Private
            'CES0500000003',    # Average Hourly Earnings of All Employees: Total Private
            'IC4WSA',           # 4-Week Moving Average of Initial Claims
            'JTSJOL',           # Job Openings: Total Nonfarm
        ]
        
        logger.info(f"Fetching employment data: {employment_indicators}")
        return self.fetch_data(employment_indicators, start_date, end_date)
    
    def fetch_interest_rates(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch interest rate data from FRED.
        
        Parameters:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pd.DataFrame: DataFrame with interest rate indicators
        """
        interest_rate_indicators = [
            'DFF',              # Federal Funds Effective Rate
            'FEDFUNDS',         # Federal Funds Target Rate
            'DFEDTARU',         # Federal Funds Target Range - Upper Limit
            'DFEDTARL',         # Federal Funds Target Range - Lower Limit
            'GS1',              # 1-Year Treasury Constant Maturity Rate
            'GS2',              # 2-Year Treasury Constant Maturity Rate
            'GS5',              # 5-Year Treasury Constant Maturity Rate
            'GS10',             # 10-Year Treasury Constant Maturity Rate
            'GS30',             # 30-Year Treasury Constant Maturity Rate
            'T10Y2Y',           # 10-Year Treasury Minus 2-Year Treasury
            'T10Y3M',           # 10-Year Treasury Minus 3-Month Treasury
            'MORTGAGE30US',     # 30-Year Fixed Rate Mortgage Average
        ]
        
        logger.info(f"Fetching interest rate data: {interest_rate_indicators}")
        return self.fetch_data(interest_rate_indicators, start_date, end_date)
    
    def get_common_indicators(self) -> Dict[str, str]:
        """
        Get a dictionary of common FRED indicators with descriptions.
        
        Returns:
            Dict[str, str]: Dictionary mapping indicator codes to descriptions
        """
        return {
            # GDP and Output
            'GDP': 'Gross Domestic Product',
            'GDPC1': 'Real Gross Domestic Product',
            'INDPRO': 'Industrial Production Index',
            'CPGDPAI': 'Real Gross Domestic Product Per Capita',
            
            # Inflation
            'CPIAUCSL': 'Consumer Price Index for All Urban Consumers: All Items',
            'CPILFESL': 'Consumer Price Index for All Urban Consumers: All Items Less Food & Energy',
            'PCEPI': 'Personal Consumption Expenditures Price Index',
            
            # Employment
            'UNRATE': 'Unemployment Rate',
            'PAYEMS': 'All Employees, Total Nonfarm',
            'CIVPART': 'Labor Force Participation Rate',
            'EMRATIO': 'Employment-Population Ratio',
            
            # Interest Rates
            'DFF': 'Federal Funds Effective Rate',
            'FEDFUNDS': 'Federal Funds Target Rate',
            'GS10': '10-Year Treasury Constant Maturity Rate',
            'MORTGAGE30US': '30-Year Fixed Rate Mortgage Average',
            
            # Housing
            'HOUST': 'Housing Starts: Total',
            'CSUSHPINSA': 'S&P/Case-Shiller U.S. National Home Price Index',
            'MSPUS': 'Median Sales Price of Houses Sold',
            
            # Trade and International
            'NETEXP': 'Net Exports of Goods and Services',
            'BOPGSTB': 'Trade Balance: Goods and Services',
            'DEXUSEU': 'USD to EUR Exchange Rate',
            
            # Business and Consumer Sentiment
            'UMCSENT': 'University of Michigan: Consumer Sentiment',
            'BUSLOANS': 'Commercial and Industrial Loans',
            
            # Money Supply
            'M1SL': 'M1 Money Stock',
            'M2SL': 'M2 Money Stock',
            
            # Government
            'GFDEBTN': 'Federal Debt: Total Public Debt',
            'FYFSGDA188S': 'Federal Surplus or Deficit as Percent of GDP',
        }


class DataCollectorFactory:
    """
    Factory class for creating data collectors.
    
    This class simplifies the creation of different data collectors
    and manages their configuration.
    """
    
    @staticmethod
    def create_collector(collector_type: str, **kwargs) -> MarketDataCollector:
        """
        Create a data collector of the specified type.
        
        Parameters:
            collector_type (str): Type of collector to create
            **kwargs: Configuration parameters for the collector
            
        Returns:
            MarketDataCollector: Initialized data collector
        """
        collector_type = collector_type.lower()
        
        if collector_type == "yahoo":
            return YahooFinanceCollector(**kwargs)
        elif collector_type == "fred":
            return FREDCollector(**kwargs)
        else:
            logger.error(f"Unknown collector type: {collector_type}")
            raise ValueError(f"Unknown collector type: {collector_type}")


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize collectors
    yahoo_collector = YahooFinanceCollector(cache_dir="./data/cache")
    
    # Try to get FRED API key from environment variable
    import os
    fred_api_key = os.environ.get("FRED_API_KEY")
    
    if fred_api_key:
        fred_collector = FREDCollector(api_key=fred_api_key, cache_dir="./data/cache")
    else:
        logger.warning("No FRED API key found in environment variables. Using limited functionality.")
        fred_collector = FREDCollector(cache_dir="./data/cache")
    
    # Fetch stock data for some tech stocks
    start_date = "2022-01-01"
    end_date = "2023-01-01"
    
    stock_data = yahoo_collector.fetch_stock_data(
        tickers=["AAPL", "MSFT", "GOOGL"],
        start_date=start_date,
        end_date=end_date
    )
    
    print("Stock Data:")
    print(stock_data.head())
    
    # Fetch market index data
    index_data = yahoo_collector.fetch_index_data(
        indices=["^GSPC", "^DJI", "^IXIC"],  # S&P 500, Dow Jones, NASDAQ
        start_date=start_date,
        end_date=end_date
    )
    
    print("\nIndex Data:")
    print(index_data.head())
    
    # Fetch macroeconomic data
    macro_data = fred_collector.fetch_macro_data(
        indicators=["UNRATE", "GDP", "CPIAUCSL"],  # Unemployment, GDP, Inflation
        start_date=start_date,
        end_date=end_date
    )
    
    print("\nMacroeconomic Data:")
    print(macro_data.head())