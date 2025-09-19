import pandas as pd
import numpy as np
from typing import List, Dict, Union, Optional, Any, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf
from datetime import datetime, timedelta
import warnings
from types import MethodType

# Set up logging
logger = logging.getLogger(__name__)

class DataCleaner:
    """
    Handles data cleaning and preparation tasks for financial time series data.
    
    This class implements methods for handling missing values, detecting outliers,
    and ensuring data quality according to project requirements.
    """
    
    def __init__(self):
        """Initialize the DataCleaner with default parameters."""
        logger.info("Initializing DataCleaner")
    
    def handle_missing_values(self, data: pd.DataFrame, method: str = "linear", 
                             threshold: float = 0.05) -> pd.DataFrame:
        """
        Process missing values in financial time series data.
        
        Parameters:
            data (pd.DataFrame): Input data
            method (str): Method for handling missing values
                Options: "linear", "previous", "mean", "median", "drop"
            threshold (float): Maximum acceptable proportion of missing values (0.05 = 5%)
                
        Returns:
            pd.DataFrame: DataFrame with processed missing values
        """
        if data is None or data.empty:
            logger.warning("No data provided for missing value handling")
            return data
        
        logger.info(f"Handling missing values using method: {method}")
        
        # Make a copy to avoid modifying the original
        processed_data = data.copy()
        
        # Calculate the proportion of missing values for each column
        try:
            missing_prop = processed_data.isna().mean()
            total_missing_prop = processed_data.isna().sum().sum() / processed_data.size
            
            logger.info(f"Total proportion of missing values: {total_missing_prop:.4f}")
            
            # Check if any column exceeds the threshold
            cols_exceeding_threshold = missing_prop[missing_prop > threshold].index.tolist()
            if cols_exceeding_threshold:
                logger.warning(f"Columns exceeding missing value threshold ({threshold}): {cols_exceeding_threshold}")
                
            # If the overall missing proportion is too high, warn the user
            if total_missing_prop > 0.25:  # If more than 25% is missing
                logger.warning(f"High proportion of missing values ({total_missing_prop:.2%}). Results may be unreliable.")
            
        except Exception as e:
            logger.error(f"Error calculating missing values: {e}")
        
        # Handle missing values based on specified method
        try:
            if method == "linear":
                # Linear interpolation for time series
                processed_data = processed_data.interpolate(method='linear', limit_direction='both')
                
                # For columns with > threshold missing, use forward fill for remaining NA values
                for col in cols_exceeding_threshold:
                    if isinstance(processed_data.columns, pd.MultiIndex):
                        # Handle MultiIndex columns (e.g., from yfinance)
                        if isinstance(col, tuple):
                            # For MultiIndex columns
                            processed_data[col] = processed_data[col].ffill().bfill()
                    else:
                        # For standard columns
                        processed_data[col] = processed_data[col].ffill().bfill()
                
            elif method == "previous":
                # Forward fill (use previous valid observation)
                processed_data = processed_data.ffill()
                # Backward fill for any remaining NAs (at the beginning of the series)
                processed_data = processed_data.bfill()
                
            elif method == "mean":
                # Replace missing values with the mean of each column
                if isinstance(processed_data.columns, pd.MultiIndex):
                    # Handle MultiIndex columns
                    for col_level1 in processed_data.columns.get_level_values(0).unique():
                        for col_level2 in processed_data.columns.get_level_values(1).unique():
                            try:
                                if (col_level1, col_level2) in processed_data.columns:
                                    col_mean = processed_data[(col_level1, col_level2)].mean()
                                    processed_data[(col_level1, col_level2)] = processed_data[(col_level1, col_level2)].fillna(col_mean)
                            except Exception as e:
                                logger.warning(f"Error handling column ({col_level1}, {col_level2}): {e}")
                else:
                    # Handle standard columns
                    processed_data = processed_data.fillna(processed_data.mean())
                    
            elif method == "median":
                # Replace missing values with the median of each column
                if isinstance(processed_data.columns, pd.MultiIndex):
                    # Handle MultiIndex columns
                    for col_level1 in processed_data.columns.get_level_values(0).unique():
                        for col_level2 in processed_data.columns.get_level_values(1).unique():
                            try:
                                if (col_level1, col_level2) in processed_data.columns:
                                    col_median = processed_data[(col_level1, col_level2)].median()
                                    processed_data[(col_level1, col_level2)] = processed_data[(col_level1, col_level2)].fillna(col_median)
                            except Exception as e:
                                logger.warning(f"Error handling column ({col_level1}, {col_level2}): {e}")
                else:
                    # Handle standard columns
                    processed_data = processed_data.fillna(processed_data.median())
                    
            elif method == "drop":
                # Drop rows with missing values
                original_len = len(processed_data)
                processed_data = processed_data.dropna()
                dropped_rows = original_len - len(processed_data)
                if dropped_rows > 0:
                    logger.warning(f"Dropped {dropped_rows} rows ({dropped_rows/original_len:.2%} of data) due to missing values")
                
            else:
                logger.warning(f"Unknown method: {method}. Using linear interpolation.")
                processed_data = processed_data.interpolate(method='linear')
            
            # Check if there are still missing values after processing
            remaining_missing = processed_data.isna().sum().sum()
            if remaining_missing > 0:
                logger.warning(f"{remaining_missing} missing values remain after {method} method")
                # Forward fill any remaining missing values (usually at the beginning of time series)
                processed_data = processed_data.ffill()
                # Backward fill any still remaining missing values (usually at the end of time series)
                processed_data = processed_data.bfill()
        
        except Exception as e:
            logger.error(f"Error handling missing values: {e}")
            # Fallback method: forward fill then backward fill
            processed_data = processed_data.ffill().bfill()
            
        return processed_data

    def detect_outliers(self, data: pd.DataFrame, threshold: float = 3.0, 
                       handling: str = "mark", column_subset: Optional[List] = None) -> pd.DataFrame:
        """
        Detect outliers in the data based on Z-score or modified Z-score method.
        
        Parameters:
            data (pd.DataFrame): Input data
            threshold (float): Z-score threshold for outlier detection (default: 3.0)
            handling (str): How to handle outliers: 
                "mark" (add indicator columns), 
                "remove" (set to NaN), 
                "clip" (winsorize), or
                "none" (just identify without modifying)
            column_subset (List, optional): Subset of columns to check for outliers
                
        Returns:
            pd.DataFrame: DataFrame with outlier information
        """
        if data is None or data.empty:
            logger.warning("No data provided for outlier detection")
            return data
        
        logger.info(f"Detecting outliers using Z-score method with threshold {threshold}")
        
        # Make a copy to avoid modifying the original
        processed_data = data.copy()
        outlier_info = {}
        
        try:
            # Get the columns to process
            if column_subset is None:
                # Process all numeric columns
                if isinstance(data.columns, pd.MultiIndex):
                    columns_to_process = [(level1, level2) for level1, level2 in data.columns 
                                         if pd.api.types.is_numeric_dtype(data[(level1, level2)])]
                else:
                    columns_to_process = [col for col in data.columns 
                                         if pd.api.types.is_numeric_dtype(data[col])]
            else:
                columns_to_process = column_subset
            
            # Process each column
            for col in columns_to_process:
                # Get the series
                if isinstance(col, tuple) and isinstance(data.columns, pd.MultiIndex):
                    series = data[col]
                    col_name = f"{col[0]}_{col[1]}"
                else:
                    series = data[col]
                    col_name = col
                
                # Skip non-numeric or constant columns
                if not pd.api.types.is_numeric_dtype(series) or series.nunique() <= 1:
                    continue
                
                # Use robust statistics for outlier detection (median and MAD instead of mean and std)
                median = series.median()
                # Calculate the Median Absolute Deviation
                mad = (series - median).abs().median()
                
                # Calculate modified Z-scores
                if mad > 0:
                    # Use MAD with a correction factor to estimate standard deviation
                    # (0.6745 is the correction factor for normal distribution)
                    z_scores = 0.6745 * (series - median) / mad
                else:
                    # Fallback to standard Z-scores if MAD is zero
                    z_scores = (series - series.mean()) / series.std() if series.std() > 0 else 0
                
                # Identify outliers
                outliers = z_scores.abs() > threshold
                outlier_count = outliers.sum()
                outlier_info[col_name] = {
                    'count': outlier_count,
                    'percentage': outlier_count / len(series) * 100 if len(series) > 0 else 0
                }
                
                if outlier_count > 0:
                    logger.info(f"Found {outlier_count} outliers in {col_name} ({outlier_info[col_name]['percentage']:.2f}%)")
                    
                    # Handle outliers based on specified method
                    if handling == "mark":
                        # Add binary indicator column (1 for outlier, 0 for normal)
                        if isinstance(col, tuple) and isinstance(processed_data.columns, pd.MultiIndex):
                            outlier_col = (f"{col[0]}_outlier", col[1])
                            # Check if we need to add a new column
                            if outlier_col not in processed_data.columns:
                                processed_data[outlier_col] = outliers.astype(int)
                        else:
                            outlier_col = f"{col}_outlier"
                            processed_data[outlier_col] = outliers.astype(int)
                    
                    elif handling == "remove":
                        # Set outliers to NaN
                        if isinstance(col, tuple) and isinstance(processed_data.columns, pd.MultiIndex):
                            processed_data[col] = series.mask(outliers)
                        else:
                            processed_data[col] = series.mask(outliers)
                    
                    elif handling == "clip":
                        # Winsorize (clip) outliers at threshold value
                        if mad > 0:
                            upper_bound = median + (mad * threshold / 0.6745)
                            lower_bound = median - (mad * threshold / 0.6745)
                        else:
                            upper_bound = series.mean() + (series.std() * threshold)
                            lower_bound = series.mean() - (series.std() * threshold)
                        
                        if isinstance(col, tuple) and isinstance(processed_data.columns, pd.MultiIndex):
                            processed_data[col] = series.clip(lower=lower_bound, upper=upper_bound)
                        else:
                            processed_data[col] = series.clip(lower=lower_bound, upper=upper_bound)
                    
                    elif handling == "none":
                        # Just identify outliers without modifying the data
                        pass
                    
                    else:
                        logger.warning(f"Unknown handling method: {handling}. No action taken.")
            
            # Add outlier summary
            total_outliers = sum(info['count'] for info in outlier_info.values())
            total_data_points = len(data) * len(columns_to_process)
            logger.info(f"Total outliers detected: {total_outliers} out of {total_data_points} data points " + 
                      f"({total_outliers/total_data_points:.2%})")
            
            # Store outlier info in a dataframe attribute if needed
            processed_data.attrs['outlier_info'] = outlier_info
            
        except Exception as e:
            logger.error(f"Error detecting outliers: {e}")
        
        return processed_data
    
    def verify_split_dividend_adjustments(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Verify that stock splits and dividends have been properly accounted for.
        
        Parameters:
            data (pd.DataFrame): Input price data (typically from Yahoo Finance)
                
        Returns:
            pd.DataFrame: DataFrame with verification columns added
        """
        if data is None or data.empty:
            logger.warning("No data provided for split/dividend verification")
            return data
        
        logger.info("Verifying stock splits and dividend adjustments")
        
        # Make a copy to avoid modifying the original
        verified_data = data.copy()
        
        try:
            # For yfinance data, check if we have both 'Close' and 'Adj Close' columns
            if isinstance(data.columns, pd.MultiIndex):
                tickers = data.columns.get_level_values(1).unique()
                
                for ticker in tickers:
                    if ('Close', ticker) in data.columns and ('Adj Close', ticker) in data.columns:
                        # Calculate the adjustment ratio
                        close = data[('Close', ticker)]
                        adj_close = data[('Adj Close', ticker)]
                        
                        # Where the ratio changes significantly, we have a split or dividend
                        ratio = adj_close / close
                        ratio_pct_change = ratio.pct_change().abs()
                        
                        # Identify days with significant ratio changes (likely splits or dividends)
                        significant_changes = ratio_pct_change > 0.001  # More than 0.1% change
                        
                        # Add a column to mark these days
                        verified_data[('Split_Div_Event', ticker)] = significant_changes.astype(int)
                        
                        # Log the detected events
                        event_dates = ratio_pct_change[significant_changes].index.tolist()
                        if event_dates:
                            logger.info(f"Detected {len(event_dates)} potential split/dividend events for {ticker}: {event_dates}")
            
            else:
                # For a single stock or non-MultiIndex data
                if 'Close' in data.columns and 'Adj Close' in data.columns:
                    # Calculate the adjustment ratio
                    ratio = data['Adj Close'] / data['Close']
                    ratio_pct_change = ratio.pct_change().abs()
                    
                    # Identify days with significant ratio changes
                    significant_changes = ratio_pct_change > 0.001
                    
                    # Add a column to mark these days
                    verified_data['Split_Div_Event'] = significant_changes.astype(int)
                    
                    # Log the detected events
                    event_dates = ratio_pct_change[significant_changes].index.tolist()
                    if event_dates:
                        logger.info(f"Detected {len(event_dates)} potential split/dividend events: {event_dates}")
        
        except Exception as e:
            logger.error(f"Error verifying split/dividend adjustments: {e}")
        
        return verified_data


class FeatureEngineer:
    """
    Creates financial features and technical indicators for market data.
    
    This class implements methods to calculate various technical indicators,
    normalize data, and calculate returns for financial time series data.
    """
    
    def __init__(self):
        """Initialize the FeatureEngineer."""
        logger.info("Initializing FeatureEngineer")
    
    def calculate_technical_indicators(self, data: pd.DataFrame, indicators: Optional[List[str]] = None, 
                                 price_col: str = 'Close', volume_col: str = 'Volume') -> pd.DataFrame:
        """
        Calculate technical indicators (OPTIMIZED VERSION).
        """
        if data is None or data.empty:
            logger.warning("No data provided for technical indicator calculation")
            return data
        
        # Default indicators if none specified
        if indicators is None:
            indicators = ["sma_20", "ema_50", "bollinger_20_2", "rsi_14", "macd_12_26_9"]
        
        logger.info(f"Calculating technical indicators: {indicators}")
        
        # Make a copy to avoid modifying the original
        feature_data = data.copy()
        
        # Process each ticker if we have MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            # Get tickers from the first level (skip outlier columns)
            tickers = [ticker for ticker in data.columns.get_level_values(0).unique() 
                    if not ticker.endswith('_outlier')]
            
            for ticker in tickers:
                if (ticker, price_col) in data.columns:
                    price_series = data[(ticker, price_col)]
                    volume_series = data[(ticker, volume_col)] if (ticker, volume_col) in data.columns else None
                    self._add_indicators(feature_data, price_series, indicators, ticker, volume_series)
                else:
                    logger.warning(f"No '{price_col}' column found for ticker {ticker}")
        else:
            # If we have a single series, calculate indicators directly
            if price_col in data.columns:
                price_series = data[price_col]
                volume_series = data[volume_col] if volume_col in data.columns else None
                self._add_indicators(feature_data, price_series, indicators, None, volume_series)
            else:
                logger.warning(f"No '{price_col}' column found for indicator calculation")
        
        return feature_data
    
    def _add_indicators(self, df: pd.DataFrame, price_series: pd.Series, indicators: List[str], 
                  ticker: Optional[str] = None, volume_series: Optional[pd.Series] = None) -> None:
        """
        Add technical indicators to the dataframe (OPTIMIZED VERSION).
        
        This version collects all indicators first, then adds them in one batch
        to avoid DataFrame fragmentation.
        """
        # FIXED: Collect all new columns first, then add them all at once
        new_columns = {}
        
        # Handle each indicator
        for indicator in indicators:
            try:
                parts = indicator.lower().split('_')
                indicator_type = parts[0]
                
                # Simple Moving Average
                if indicator_type == "sma" and len(parts) >= 2:
                    window = int(parts[1])
                    sma = price_series.rolling(window=window).mean()
                    col_name = (ticker, f'SMA_{window}') if ticker else f'SMA_{window}'
                    new_columns[col_name] = sma
                
                # Exponential Moving Average
                elif indicator_type == "ema" and len(parts) >= 2:
                    window = int(parts[1])
                    ema = price_series.ewm(span=window, adjust=False).mean()
                    col_name = (ticker, f'EMA_{window}') if ticker else f'EMA_{window}'
                    new_columns[col_name] = ema
                
                # Bollinger Bands
                elif indicator_type == "bollinger" and len(parts) >= 3:
                    window = int(parts[1])
                    std_dev = float(parts[2])
                    sma = price_series.rolling(window=window).mean()
                    std = price_series.rolling(window=window).std()
                    upper_band = sma + (std * std_dev)
                    lower_band = sma - (std * std_dev)
                    
                    # Add all Bollinger Band components
                    if ticker:
                        new_columns[(ticker, f'BB_SMA_{window}')] = sma
                        new_columns[(ticker, f'BB_Upper_{window}_{std_dev}')] = upper_band
                        new_columns[(ticker, f'BB_Lower_{window}_{std_dev}')] = lower_band
                    else:
                        new_columns[f'BB_SMA_{window}'] = sma
                        new_columns[f'BB_Upper_{window}_{std_dev}'] = upper_band
                        new_columns[f'BB_Lower_{window}_{std_dev}'] = lower_band
                
                # Relative Strength Index
                elif indicator_type == "rsi" and len(parts) >= 2:
                    window = int(parts[1])
                    delta = price_series.diff()
                    gain = delta.clip(lower=0)
                    loss = -delta.clip(upper=0)
                    
                    # First average
                    avg_gain = gain.rolling(window=window).mean()
                    avg_loss = loss.rolling(window=window).mean()
                    
                    # Subsequent averages
                    avg_gain = avg_gain.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
                    avg_loss = avg_loss.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
                    
                    # Handle division by zero
                    rs = avg_gain / avg_loss.replace(0, np.finfo(float).eps)
                    rsi = 100 - (100 / (1 + rs))
                    
                    col_name = (ticker, f'RSI_{window}') if ticker else f'RSI_{window}'
                    new_columns[col_name] = rsi
                
                # Moving Average Convergence Divergence
                elif indicator_type == "macd":
                    # Default parameters
                    fast_period = 12
                    slow_period = 26
                    signal_period = 9
                    
                    # Custom parameters if provided
                    if len(parts) >= 4:
                        fast_period = int(parts[1])
                        slow_period = int(parts[2])
                        signal_period = int(parts[3])
                    
                    # Calculate MACD components
                    fast_ema = price_series.ewm(span=fast_period, adjust=False).mean()
                    slow_ema = price_series.ewm(span=slow_period, adjust=False).mean()
                    macd_line = fast_ema - slow_ema
                    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
                    macd_histogram = macd_line - signal_line
                    
                    # Add all MACD components
                    if ticker:
                        new_columns[(ticker, f'MACD_Line_{fast_period}_{slow_period}')] = macd_line
                        new_columns[(ticker, f'MACD_Signal_{fast_period}_{slow_period}_{signal_period}')] = signal_line
                        new_columns[(ticker, f'MACD_Hist_{fast_period}_{slow_period}_{signal_period}')] = macd_histogram
                    else:
                        new_columns[f'MACD_Line_{fast_period}_{slow_period}'] = macd_line
                        new_columns[f'MACD_Signal_{fast_period}_{slow_period}_{signal_period}'] = signal_line
                        new_columns[f'MACD_Hist_{fast_period}_{slow_period}_{signal_period}'] = macd_histogram
                
                # On-Balance Volume
                elif indicator_type == "obv":
                    if volume_series is not None:
                        # Calculate OBV
                        price_change = price_series.diff()
                        obv = pd.Series(index=price_series.index, dtype=float)
                        obv.iloc[0] = 0
                        
                        # OBV calculation
                        for i in range(1, len(price_series)):
                            if price_change.iloc[i] > 0:
                                obv.iloc[i] = obv.iloc[i-1] + volume_series.iloc[i]
                            elif price_change.iloc[i] < 0:
                                obv.iloc[i] = obv.iloc[i-1] - volume_series.iloc[i]
                            else:
                                obv.iloc[i] = obv.iloc[i-1]
                        
                        col_name = (ticker, 'OBV') if ticker else 'OBV'
                        new_columns[col_name] = obv
                
                # Stochastic Oscillator
                elif indicator_type == "stoch" and len(parts) >= 3:
                    k_period = int(parts[1])
                    d_period = int(parts[2])
                    slowing = int(parts[3]) if len(parts) >= 4 else 3
                    
                    # For stochastic oscillator, we need high and low prices
                    if ticker and (ticker, 'High') in df.columns and (ticker, 'Low') in df.columns:
                        high = df[(ticker, 'High')]
                        low = df[(ticker, 'Low')]
                        
                        # Calculate %K
                        lowest_low = low.rolling(window=k_period).min()
                        highest_high = high.rolling(window=k_period).max()
                        
                        # Avoid division by zero
                        denom = highest_high - lowest_low
                        denom_safe = denom.replace(0, np.finfo(float).eps)
                        
                        stoch_k = 100 * ((price_series - lowest_low) / denom_safe)
                        
                        # Apply slowing if needed
                        if slowing > 1:
                            stoch_k = stoch_k.rolling(window=slowing).mean()
                        
                        # Calculate %D (SMA of %K)
                        stoch_d = stoch_k.rolling(window=d_period).mean()
                        
                        new_columns[(ticker, f'Stoch_K_{k_period}_{slowing}')] = stoch_k
                        new_columns[(ticker, f'Stoch_D_{k_period}_{d_period}_{slowing}')] = stoch_d
                        
            except Exception as e:
                logger.error(f"Error calculating indicator {indicator}: {e}")
        
        # OPTIMIZED: Add all new columns at once using pd.concat
        if new_columns:
            if isinstance(df.columns, pd.MultiIndex):
                # For MultiIndex DataFrames
                new_df = pd.DataFrame(new_columns, index=df.index)
                # Use pd.concat to add all columns at once
                result_df = pd.concat([df, new_df], axis=1)
                # Copy the result back to the original DataFrame
                for col in new_df.columns:
                    df[col] = new_df[col]
            else:
                # For regular DataFrames
                new_df = pd.DataFrame(new_columns, index=df.index)
                for col, values in new_columns.items():
                    df[col] = values
    
    def normalize_data(self, data: pd.DataFrame, method: str = "z-score", 
                     column_subset: Optional[List] = None) -> pd.DataFrame:
        """
        Normalize financial time series data.
        
        Parameters:
            data (pd.DataFrame): Input data
            method (str): Normalization method
                Options: "z-score", "min-max", "robust", "decimal", "percent", "log", "box-cox"
            column_subset (List, optional): Subset of columns to normalize
                
        Returns:
            pd.DataFrame: Normalized data
        """
        if data is None or data.empty:
            logger.warning("No data provided for normalization")
            return data
        
        logger.info(f"Normalizing data using method: {method}")
        
        # Make a copy to avoid modifying the original
        normalized_data = data.copy()
        
        # Get columns to normalize
        if column_subset is None:
            # Process all numeric columns
            if isinstance(data.columns, pd.MultiIndex):
                columns_to_process = [(level1, level2) for level1, level2 in data.columns 
                                     if pd.api.types.is_numeric_dtype(data[(level1, level2)])]
            else:
                columns_to_process = [col for col in data.columns 
                                     if pd.api.types.is_numeric_dtype(data[col])]
        else:
            columns_to_process = column_subset
        
        # Select the appropriate scaler based on the method
        if method == "z-score":
            scaler = StandardScaler()
        elif method == "min-max":
            scaler = MinMaxScaler(feature_range=(0, 1))
        elif method == "robust":
            scaler = RobustScaler()
        else:
            scaler = None  # Custom methods
        
        # Apply normalization to each column
        for col in columns_to_process:
            try:
                # Extract the series
                if isinstance(col, tuple) and isinstance(data.columns, pd.MultiIndex):
                    series = data[col]
                else:
                    series = data[col]
                
                # Skip constant or almost constant series
                if series.nunique() <= 1:
                    continue
                
                # Skip series with too many NaN values
                if series.isna().mean() > 0.5:
                    logger.warning(f"Skipping normalization for {col} due to too many missing values")
                    continue
                
                # Fill NaN temporarily for normalization
                has_nan = series.isna().any()
                if has_nan:
                    series_no_nan = series.fillna(series.median())
                else:
                    series_no_nan = series
                
                # Apply the selected normalization method
                if method == "z-score" or method == "min-max" or method == "robust":
                    # Use scikit-learn scaler
                    normalized_values = scaler.fit_transform(series_no_nan.values.reshape(-1, 1)).flatten()
                
                elif method == "decimal":
                    # Decimal scaling
                    max_abs = np.max(np.abs(series_no_nan))
                    scale = 10 ** np.ceil(np.log10(max_abs)) if max_abs > 0 else 1
                    normalized_values = series_no_nan / scale
                
                elif method == "percent":
                    # Express as percentage of the first value
                    if series_no_nan.iloc[0] != 0:
                        normalized_values = (series_no_nan / series_no_nan.iloc[0]) * 100
                    else:
                        # If first value is zero, use the first non-zero value
                        first_nonzero = series_no_nan.replace(0, np.nan).first_valid_index()
                        if first_nonzero is not None:
                            normalized_values = (series_no_nan / series_no_nan.loc[first_nonzero]) * 100
                        else:
                            logger.warning(f"Cannot normalize {col} using percent method (all zeros)")
                            continue
                
                elif method == "log":
                    # Log transform (handling negative values)
                    min_val = series_no_nan.min()
                    if min_val <= 0:
                        # Shift to make all values positive
                        offset = abs(min_val) + 1
                        normalized_values = np.log(series_no_nan + offset)
                    else:
                        normalized_values = np.log(series_no_nan)
                
                elif method == "box-cox":
                    # Box-Cox transform (requires positive values)
                    min_val = series_no_nan.min()
                    if min_val <= 0:
                        # Shift to make all values positive
                        offset = abs(min_val) + 1
                        shifted_data = series_no_nan + offset
                        normalized_values, _ = stats.boxcox(shifted_data)
                    else:
                        normalized_values, _ = stats.boxcox(series_no_nan)
                
                else:
                    logger.warning(f"Unknown normalization method: {method}. Skipping {col}")
                    continue
                
                # Restore NaN values
                if has_nan:
                    normalized_values = pd.Series(normalized_values, index=series.index)
                    normalized_values[series.isna()] = np.nan
                
                # Store normalized values
                if isinstance(col, tuple) and isinstance(normalized_data.columns, pd.MultiIndex):
                    normalized_data[col] = normalized_values
                else:
                    normalized_data[col] = normalized_values
                
            except Exception as e:
                logger.error(f"Error normalizing {col}: {e}")
        
        return normalized_data
    
    def calculate_returns(self, data: pd.DataFrame, method: str = "log", 
                    price_col: str = 'Close', suffix: str = '_Return',
                    periods: List[int] = [1]) -> pd.DataFrame:
        """
        Calculate returns from price data.
        
        Parameters:
            data (pd.DataFrame): Price data
            method (str): Return calculation method
                Options: "log", "simple", "pct_change"
            price_col (str): Column name for price data
            suffix (str): Suffix for return column names
            periods (List[int]): List of periods to calculate returns for
                
        Returns:
            pd.DataFrame: DataFrame with return data added
        """
        if data is None or data.empty:
            logger.warning("No data provided for return calculation")
            return data
        
        logger.info(f"Calculating returns using method: {method}")
        
        # Make a copy to avoid modifying the original
        returns_data = data.copy()
        
        try:
            # Process each column
            if isinstance(data.columns, pd.MultiIndex):
                # First, determine the structure of the MultiIndex
                level0_values = set(data.columns.get_level_values(0).unique())
                level1_values = set(data.columns.get_level_values(1).unique())
                
                # Check if price_col is in level0 or level1
                if price_col in level0_values:
                    # Structure is (attribute, ticker)
                    logger.info("Detected MultiIndex structure: (attribute, ticker)")
                    tickers = data.columns.get_level_values(1).unique()
                    
                    for ticker in tickers:
                        if (price_col, ticker) in data.columns:
                            price_series = data[(price_col, ticker)]
                            if not price_series.empty and not price_series.isnull().all():
                                for period in periods:
                                    period_suffix = f"{period}D" if period > 1 else ""
                                    return_col = (f"{price_col}{suffix}{period_suffix}", ticker)
                                    returns_data[return_col] = self._calculate_return_series(
                                        price_series, method, period
                                    )
                elif price_col in level1_values:
                    # Structure is (ticker, attribute)
                    logger.info("Detected MultiIndex structure: (ticker, attribute)")
                    tickers = data.columns.get_level_values(0).unique()
                    
                    for ticker in tickers:
                        if (ticker, price_col) in data.columns:
                            price_series = data[(ticker, price_col)]
                            if not price_series.empty and not price_series.isnull().all():
                                for period in periods:
                                    period_suffix = f"{period}D" if period > 1 else ""
                                    return_col = (ticker, f"{price_col}{suffix}{period_suffix}")
                                    returns_data[return_col] = self._calculate_return_series(
                                        price_series, method, period
                                    )
                else:
                    # Look for columns containing price_col
                    columns_found = False
                    
                    # Check if any column contains the price_col string
                    for col in data.columns:
                        if price_col in str(col):
                            columns_found = True
                            break
                    
                    if columns_found:
                        logger.info(f"Found columns containing '{price_col}' but not in expected format")
                        # Create flattened DataFrame for processing
                        flat_data = pd.DataFrame(index=data.index)
                        
                        # Try to extract price columns by name pattern
                        for col in data.columns:
                            if price_col in str(col):
                                # Extract ticker from column name
                                if isinstance(col, tuple) and len(col) == 2:
                                    if col[0] == price_col:
                                        ticker = col[1]
                                        flat_key = f"{ticker}_{price_col}"
                                    elif col[1] == price_col:
                                        ticker = col[0]
                                        flat_key = f"{ticker}_{price_col}"
                                    else:
                                        # Skip if neither element is exactly price_col
                                        continue
                                    
                                    flat_data[flat_key] = data[col]
                        
                        # Calculate returns for flattened data
                        if not flat_data.empty:
                            for col in flat_data.columns:
                                ticker = col.split('_')[0]
                                for period in periods:
                                    period_suffix = f"{period}D" if period > 1 else ""
                                    return_col = f"{ticker}_{price_col}{suffix}{period_suffix}"
                                    returns_data[return_col] = self._calculate_return_series(
                                        flat_data[col], method, period
                                    )
                    else:
                        logger.warning(f"No {price_col} column found for return calculation")
            else:
                # Handle standard columns
                if price_col in data.columns:
                    price_series = data[price_col]
                    for period in periods:
                        period_suffix = f"{period}D" if period > 1 else ""
                        return_col = f"{price_col}{suffix}{period_suffix}"
                        returns_data[return_col] = self._calculate_return_series(
                            price_series, method, period
                        )
                else:
                    # Check for columns that contain both stock name and price_col
                    columns_with_price = [col for col in data.columns if price_col in col]
                    
                    if columns_with_price:
                        for col in columns_with_price:
                            # Try to extract ticker from column name
                            parts = col.split('_')
                            if len(parts) > 1 and price_col in parts:
                                # Assume format is either ticker_price or price_ticker
                                if parts[0] == price_col:
                                    ticker = parts[1]
                                else:
                                    ticker = parts[0]
                                    
                                for period in periods:
                                    period_suffix = f"{period}D" if period > 1 else ""
                                    return_col = f"{ticker}_{price_col}{suffix}{period_suffix}"
                                    returns_data[return_col] = self._calculate_return_series(
                                        data[col], method, period
                                    )
                    else:
                        logger.warning(f"No {price_col} column found for return calculation")
            
        except Exception as e:
            logger.error(f"Error calculating returns: {e}")
        
        return returns_data
    
    def _calculate_return_series(self, price_series: pd.Series, method: str, period: int = 1) -> pd.Series:
        """
        Calculate returns for a price series.
        
        Parameters:
            price_series (pd.Series): Price series
            method (str): Return calculation method
            period (int): Period for return calculation
            
        Returns:
            pd.Series: Return series
        """
        if method == "log":
            # Log returns: ln(P_t / P_{t-period})
            returns = np.log(price_series / price_series.shift(period))
        elif method == "simple":
            # Simple returns: (P_t / P_{t-period}) - 1
            returns = (price_series / price_series.shift(period)) - 1
        elif method == "pct_change":
            # Percentage change (same as simple returns)
            returns = price_series.pct_change(periods=period)
        else:
            logger.warning(f"Unknown return calculation method: {method}. Using log returns.")
            returns = np.log(price_series / price_series.shift(period))
        
        return returns


class TimeSeriesSynchronizer:
    """
    Synchronizes time series data with different frequencies.
    
    This class provides methods to align and merge financial time series data
    with different frequencies (e.g., daily stock data with monthly macro data).
    """
    
    def __init__(self):
        """Initialize the TimeSeriesSynchronizer."""
        logger.info("Initializing TimeSeriesSynchronizer")
    
    def synchronize_series(self, stock_data: pd.DataFrame, macro_data: pd.DataFrame, 
                         method: str = "last") -> pd.DataFrame:
        """
        Synchronize stock data and macroeconomic data.
        
        Parameters:
            stock_data (pd.DataFrame): Stock price data (typically daily)
            macro_data (pd.DataFrame): Macroeconomic data (monthly/quarterly)
            method (str): Method for synchronization
                Options: "last", "linear", "ffill", "nearest"
                
        Returns:
            pd.DataFrame: Merged data with aligned frequencies
        """
        if stock_data is None or stock_data.empty:
            logger.warning("No stock data provided for synchronization")
            return stock_data
        
        if macro_data is None or macro_data.empty:
            logger.warning("No macroeconomic data provided for synchronization")
            return stock_data
        
        logger.info(f"Synchronizing time series using method: {method}")
        
        try:
            # Make sure both dataframes have datetime index
            if not isinstance(stock_data.index, pd.DatetimeIndex):
                stock_data.index = pd.to_datetime(stock_data.index)
            
            if not isinstance(macro_data.index, pd.DatetimeIndex):
                macro_data.index = pd.to_datetime(macro_data.index)
            
            # Determine the frequency of each dataframe
            stock_freq = self._determine_frequency(stock_data)
            macro_freq = self._determine_frequency(macro_data)
            
            logger.info(f"Detected frequencies: stock data = {stock_freq}, macro data = {macro_freq}")
            
            # Choose appropriate resampling parameters based on frequencies
            if method == "last":
                # Take the last known value for each period
                resampled_macro = macro_data.resample(stock_freq).last()
                # Forward fill missing values
                filled_macro = resampled_macro.ffill()
            
            elif method == "linear":
                # Linear interpolation
                resampled_macro = macro_data.resample(stock_freq).asfreq()
                filled_macro = resampled_macro.interpolate(method='linear')
            
            elif method == "ffill":
                # Forward fill
                resampled_macro = macro_data.resample(stock_freq).asfreq()
                filled_macro = resampled_macro.ffill()
            
            elif method == "nearest":
                # Nearest value
                resampled_macro = macro_data.resample(stock_freq).asfreq()
                # For each missing value, find the nearest available value
                for col in resampled_macro.columns:
                    mask = resampled_macro[col].isna()
                    if mask.any():
                        idx = resampled_macro.index[mask]
                        # Get nearest available dates for each missing value
                        for date in idx:
                            # Find nearest date that has data
                            nearest_date = self._find_nearest_date(date, macro_data.index)
                            if nearest_date is not None:
                                resampled_macro.loc[date, col] = macro_data.loc[nearest_date, col]
                
                filled_macro = resampled_macro.ffill()
            
            else:
                logger.warning(f"Unknown synchronization method: {method}. Using last value.")
                resampled_macro = macro_data.resample(stock_freq).last()
                filled_macro = resampled_macro.ffill()
            
            # Make sure indices match
            valid_dates = stock_data.index.intersection(filled_macro.index)
            stock_aligned = stock_data.loc[valid_dates]
            macro_aligned = filled_macro.loc[valid_dates]
            
            # Check for any remaining NaN values
            nan_pct = macro_aligned.isna().mean().mean()
            if nan_pct > 0:
                logger.warning(f"After synchronization, {nan_pct:.2%} of macro data is still NaN")
                # Final forward fill for any remaining NaN values
                macro_aligned = macro_aligned.ffill()
            
            # Merge the data
            # For MultiIndex columns in stock data
            if isinstance(stock_aligned.columns, pd.MultiIndex):
                # Create column prefix for macro data to avoid name conflicts
                macro_columns = pd.MultiIndex.from_product([['Macro'], macro_aligned.columns])
                macro_aligned.columns = macro_columns
            
            # Concatenate along columns
            merged_data = pd.concat([stock_aligned, macro_aligned], axis=1)
            
            logger.info(f"Synchronized data shape: {merged_data.shape}")
            return merged_data
        
        except Exception as e:
            logger.error(f"Error synchronizing time series: {e}")
            return stock_data
    
    def _determine_frequency(self, data: pd.DataFrame) -> str:
        """
        Determine the frequency of a time series.
        
        Parameters:
            data (pd.DataFrame): Time series data
            
        Returns:
            str: Pandas frequency string ('D' for daily, 'M' for monthly, etc.)
        """
        if len(data) <= 1:
            return 'D'  # Default to daily for very short series
        
        # Get the median time difference between consecutive points
        time_diff = data.index.to_series().diff().median()
        
        # Convert to days
        days = time_diff.days
        
        if days < 1:
            return 'D'  # Daily (or intraday)
        elif days < 15:
            return 'D'  # Daily
        elif days < 45:
            return 'M'  # Monthly
        elif days < 135:
            return 'Q'  # Quarterly
        else:
            return 'A'  # Annual
    
    def _find_nearest_date(self, target_date: pd.Timestamp, date_index: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
        """
        Find the nearest date in a DatetimeIndex.
        
        Parameters:
            target_date (pd.Timestamp): Target date
            date_index (pd.DatetimeIndex): Index of available dates
            
        Returns:
            pd.Timestamp or None: Nearest date in the index
        """
        if date_index.empty:
            return None
        
        # Calculate absolute time difference
        time_diff = abs(date_index - target_date)
        
        # Find index of minimum time difference
        idx = time_diff.argmin()
        
        return date_index[idx]


class DatasetSplitter:
    """
    Handles time series data splitting for training, validation, and testing.
    
    This class implements methods for splitting time series data into training,
    validation, and test sets with prevention of temporal leakage.
    """
    
    def __init__(self):
        """Initialize the DatasetSplitter."""
        logger.info("Initializing DatasetSplitter")
    
    def split_by_date(self, data: pd.DataFrame, train_end: str, val_end: str, 
                     test_end: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split time series data into training, validation, and test sets by date.
        
        Parameters:
            data (pd.DataFrame): Time series data
            train_end (str): End date for training set (YYYY-MM-DD)
            val_end (str): End date for validation set (YYYY-MM-DD)
            test_end (str, optional): End date for test set
                
        Returns:
            tuple: (train_data, val_data, test_data)
        """
        if data is None or data.empty:
            logger.warning("No data provided for splitting")
            return None, None, None
        
        logger.info(f"Splitting data by date: train_end={train_end}, val_end={val_end}, test_end={test_end}")
        
        try:
            # Ensure we have a DatetimeIndex
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # Get the end dates
            train_end_date = pd.to_datetime(train_end)
            val_end_date = pd.to_datetime(val_end)
            
            if test_end is not None:
                test_end_date = pd.to_datetime(test_end)
            else:
                test_end_date = data.index[-1]
            
            # Split the data
            train_data = data[data.index <= train_end_date]
            val_data = data[(data.index > train_end_date) & (data.index <= val_end_date)]
            test_data = data[(data.index > val_end_date) & (data.index <= test_end_date)]
            
            logger.info(f"Split sizes: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
            
            # Verify splits are non-empty
            if len(train_data) == 0:
                logger.warning("Training set is empty. Check date range.")
            if len(val_data) == 0:
                logger.warning("Validation set is empty. Check date range.")
            if len(test_data) == 0:
                logger.warning("Test set is empty. Check date range.")
            
            # Check for temporal leakage
            if self._check_temporal_overlap(train_data.index, val_data.index):
                logger.warning("Temporal overlap detected between training and validation sets")
            if self._check_temporal_overlap(val_data.index, test_data.index):
                logger.warning("Temporal overlap detected between validation and test sets")
            
            # Verify chronological order of splits
            if not train_data.empty and not val_data.empty:
                if train_data.index[-1] >= val_data.index[0]:
                    logger.warning("Training set should end before validation set begins")
            
            if not val_data.empty and not test_data.empty:
                if val_data.index[-1] >= test_data.index[0]:
                    logger.warning("Validation set should end before test set begins")
            
            return train_data, val_data, test_data
        
        except Exception as e:
            logger.error(f"Error splitting data by date: {e}")
            return None, None, None
    
    def split_by_ratio(self, data: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split time series data into training, validation, and test sets by ratio.
        
        Parameters:
            data (pd.DataFrame): Time series data
            train_ratio (float): Proportion for training set
            val_ratio (float): Proportion for validation set
                
        Returns:
            tuple: (train_data, val_data, test_data)
        """
        if data is None or data.empty:
            logger.warning("No data provided for splitting")
            return None, None, None
        
        logger.info(f"Splitting data by ratio: train={train_ratio}, val={val_ratio}, test={1-train_ratio-val_ratio}")
        
        try:
            # Ensure that the ratios sum to less than or equal to 1
            if train_ratio + val_ratio > 1:
                logger.warning("Train and validation ratios sum to more than 1. Adjusting values.")
                total = train_ratio + val_ratio
                train_ratio = train_ratio / total * 0.9
                val_ratio = val_ratio / total * 0.9
            
            # Calculate split indices
            n = len(data)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
            
            # Sort the data by index to ensure chronological order
            if isinstance(data.index, pd.DatetimeIndex):
                data = data.sort_index()
            
            # Split the data
            train_data = data.iloc[:train_end].copy()
            val_data = data.iloc[train_end:val_end].copy()
            test_data = data.iloc[val_end:].copy()
            
            logger.info(f"Split sizes: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
            
            return train_data, val_data, test_data
        
        except Exception as e:
            logger.error(f"Error splitting data by ratio: {e}")
            return None, None, None
    
    def split_for_time_series(self, data: pd.DataFrame, target_col: str, sequence_length: int, 
                            train_ratio: float = 0.7, val_ratio: float = 0.1, 
                            stride: int = 1) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Split time series data into sequences for time series forecasting.
        
        Parameters:
            data (pd.DataFrame): Time series data
            target_col (str): Column name for the target variable
            sequence_length (int): Length of input sequences
            train_ratio (float): Proportion for training set
            val_ratio (float): Proportion for validation set
            stride (int): Step size for creating sequences
                
        Returns:
            tuple: (train_data, val_data, test_data) each containing 'X' and 'y' keys
        """
        if data is None or data.empty:
            logger.warning("No data provided for sequence splitting")
            return None, None, None
        
        logger.info(f"Creating sequences with length {sequence_length} and stride {stride}")
        
        try:
            # First, split the data using ratios
            train_df, val_df, test_df = self.split_by_ratio(data, train_ratio, val_ratio)
            
            # Convert to sequences
            train_data = self._create_sequences(train_df, target_col, sequence_length, stride)
            val_data = self._create_sequences(val_df, target_col, sequence_length, stride)
            test_data = self._create_sequences(test_df, target_col, sequence_length, stride)
            
            logger.info(f"Created sequences: train={len(train_data['X'])}, val={len(val_data['X'])}, test={len(test_data['X'])}")
            
            return train_data, val_data, test_data
        
        except Exception as e:
            logger.error(f"Error creating sequences: {e}")
            return None, None, None
    
    def verify_consistency(self, train_data: pd.DataFrame, val_data: pd.DataFrame, 
                          test_data: pd.DataFrame) -> Dict[str, bool]:
        """
        Verify statistical consistency between training, validation, and test sets.
        
        Parameters:
            train_data (pd.DataFrame): Training data
            val_data (pd.DataFrame): Validation data
            test_data (pd.DataFrame): Test data
                
        Returns:
            Dict[str, bool]: Dictionary with verification results
        """
        if train_data is None or train_data.empty:
            logger.warning("No training data provided for consistency verification")
            return {"valid": False, "reason": "No training data"}
        
        if val_data is None or val_data.empty:
            logger.warning("No validation data provided for consistency verification")
            return {"valid": False, "reason": "No validation data"}
        
        if test_data is None or test_data.empty:
            logger.warning("No test data provided for consistency verification")
            return {"valid": False, "reason": "No test data"}
        
        logger.info("Verifying statistical consistency between data splits")
        
        results = {"valid": True, "details": {}}
        
        try:
            # Get common columns (numeric only)
            if isinstance(train_data.columns, pd.MultiIndex):
                # For MultiIndex columns, we need to check both levels
                train_cols = [(level1, level2) for level1, level2 in train_data.columns 
                             if pd.api.types.is_numeric_dtype(train_data[(level1, level2)])]
                val_cols = [(level1, level2) for level1, level2 in val_data.columns 
                           if pd.api.types.is_numeric_dtype(val_data[(level1, level2)])]
                test_cols = [(level1, level2) for level1, level2 in test_data.columns 
                            if pd.api.types.is_numeric_dtype(test_data[(level1, level2)])]
            else:
                train_cols = [col for col in train_data.columns 
                             if pd.api.types.is_numeric_dtype(train_data[col])]
                val_cols = [col for col in val_data.columns 
                           if pd.api.types.is_numeric_dtype(val_data[col])]
                test_cols = [col for col in test_data.columns 
                            if pd.api.types.is_numeric_dtype(test_data[col])]
            
            # Find common columns
            common_cols = list(set(train_cols) & set(val_cols) & set(test_cols))
            
            if not common_cols:
                logger.warning("No common numeric columns found in datasets")
                return {"valid": False, "reason": "No common numeric columns"}
            
            # Compare distributions for each column
            column_results = {}
            
            for col in common_cols:
                col_name = col if not isinstance(col, tuple) else f"{col[0]}_{col[1]}"
                
                # Get the data for this column
                train_values = train_data[col].dropna()
                val_values = val_data[col].dropna()
                test_values = test_data[col].dropna()
                
                # Skip if any dataset has too few values
                min_required = 20
                if len(train_values) < min_required or len(val_values) < min_required or len(test_values) < min_required:
                    logger.warning(f"Skipping {col_name} due to insufficient data")
                    continue
                
                # 1. Compare basic statistics
                train_stats = {
                    "mean": train_values.mean(),
                    "std": train_values.std(),
                    "min": train_values.min(),
                    "max": train_values.max(),
                    "median": train_values.median(),
                    "skew": train_values.skew(),
                    "kurt": train_values.kurtosis()
                }
                
                val_stats = {
                    "mean": val_values.mean(),
                    "std": val_values.std(),
                    "min": val_values.min(),
                    "max": val_values.max(),
                    "median": val_values.median(),
                    "skew": val_values.skew(),
                    "kurt": val_values.kurtosis()
                }
                
                test_stats = {
                    "mean": test_values.mean(),
                    "std": test_values.std(),
                    "min": test_values.min(),
                    "max": test_values.max(),
                    "median": test_values.median(),
                    "skew": test_values.skew(),
                    "kurt": test_values.kurtosis()
                }
                
                # 2. Perform statistical tests
                # Check normality first
                _, p_value_train = stats.shapiro(train_values) if len(train_values) <= 5000 else (0, 0)
                _, p_value_val = stats.shapiro(val_values) if len(val_values) <= 5000 else (0, 0)
                _, p_value_test = stats.shapiro(test_values) if len(test_values) <= 5000 else (0, 0)
                
                # Is the data normal? (p-value > 0.05 suggests normality)
                is_normal = p_value_train > 0.05 and p_value_val > 0.05 and p_value_test > 0.05
                
                # Choose appropriate test based on normality
                if is_normal:
                    # For normal data, use t-test
                    _, p_train_val = stats.ttest_ind(train_values, val_values, equal_var=False)
                    _, p_val_test = stats.ttest_ind(val_values, test_values, equal_var=False)
                    _, p_train_test = stats.ttest_ind(train_values, test_values, equal_var=False)
                    test_type = "t-test"
                else:
                    # For non-normal data, use Mann-Whitney U test
                    _, p_train_val = stats.mannwhitneyu(train_values, val_values, alternative='two-sided')
                    _, p_val_test = stats.mannwhitneyu(val_values, test_values, alternative='two-sided')
                    _, p_train_test = stats.mannwhitneyu(train_values, test_values, alternative='two-sided')
                    test_type = "Mann-Whitney U"
                
                # 3. Perform Kolmogorov-Smirnov test
                _, p_ks_train_val = stats.ks_2samp(train_values, val_values)
                _, p_ks_val_test = stats.ks_2samp(val_values, test_values)
                _, p_ks_train_test = stats.ks_2samp(train_values, test_values)
                
                # Consistency threshold
                alpha = 0.01  # More lenient than 0.05 to avoid false positives
                
                # Results for this column
                column_results[col_name] = {
                    "statistics": {
                        "train": train_stats,
                        "val": val_stats,
                        "test": test_stats
                    },
                    "statistical_tests": {
                        "test_type": test_type,
                        "p_train_val": p_train_val,
                        "p_val_test": p_val_test,
                        "p_train_test": p_train_test,
                        "consistent_train_val": p_train_val > alpha,
                        "consistent_val_test": p_val_test > alpha,
                        "consistent_train_test": p_train_test > alpha
                    },
                    "distribution_tests": {
                        "test_type": "Kolmogorov-Smirnov",
                        "p_train_val": p_ks_train_val,
                        "p_val_test": p_ks_val_test,
                        "p_train_test": p_ks_train_test,
                        "consistent_train_val": p_ks_train_val > alpha,
                        "consistent_val_test": p_ks_val_test > alpha,
                        "consistent_train_test": p_ks_train_test > alpha
                    },
                    "overall_consistent": (
                        p_train_val > alpha and 
                        p_val_test > alpha and 
                        p_train_test > alpha
                    ) or (
                        p_ks_train_val > alpha and 
                        p_ks_val_test > alpha and 
                        p_ks_train_test > alpha
                    )
                }
                
                if not column_results[col_name]["overall_consistent"]:
                    logger.warning(f"Statistical inconsistency detected in {col_name}")
                    results["valid"] = False
            
            # Save detailed results
            results["details"] = column_results
            
            # Summarize results
            num_consistent = sum(1 for r in column_results.values() if r["overall_consistent"])
            total_columns = len(column_results)
            
            if total_columns > 0:
                consistency_ratio = num_consistent / total_columns
                results["consistency_ratio"] = consistency_ratio
                logger.info(f"Overall consistency: {num_consistent}/{total_columns} columns ({consistency_ratio:.1%})")
                
                # Final validation is OK if at least 80% of columns are consistent
                results["valid"] = consistency_ratio >= 0.8
            else:
                results["valid"] = False
                results["reason"] = "No valid columns for comparison"
            
            return results
        
        except Exception as e:
            logger.error(f"Error verifying consistency: {e}")
            return {"valid": False, "reason": str(e)}
    
    def _check_temporal_overlap(self, index1: pd.DatetimeIndex, index2: pd.DatetimeIndex) -> bool:
        """
        Check if there is any temporal overlap between two DatetimeIndex objects.
        
        Parameters:
            index1 (pd.DatetimeIndex): First index
            index2 (pd.DatetimeIndex): Second index
            
        Returns:
            bool: True if overlap exists, False otherwise
        """
        if index1.empty or index2.empty:
            return False
        
        # Check for any common dates
        common_dates = index1.intersection(index2)
        
        return len(common_dates) > 0
    
    def _create_sequences(self, data: pd.DataFrame, target_col: str, sequence_length: int, 
                        stride: int = 1) -> Dict[str, np.ndarray]:
        """
        Create sequences for time series forecasting.
        
        Parameters:
            data (pd.DataFrame): Time series data
            target_col (str): Column name for the target variable
            sequence_length (int): Length of input sequences
            stride (int): Step size for creating sequences
            
        Returns:
            Dict[str, np.ndarray]: Dictionary with 'X' and 'y' keys
        """
        if len(data) <= sequence_length:
            logger.warning(f"Data length {len(data)} is not greater than sequence length {sequence_length}")
            return {'X': np.array([]), 'y': np.array([])}
        
        # Extract features and target
        if isinstance(target_col, tuple) and isinstance(data.columns, pd.MultiIndex):
            y = data[target_col].values
            # Use all columns except the target as features
            X = data.drop(columns=[target_col]).values
        else:
            y = data[target_col].values
            # Use all columns except the target as features
            X = data.drop(columns=[target_col]).values
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for i in range(0, len(data) - sequence_length, stride):
            X_sequences.append(X[i:i+sequence_length])
            y_sequences.append(y[i+sequence_length])
        
        return {
            'X': np.array(X_sequences),
            'y': np.array(y_sequences)
        }


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create sample price data
    dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
    prices = 100 + np.cumsum(np.random.normal(0, 1, 100))
    data = pd.DataFrame({'Close': prices}, index=dates)
    
    # Initialize preprocessors
    cleaner = DataCleaner()
    engineer = FeatureEngineer()
    splitter = DatasetSplitter()
    
    # Clean data
    data = cleaner.handle_missing_values(data)
    
    # Calculate returns
    returns = engineer.calculate_returns(data, method="log")
    print("Returns:")
    print(returns.head())
    
    # Calculate technical indicators
    indicators = engineer.calculate_technical_indicators(data, indicators=["sma_20", "rsi_14"])
    print("\nTechnical Indicators:")
    print(indicators.head())
    
    # Split data
    train, val, test = splitter.split_by_ratio(returns)
    print(f"\nSplit sizes: train={len(train)}, val={len(val)}, test={len(test)}")