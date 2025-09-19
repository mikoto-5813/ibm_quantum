"""
Data Processing for Portfolio Optimization

This module handles data preparation and feature engineering
specifically for portfolio optimization tasks.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf, ShrunkCovariance, EmpiricalCovariance
import logging

logger = logging.getLogger(__name__)


class PortfolioDataProcessor:
    """Process financial data for portfolio optimization"""
    
    def __init__(self, price_data: pd.DataFrame, 
                 frequency: str = 'daily',
                 risk_free_rate: float = 0.02):
        """
        Initialize data processor
        
        Args:
            price_data: DataFrame with asset prices (assets as columns)
            frequency: Data frequency ('daily', 'weekly', 'monthly')
            risk_free_rate: Annual risk-free rate
        """
        self.price_data = price_data
        self.frequency = frequency
        self.risk_free_rate = risk_free_rate
        
        # Set annualization factor
        self.annualization_factor = {
            'daily': 252,
            'weekly': 52,
            'monthly': 12
        }.get(frequency, 252)
        
        # Calculate returns
        self.returns = self._calculate_returns()
        
    def _calculate_returns(self) -> pd.DataFrame:
        """Calculate returns from price data"""
        return self.price_data.pct_change().dropna()
    
    def get_expected_returns(self, method: str = 'historical',
                           lookback_window: Optional[int] = None,
                           **kwargs) -> np.ndarray:
        """
        Calculate expected returns using various methods
        
        Args:
            method: Method to use ('historical', 'ema', 'capm', 'shrinkage')
            lookback_window: Number of periods to use
            **kwargs: Additional arguments for specific methods
            
        Returns:
            Array of expected returns
        """
        if lookback_window:
            returns = self.returns.iloc[-lookback_window:]
        else:
            returns = self.returns
            
        if method == 'historical':
            return returns.mean().values * self.annualization_factor
            
        elif method == 'ema':
            # Exponentially weighted moving average
            span = kwargs.get('span', 60)
            return returns.ewm(span=span).mean().iloc[-1].values * self.annualization_factor
            
        elif method == 'capm':
            # Capital Asset Pricing Model
            market_returns = kwargs.get('market_returns')
            if market_returns is None:
                raise ValueError("market_returns required for CAPM method")
                
            betas = []
            market_return = market_returns.mean() * self.annualization_factor
            
            for asset in returns.columns:
                cov = returns[asset].cov(market_returns)
                market_var = market_returns.var()
                beta = cov / market_var if market_var > 0 else 0
                betas.append(beta)
                
            betas = np.array(betas)
            return self.risk_free_rate + betas * (market_return - self.risk_free_rate)
            
        elif method == 'shrinkage':
            # James-Stein shrinkage estimator
            sample_mean = returns.mean().values
            global_mean = sample_mean.mean()
            
            # Shrinkage intensity
            n = len(returns)
            shrinkage = min(1, (n - 2) / (n + 2))
            
            shrunk_mean = shrinkage * global_mean + (1 - shrinkage) * sample_mean
            return shrunk_mean * self.annualization_factor
            
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def get_covariance_matrix(self, method: str = 'empirical',
                            lookback_window: Optional[int] = None,
                            **kwargs) -> np.ndarray:
        """
        Calculate covariance matrix using various methods
        
        Args:
            method: Method to use ('empirical', 'ledoit_wolf', 'shrunk', 'exponential')
            lookback_window: Number of periods to use
            **kwargs: Additional arguments
            
        Returns:
            Covariance matrix
        """
        if lookback_window:
            returns = self.returns.iloc[-lookback_window:]
        else:
            returns = self.returns
            
        if method == 'empirical':
            cov = EmpiricalCovariance().fit(returns).covariance_
            
        elif method == 'ledoit_wolf':
            lw = LedoitWolf().fit(returns)
            cov = lw.covariance_
            
        elif method == 'shrunk':
            shrinkage = kwargs.get('shrinkage', 0.1)
            cov = ShrunkCovariance(shrinkage=shrinkage).fit(returns).covariance_
            
        elif method == 'exponential':
            # Exponentially weighted covariance
            span = kwargs.get('span', 60)
            # Get the last covariance matrix from the exponentially weighted calculation
            ewm_cov = returns.ewm(span=span).cov()
            # Extract the final covariance matrix
            last_date = returns.index[-1]
            cov = ewm_cov.loc[last_date].values
            
        else:
            raise ValueError(f"Unknown method: {method}")
            
        # Annualize
        return cov * self.annualization_factor
    
    def prepare_optimization_data(self, 
                                expected_returns_method: str = 'historical',
                                covariance_method: str = 'ledoit_wolf',
                                lookback_window: Optional[int] = None) -> Dict:
        """
        Prepare all data needed for portfolio optimization
        
        Args:
            expected_returns_method: Method for expected returns
            covariance_method: Method for covariance matrix
            lookback_window: Lookback period
            
        Returns:
            Dictionary with optimization data
        """
        expected_returns = self.get_expected_returns(
            expected_returns_method, lookback_window
        )
        
        covariance_matrix = self.get_covariance_matrix(
            covariance_method, lookback_window
        )
        
        # Calculate additional statistics
        asset_volatilities = np.sqrt(np.diag(covariance_matrix))
        sharpe_ratios = (expected_returns - self.risk_free_rate) / asset_volatilities
        
        # Correlation matrix
        std_devs = np.sqrt(np.diag(covariance_matrix))
        correlation_matrix = covariance_matrix / np.outer(std_devs, std_devs)
        
        return {
            'expected_returns': expected_returns,
            'covariance_matrix': covariance_matrix,
            'correlation_matrix': correlation_matrix,
            'asset_volatilities': asset_volatilities,
            'sharpe_ratios': sharpe_ratios,
            'asset_names': list(self.returns.columns),
            'n_assets': len(self.returns.columns),
            'risk_free_rate': self.risk_free_rate,
            'lookback_window': lookback_window or len(self.returns)
        }
    
    def calculate_sector_exposures(self, sector_mapping: Dict[str, str]) -> pd.DataFrame:
        """
        Calculate sector exposures for assets
        
        Args:
            sector_mapping: Dictionary mapping asset names to sectors
            
        Returns:
            DataFrame with sector dummy variables
        """
        sectors = pd.DataFrame(index=self.returns.columns)
        
        # Get unique sectors
        unique_sectors = list(set(sector_mapping.values()))
        
        # Create dummy variables
        for sector in unique_sectors:
            sectors[sector] = [
                1 if sector_mapping.get(asset, '') == sector else 0
                for asset in self.returns.columns
            ]
            
        return sectors
    
    def calculate_factor_exposures(self, factor_returns: pd.DataFrame) -> np.ndarray:
        """
        Calculate factor exposures (betas) for each asset
        
        Args:
            factor_returns: DataFrame with factor returns
            
        Returns:
            Matrix of factor exposures (assets x factors)
        """
        n_assets = len(self.returns.columns)
        n_factors = len(factor_returns.columns)
        exposures = np.zeros((n_assets, n_factors))
        
        # Align dates
        common_dates = self.returns.index.intersection(factor_returns.index)
        asset_returns = self.returns.loc[common_dates]
        factor_returns = factor_returns.loc[common_dates]
        
        # Calculate exposures using regression
        for i, asset in enumerate(asset_returns.columns):
            for j, factor in enumerate(factor_returns.columns):
                # Simple regression coefficient
                cov = asset_returns[asset].cov(factor_returns[factor])
                var = factor_returns[factor].var()
                exposures[i, j] = cov / var if var > 0 else 0
                
        return exposures
    
    def create_scenario_data(self, n_scenarios: int = 1000,
                           method: str = 'bootstrap') -> np.ndarray:
        """
        Create scenario data for robust optimization
        
        Args:
            n_scenarios: Number of scenarios to generate
            method: Method to use ('bootstrap', 'monte_carlo')
            
        Returns:
            Array of scenario returns (scenarios x assets)
        """
        if method == 'bootstrap':
            # Block bootstrap to preserve time dependencies
            block_size = int(np.sqrt(len(self.returns)))
            n_blocks = n_scenarios // block_size + 1
            
            scenarios = []
            for _ in range(n_blocks):
                start_idx = np.random.randint(0, len(self.returns) - block_size)
                block = self.returns.iloc[start_idx:start_idx + block_size].values
                scenarios.append(block)
                
            scenarios = np.vstack(scenarios)[:n_scenarios]
            
        elif method == 'monte_carlo':
            # Monte Carlo simulation based on fitted distribution
            mean = self.returns.mean().values
            cov = self.returns.cov().values
            scenarios = np.random.multivariate_normal(mean, cov, n_scenarios)
            
        else:
            raise ValueError(f"Unknown method: {method}")
            
        return scenarios * self.annualization_factor
    
    def prepare_regime_data(self, regime_indicator: pd.Series) -> Dict[str, Dict]:
        """
        Prepare data for regime-based optimization
        
        Args:
            regime_indicator: Series indicating market regime for each date
            
        Returns:
            Dictionary with data for each regime
        """
        regime_data = {}
        
        for regime in regime_indicator.unique():
            regime_mask = regime_indicator == regime
            regime_returns = self.returns[regime_mask]
            
            if len(regime_returns) < 30:  # Minimum data requirement
                logger.warning(f"Insufficient data for regime {regime}")
                continue
                
            processor = PortfolioDataProcessor(
                self.price_data[regime_mask], 
                self.frequency, 
                self.risk_free_rate
            )
            
            regime_data[regime] = processor.prepare_optimization_data()
            regime_data[regime]['n_observations'] = len(regime_returns)
            regime_data[regime]['regime_probability'] = len(regime_returns) / len(self.returns)
            
        return regime_data


class DataValidator:
    """Validate data for portfolio optimization"""
    
    @staticmethod
    def validate_optimization_data(data: Dict) -> Tuple[bool, List[str]]:
        """
        Validate optimization data
        
        Args:
            data: Dictionary with optimization data
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check required fields
        required_fields = ['expected_returns', 'covariance_matrix', 'n_assets']
        for field in required_fields:
            if field not in data:
                issues.append(f"Missing required field: {field}")
                
        if issues:
            return False, issues
            
        n_assets = data['n_assets']
        expected_returns = data['expected_returns']
        cov_matrix = data['covariance_matrix']
        
        # Check dimensions
        if len(expected_returns) != n_assets:
            issues.append(f"Expected returns dimension mismatch: {len(expected_returns)} != {n_assets}")
            
        if cov_matrix.shape != (n_assets, n_assets):
            issues.append(f"Covariance matrix dimension mismatch: {cov_matrix.shape}")
            
        # Check covariance matrix properties
        if not np.allclose(cov_matrix, cov_matrix.T):
            issues.append("Covariance matrix is not symmetric")
            
        eigenvalues = np.linalg.eigvals(cov_matrix)
        if np.min(eigenvalues) < -1e-8:
            issues.append(f"Covariance matrix is not positive semi-definite (min eigenvalue: {np.min(eigenvalues)})")
            
        # Check for NaN or infinite values
        if np.any(np.isnan(expected_returns)) or np.any(np.isinf(expected_returns)):
            issues.append("Expected returns contain NaN or infinite values")
            
        if np.any(np.isnan(cov_matrix)) or np.any(np.isinf(cov_matrix)):
            issues.append("Covariance matrix contains NaN or infinite values")
            
        # Check for reasonable values
        if np.any(expected_returns > 1.0):  # 100% annual return
            issues.append("Some expected returns seem unreasonably high (>100% annual)")
            
        if np.any(expected_returns < -0.5):  # -50% annual return
            issues.append("Some expected returns seem unreasonably low (<-50% annual)")
            
        annual_vols = np.sqrt(np.diag(cov_matrix))
        if np.any(annual_vols > 2.0):  # 200% annual volatility
            issues.append("Some asset volatilities seem unreasonably high (>200% annual)")
            
        return len(issues) == 0, issues