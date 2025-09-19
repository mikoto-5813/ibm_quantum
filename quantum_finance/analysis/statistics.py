import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy import signal
from scipy.stats import kstest, anderson, shapiro, jarque_bera
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from typing import Dict, List, Tuple, Union, Optional, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from arch import arch_model

logger = logging.getLogger(__name__)

class StatisticalAnalyzer:
    """
    Perform statistical analysis on financial time series data.
    
    This class provides methods for comparing distributions, analyzing moments,
    examining time series properties, and evaluating tail risk.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize statistical analyzer.
        
        Args:
            significance_level (float): Significance level for statistical tests
        """
        self.significance_level = significance_level
        logger.info(f"Initialized StatisticalAnalyzer with significance level {significance_level}")
    
    def distribution_comparison(self, 
                            data1: np.ndarray, 
                            data2: np.ndarray, 
                            test_type: str = "ks") -> Dict[str, Any]:
        """
        Compare distributions of two datasets.
        
        Args:
            data1 (np.ndarray): First dataset
            data2 (np.ndarray): Second dataset
            test_type (str): Test type ("ks", "ad", "shapiro", "jb")
            
        Returns:
            Dict[str, Any]: Comparison results
        """
        # Ensure inputs are 1D arrays
        data1 = np.asarray(data1).flatten()
        data2 = np.asarray(data2).flatten()
        
        logger.info(f"Comparing distributions using {test_type} test")
        
        results = {}
        
        # Descriptive statistics for both datasets
        results["data1_mean"] = np.mean(data1)
        results["data1_std"] = np.std(data1)
        results["data1_min"] = np.min(data1)
        results["data1_max"] = np.max(data1)
        results["data1_median"] = np.median(data1)
        
        results["data2_mean"] = np.mean(data2)
        results["data2_std"] = np.std(data2)
        results["data2_min"] = np.min(data2)
        results["data2_max"] = np.max(data2)
        results["data2_median"] = np.median(data2)
        
        # Perform the requested statistical test
        if test_type.lower() == "ks":
            # Kolmogorov-Smirnov test
            stat, p_value = stats.ks_2samp(data1, data2)
            results["test_name"] = "Kolmogorov-Smirnov"
            results["statistic"] = stat
            results["p_value"] = p_value
            results["reject_null"] = p_value < self.significance_level
            
        elif test_type.lower() == "ad":
            # Anderson-Darling test (applied to standardized data)
            # Note: The standard Anderson-Darling test is for one sample vs a distribution
            # For two-sample comparison, we use a simplified approach
            data1_std = (data1 - np.mean(data1)) / np.std(data1)
            data2_std = (data2 - np.mean(data2)) / np.std(data2)
            
            ad_result1 = anderson(data1_std)
            ad_result2 = anderson(data2_std)
            
            results["test_name"] = "Anderson-Darling"
            results["data1_statistic"] = ad_result1.statistic
            results["data2_statistic"] = ad_result2.statistic
            results["data1_critical_values"] = ad_result1.critical_values
            results["data2_critical_values"] = ad_result2.critical_values
            results["data1_significance_levels"] = ad_result1.significance_level
            results["data2_significance_levels"] = ad_result2.significance_level
            
            # Approximate comparison
            difference = abs(ad_result1.statistic - ad_result2.statistic)
            results["ad_difference"] = difference
            
        elif test_type.lower() == "shapiro":
            # Shapiro-Wilk test (normality test for each dataset)
            stat1, p_value1 = shapiro(data1)
            stat2, p_value2 = shapiro(data2)
            
            results["test_name"] = "Shapiro-Wilk"
            results["data1_statistic"] = stat1
            results["data1_p_value"] = p_value1
            results["data1_reject_normality"] = p_value1 < self.significance_level
            
            results["data2_statistic"] = stat2
            results["data2_p_value"] = p_value2
            results["data2_reject_normality"] = p_value2 < self.significance_level
            
            # Similarity in normality (both normal or both non-normal)
            results["similar_normality"] = (
                (p_value1 >= self.significance_level and p_value2 >= self.significance_level) or
                (p_value1 < self.significance_level and p_value2 < self.significance_level)
            )
            
        elif test_type.lower() == "jb":
            # Jarque-Bera test (normality test based on skewness and kurtosis)
            stat1, p_value1 = jarque_bera(data1)
            stat2, p_value2 = jarque_bera(data2)
            
            results["test_name"] = "Jarque-Bera"
            results["data1_statistic"] = stat1
            results["data1_p_value"] = p_value1
            results["data1_reject_normality"] = p_value1 < self.significance_level
            
            results["data2_statistic"] = stat2
            results["data2_p_value"] = p_value2
            results["data2_reject_normality"] = p_value2 < self.significance_level
            
            # Similarity in normality
            results["similar_normality"] = (
                (p_value1 >= self.significance_level and p_value2 >= self.significance_level) or
                (p_value1 < self.significance_level and p_value2 < self.significance_level)
            )
            
        else:
            logger.warning(f"Unknown test type: {test_type}")
            results["test_name"] = "Unknown"
            results["error"] = f"Unknown test type: {test_type}"
        
        logger.info(f"Distribution comparison completed: {results.get('test_name', 'Unknown test')}")
        return results
    
    def moment_analysis(self, data: np.ndarray) -> Dict[str, float]:
        """
        Analyze statistical moments of the data.
        
        Args:
            data (np.ndarray): Input data
            
        Returns:
            Dict[str, float]: Moments and related statistics
        """
        # Ensure input is a 1D array
        data = np.asarray(data).flatten()
        
        logger.info("Performing moment analysis")
        
        results = {}
        
        # First moment - Mean
        results["mean"] = np.mean(data)
        
        # Second moment - Variance and Standard Deviation
        results["variance"] = np.var(data)
        results["std_dev"] = np.std(data)
        
        # Third moment - Skewness
        results["skewness"] = stats.skew(data)
        
        # Fourth moment - Kurtosis
        # Note: SciPy's kurtosis is excess kurtosis (normal = 0, instead of normal = 3)
        results["excess_kurtosis"] = stats.kurtosis(data)
        results["kurtosis"] = results["excess_kurtosis"] + 3
        
        # Additional statistics
        results["median"] = np.median(data)
        results["iqr"] = stats.iqr(data)  # Interquartile range
        results["mad"] = np.mean(np.abs(data - results["mean"]))  # Mean absolute deviation
        
        # Normality tests
        stat_shapiro, p_shapiro = shapiro(data)
        stat_jb, p_jb = jarque_bera(data)
        
        results["shapiro_stat"] = stat_shapiro
        results["shapiro_p"] = p_shapiro
        results["jarque_bera_stat"] = stat_jb
        results["jarque_bera_p"] = p_jb
        
        # Interpret results
        results["is_normal_shapiro"] = p_shapiro >= self.significance_level
        results["is_normal_jb"] = p_jb >= self.significance_level
        
        logger.info("Moment analysis completed")
        return results
    
    def time_series_analysis(self, 
                          data: np.ndarray, 
                          max_lag: int = 20) -> Dict[str, Any]:
        """
        Analyze time series properties.
        
        Args:
            data (np.ndarray): Time series data
            max_lag (int): Maximum lag for autocorrelation
            
        Returns:
            Dict[str, Any]: Time series properties
        """
        # Ensure input is a 1D array
        data = np.asarray(data).flatten()
        
        logger.info(f"Performing time series analysis with max lag {max_lag}")
        
        results = {}
        
        # Calculate autocorrelation function (ACF)
        acf_values = acf(data, nlags=max_lag, fft=True)
        results["acf"] = acf_values
        
        # Calculate partial autocorrelation function (PACF)
        pacf_values = pacf(data, nlags=max_lag)
        results["pacf"] = pacf_values
        
        # Stationarity tests
        try:
            # Augmented Dickey-Fuller test
            adf_result = adfuller(data)
            results["adf_stat"] = adf_result[0]
            results["adf_p"] = adf_result[1]
            results["adf_lags"] = adf_result[2]
            results["adf_nobs"] = adf_result[3]
            results["adf_critical_values"] = adf_result[4]
            results["is_stationary_adf"] = adf_result[1] < self.significance_level
            
            # KPSS test
            kpss_result = kpss(data)
            results["kpss_stat"] = kpss_result[0]
            results["kpss_p"] = kpss_result[1]
            results["kpss_lags"] = kpss_result[2]
            results["kpss_critical_values"] = kpss_result[3]
            results["is_stationary_kpss"] = kpss_result[1] >= self.significance_level
            
            # Combined interpretation
            results["is_stationary"] = results["is_stationary_adf"] and results["is_stationary_kpss"]
            
        except Exception as e:
            logger.warning(f"Error in stationarity tests: {e}")
            results["stationarity_error"] = str(e)
        
        # Calculate significant lags
        # A lag is considered significant if its ACF value exceeds the 95% confidence bounds
        confidence_interval = 1.96 / np.sqrt(len(data))
        significant_acf_lags = [i for i, val in enumerate(acf_values) 
                              if abs(val) > confidence_interval and i > 0]
        
        significant_pacf_lags = [i for i, val in enumerate(pacf_values) 
                               if abs(val) > confidence_interval and i > 0]
        
        results["significant_acf_lags"] = significant_acf_lags
        results["significant_pacf_lags"] = significant_pacf_lags
        
        # Ljung-Box test for autocorrelation
        lb_stats = []
        lb_pvalues = []
        
        for lag in range(1, min(max_lag + 1, len(data) // 5)):
            stat, p = stats.acorr_ljungbox(data, lags=[lag], return_df=False)
            lb_stats.append(stat[0])
            lb_pvalues.append(p[0])
        
        results["ljung_box_stats"] = lb_stats
        results["ljung_box_pvalues"] = lb_pvalues
        results["ljung_box_significant"] = [p < self.significance_level for p in lb_pvalues]
        
        # Overall summary
        results["has_autocorrelation"] = any(results["ljung_box_significant"])
        
        logger.info("Time series analysis completed")
        return results
    
    def volatility_clustering_analysis(self, returns: np.ndarray) -> Dict[str, Any]:
        """
        Analyze volatility clustering.
        
        Args:
            returns (np.ndarray): Return series
            
        Returns:
            Dict[str, Any]: Volatility clustering metrics
        """
        # Ensure input is a 1D array
        returns = np.asarray(returns).flatten()
        
        logger.info("Performing volatility clustering analysis")
        
        results = {}
        
        # Calculate absolute returns (proxy for volatility)
        abs_returns = np.abs(returns)
        
        # Calculate squared returns (another proxy for volatility)
        squared_returns = returns ** 2
        
        # Autocorrelation of absolute returns
        abs_acf = acf(abs_returns, nlags=20, fft=True)
        results["abs_returns_acf"] = abs_acf
        
        # Autocorrelation of squared returns
        squared_acf = acf(squared_returns, nlags=20, fft=True)
        results["squared_returns_acf"] = squared_acf
        
        # Ljung-Box test for autocorrelation in absolute returns
        lb_abs_stats = []
        lb_abs_pvalues = []
        
        for lag in range(1, min(21, len(returns) // 5)):
            stat, p = stats.acorr_ljungbox(abs_returns, lags=[lag], return_df=False)
            lb_abs_stats.append(stat[0])
            lb_abs_pvalues.append(p[0])
        
        results["abs_returns_lb_stats"] = lb_abs_stats
        results["abs_returns_lb_pvalues"] = lb_abs_pvalues
        results["abs_returns_lb_significant"] = [p < self.significance_level for p in lb_abs_pvalues]
        
        # GARCH model fitting
        try:
            # Fit GARCH(1,1) model
            garch_model = arch_model(returns, vol='Garch', p=1, q=1)
            garch_result = garch_model.fit(disp='off')
            
            # Extract parameters
            results["garch_omega"] = garch_result.params['omega']
            results["garch_alpha"] = garch_result.params['alpha[1]']
            results["garch_beta"] = garch_result.params['beta[1]']
            results["garch_persistence"] = results["garch_alpha"] + results["garch_beta"]
            results["garch_unconditional_vol"] = np.sqrt(
                results["garch_omega"] / (1 - results["garch_persistence"])
            )
            results["garch_log_likelihood"] = garch_result.loglikelihood
            results["garch_aic"] = garch_result.aic
            results["garch_bic"] = garch_result.bic
            
            # Get conditional volatility
            results["conditional_volatility"] = garch_result.conditional_volatility
            
            # Calculate half-life of volatility shocks
            if results["garch_persistence"] < 1:
                results["volatility_half_life"] = np.log(0.5) / np.log(results["garch_persistence"])
            else:
                results["volatility_half_life"] = np.inf
            
        except Exception as e:
            logger.warning(f"Error fitting GARCH model: {e}")
            results["garch_error"] = str(e)
        
        # Test for leverage effect (correlation between returns and next period's volatility)
        try:
            # Lag returns
            returns_lag = returns[:-1]
            abs_returns_lead = abs_returns[1:]
            
            # Calculate correlation
            leverage_corr = np.corrcoef(returns_lag, abs_returns_lead)[0, 1]
            results["leverage_effect"] = leverage_corr
            
            # Significance test
            n = len(returns_lag)
            t_stat = leverage_corr * np.sqrt((n - 2) / (1 - leverage_corr ** 2))
            p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))
            
            results["leverage_effect_t_stat"] = t_stat
            results["leverage_effect_p_value"] = p_value
            results["leverage_effect_significant"] = p_value < self.significance_level
            
        except Exception as e:
            logger.warning(f"Error calculating leverage effect: {e}")
            results["leverage_effect_error"] = str(e)
        
        # Summary
        results["has_volatility_clustering"] = any(results.get("abs_returns_lb_significant", [False]))
        
        logger.info("Volatility clustering analysis completed")
        return results
    
    def tail_risk_analysis(self, 
                        returns: np.ndarray, 
                        confidence_levels: List[float] = [0.95, 0.99]) -> Dict[str, Any]:
        """
        Tail risk analysis.
        
        Args:
            returns (np.ndarray): Return series
            confidence_levels (List[float]): Confidence levels for VaR and CVaR
            
        Returns:
            Dict[str, Any]: Tail risk metrics
        """
        # Ensure input is a 1D array
        returns = np.asarray(returns).flatten()
        
        logger.info(f"Performing tail risk analysis at confidence levels {confidence_levels}")
        
        results = {}
        
        # Basic tail statistics
        sorted_returns = np.sort(returns)
        
        # Calculate Value at Risk (VaR) for each confidence level
        var_dict = {}
        cvar_dict = {}
        for cl in confidence_levels:
            # VaR calculation (negative of the quantile because we're looking at losses)
            var_percentile = 1 - cl
            var = -np.percentile(returns, var_percentile * 100)
            var_dict[cl] = var
            
            # CVaR calculation (Expected Shortfall)
            # Average of returns beyond VaR
            cvar_threshold = -var
            tail_returns = returns[returns <= cvar_threshold]
            cvar = -np.mean(tail_returns) if len(tail_returns) > 0 else -cvar_threshold
            cvar_dict[cl] = cvar
        
        results["var"] = var_dict
        results["cvar"] = cvar_dict
        
        # Calculate maximum drawdown
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns / running_max) - 1
        max_drawdown = np.min(drawdowns)
        results["max_drawdown"] = max_drawdown
        
        # Extreme Value Theory (EVT) analysis
        try:
            # Fit Generalized Pareto Distribution to negative returns below a threshold
            # Use 5% quantile as threshold
            negative_returns = -returns
            threshold = np.percentile(negative_returns, 95)
            exceedances = negative_returns[negative_returns > threshold] - threshold
            
            if len(exceedances) > 10:
                # Fit GPD to exceedances
                shape, loc, scale = stats.genpareto.fit(exceedances)
                
                results["evt_shape"] = shape
                results["evt_loc"] = loc
                results["evt_scale"] = scale
                results["evt_threshold"] = threshold
                
                # Calculate EVT-based VaR and CVaR
                evt_var_dict = {}
                evt_cvar_dict = {}
                n = len(returns)
                Nu = len(exceedances)
                
                for cl in confidence_levels:
                    p = 1 - cl
                    # Probability of exceeding threshold
                    q = Nu / n
                    
                    # VaR calculation using GPD
                    if shape != 0:
                        evt_var = threshold + (scale / shape) * ((p / q) ** (-shape) - 1)
                    else:
                        evt_var = threshold - scale * np.log(p / q)
                    
                    # CVaR calculation using GPD
                    if shape < 1:
                        evt_cvar = evt_var / (1 - shape) + (scale - shape * threshold) / (1 - shape)
                    else:
                        evt_cvar = np.inf  # Infinite mean for shape >= 1
                    
                    evt_var_dict[cl] = evt_var
                    evt_cvar_dict[cl] = evt_cvar
                
                results["evt_var"] = evt_var_dict
                results["evt_cvar"] = evt_cvar_dict
            else:
                logger.warning("Too few exceedances for EVT analysis")
                results["evt_warning"] = "Too few exceedances for accurate EVT analysis"
        
        except Exception as e:
            logger.warning(f"Error in EVT analysis: {e}")
            results["evt_error"] = str(e)
        
        # Calculate Hill estimator for tail index
        try:
            # Use absolute returns
            abs_returns = np.abs(returns)
            sorted_abs_returns = np.sort(abs_returns)[::-1]  # Sort in descending order
            
            # Calculate Hill estimator for different tail sizes
            k_values = [int(len(returns) * p) for p in [0.01, 0.03, 0.05, 0.1]]
            k_values = [k for k in k_values if k > 0]
            
            hill_estimators = {}
            for k in k_values:
                if k < len(sorted_abs_returns):
                    # Calculate Hill estimator
                    log_ratios = np.log(sorted_abs_returns[:k] / sorted_abs_returns[k])
                    hill = 1 / np.mean(log_ratios) if np.mean(log_ratios) > 0 else np.nan
                    hill_estimators[k] = hill
            
            results["hill_estimators"] = hill_estimators
            
            # Use median Hill estimator as representative
            if hill_estimators:
                results["tail_index"] = np.median([v for v in hill_estimators.values() if not np.isnan(v)])
            
        except Exception as e:
            logger.warning(f"Error calculating Hill estimator: {e}")
            results["hill_error"] = str(e)
        
        logger.info("Tail risk analysis completed")
        return results
    
    def create_distribution_plot(self, 
                               data1: np.ndarray, 
                               data2: np.ndarray, 
                               labels: List[str] = ["Data 1", "Data 2"],
                               title: str = "Distribution Comparison",
                               bins: int = 50) -> plt.Figure:
        """
        Create a plot comparing two distributions.
        
        Args:
            data1 (np.ndarray): First dataset
            data2 (np.ndarray): Second dataset
            labels (List[str]): Labels for the datasets
            title (str): Plot title
            bins (int): Number of histogram bins
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        # Create figure and axes
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        
        # Histogram comparison
        axs[0, 0].hist(data1, bins=bins, alpha=0.5, label=labels[0], density=True)
        axs[0, 0].hist(data2, bins=bins, alpha=0.5, label=labels[1], density=True)
        axs[0, 0].set_title("Histogram Comparison")
        axs[0, 0].legend()
        
        # Empirical CDF comparison
        data1_sorted = np.sort(data1)
        data2_sorted = np.sort(data2)
        
        p1 = np.linspace(0, 1, len(data1_sorted))
        p2 = np.linspace(0, 1, len(data2_sorted))
        
        axs[0, 1].plot(data1_sorted, p1, label=labels[0])
        axs[0, 1].plot(data2_sorted, p2, label=labels[1])
        axs[0, 1].set_title("Empirical CDF")
        axs[0, 1].legend()
        
        # Q-Q plot
        # Interpolate to get comparable quantiles
        data1_interp = np.interp(p1, p1, data1_sorted)
        data2_interp = np.interp(p1, p2, data2_sorted)
        
        axs[1, 0].scatter(data1_interp, data2_interp, alpha=0.5)
        
        # Add reference line
        min_val = min(data1_interp.min(), data2_interp.min())
        max_val = max(data1_interp.max(), data2_interp.max())
        axs[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--')
        
        axs[1, 0].set_xlabel(labels[0])
        axs[1, 0].set_ylabel(labels[1])
        axs[1, 0].set_title("Q-Q Plot")
        
        # Box plot comparison
        axs[1, 1].boxplot([data1, data2], labels=labels)
        axs[1, 1].set_title("Box Plot Comparison")
        
        # Set overall title
        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        return fig
    
    def create_time_series_plot(self, 
                             data: np.ndarray, 
                             title: str = "Time Series Analysis") -> plt.Figure:
        """
        Create time series analysis plots.
        
        Args:
            data (np.ndarray): Time series data
            title (str): Plot title
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        # Create figure
        fig, axs = plt.subplots(3, 1, figsize=(12, 12))
        
        # Time series plot
        axs[0].plot(data)
        axs[0].set_title("Time Series")
        axs[0].set_xlabel("Time")
        axs[0].set_ylabel("Value")
        
        # ACF plot
        plot_acf(data, ax=axs[1], lags=min(40, len(data) // 2))
        axs[1].set_title("Autocorrelation Function (ACF)")
        
        # PACF plot
        plot_pacf(data, ax=axs[2], lags=min(40, len(data) // 2))
        axs[2].set_title("Partial Autocorrelation Function (PACF)")
        
        # Set overall title
        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        return fig
    
    def create_volatility_clustering_plot(self, returns: np.ndarray) -> plt.Figure:
        """
        Create volatility clustering analysis plots.
        
        Args:
            returns (np.ndarray): Return series
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        fig, axs = plt.subplots(3, 1, figsize=(12, 12))
        
        # Returns plot
        axs[0].plot(returns)
        axs[0].set_title("Returns")
        axs[0].set_xlabel("Time")
        axs[0].set_ylabel("Return")
        
        # Absolute returns
        abs_returns = np.abs(returns)
        axs[1].plot(abs_returns)
        axs[1].set_title("Absolute Returns (Volatility)")
        axs[1].set_xlabel("Time")
        axs[1].set_ylabel("|Return|")
        
        # ACF of absolute returns
        plot_acf(abs_returns, ax=axs[2], lags=min(40, len(returns) // 2))
        axs[2].set_title("ACF of Absolute Returns")
        
        # Set overall title
        fig.suptitle("Volatility Clustering Analysis", fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        return fig
    
    def create_tail_risk_plot(self, returns: np.ndarray) -> plt.Figure:
        """
        Create tail risk analysis plots.
        
        Args:
            returns (np.ndarray): Return series
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        
        # Returns histogram with normal fit
        mu, std = stats.norm.fit(returns)
        x = np.linspace(returns.min(), returns.max(), 100)
        pdf = stats.norm.pdf(x, mu, std)
        
        axs[0, 0].hist(returns, bins=50, density=True, alpha=0.6, label="Returns")
        axs[0, 0].plot(x, pdf, 'r-', label=f"Normal Fit (μ={mu:.4f}, σ={std:.4f})")
        axs[0, 0].set_title("Returns Distribution with Normal Fit")
        axs[0, 0].legend()
        
        # Q-Q plot against normal distribution
        stats.probplot(returns, dist="norm", plot=axs[0, 1])
        axs[0, 1].set_title("Q-Q Plot vs. Normal Distribution")
        
        # Calculate and plot VaR and CVaR
        sorted_returns = np.sort(returns)
        confidence_levels = [0.95, 0.99]
        colors = ['red', 'darkred']
        
        for i, cl in enumerate(confidence_levels):
            var_percentile = 1 - cl
            var = -np.percentile(returns, var_percentile * 100)
            
            # CVaR calculation
            cvar_threshold = -var
            tail_returns = returns[returns <= cvar_threshold]
            cvar = -np.mean(tail_returns) if len(tail_returns) > 0 else -cvar_threshold
            
            # Plot VaR and CVaR lines
            axs[1, 0].hist(returns, bins=50, density=True, alpha=0.6)
            axs[1, 0].axvline(-var, color=colors[i], linestyle='--', 
                            label=f"VaR {cl*100:.0f}%: {var:.4f}")
            axs[1, 0].axvline(-cvar, color=colors[i], linestyle='-', 
                            label=f"CVaR {cl*100:.0f}%: {cvar:.4f}")
        
        axs[1, 0].legend()
        axs[1, 0].set_title("Value at Risk (VaR) and Conditional VaR (CVaR)")
        
        # Drawdown analysis
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns / running_max) - 1
        
        axs[1, 1].plot(cumulative_returns, label="Cumulative Returns")
        axs[1, 1].plot(running_max, label="Running Maximum", linestyle='--')
        axs[1, 1].set_title("Cumulative Returns and Maximum")
        axs[1, 1].legend()
        
        # Set overall title
        fig.suptitle("Tail Risk Analysis", fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        return fig


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create an instance of the analyzer
    analyzer = StatisticalAnalyzer(significance_level=0.05)
    
    # Generate sample data
    np.random.seed(42)
    data1 = np.random.normal(0, 1, 1000)  # Normal distribution
    data2 = np.random.lognormal(0, 0.5, 1000)  # Log-normal distribution
    
    # Compare distributions
    comparison_results = analyzer.distribution_comparison(data1, data2, test_type="ks")
    print("Distribution comparison results:")
    print(comparison_results)
    
    # Perform moment analysis
    moment_results = analyzer.moment_analysis(data1)
    print("\nMoment analysis results:")
    print(moment_results)
    
    # Generate time series data with autocorrelation
    ar_coef = 0.7
    time_series = np.zeros(1000)
    for i in range(1, 1000):
        time_series[i] = ar_coef * time_series[i-1] + np.random.normal(0, 1)
    
    # Analyze time series
    ts_results = analyzer.time_series_analysis(time_series, max_lag=20)
    print("\nTime series analysis results:")
    print(ts_results.keys())
    
    # Generate returns with volatility clustering
    returns = np.zeros(1000)
    volatility = np.ones(1000)
    for i in range(1, 1000):
        volatility[i] = 0.9 * volatility[i-1] + 0.1 * returns[i-1]**2
        returns[i] = np.random.normal(0, np.sqrt(volatility[i]))
    
    # Analyze volatility clustering
    vc_results = analyzer.volatility_clustering_analysis(returns)
    print("\nVolatility clustering analysis results:")
    print(vc_results.keys())
    
    # Perform tail risk analysis
    tr_results = analyzer.tail_risk_analysis(returns)
    print("\nTail risk analysis results:")
    print(tr_results.keys())