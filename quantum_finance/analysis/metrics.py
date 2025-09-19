import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)

class PortfolioAnalyzer:
    """
    Portfolio performance analysis.
    
    This class implements methods for calculating various financial metrics
    for portfolio performance evaluation, including return metrics, risk metrics,
    risk-adjusted return metrics, and portfolio characteristics.
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize portfolio analyzer.
        
        Args:
            risk_free_rate (float): Risk-free rate (annual)
        """
        self.risk_free_rate = risk_free_rate
        logger.info(f"Initialized PortfolioAnalyzer with risk-free rate {risk_free_rate:.2%}")
    
    def calculate_returns(self, 
                       portfolio_weights: np.ndarray, 
                       asset_returns: np.ndarray) -> Dict[str, Any]:
        """
        Calculate return metrics.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_returns (np.ndarray): Asset returns (can be time series or expected returns)
            
        Returns:
            Dict[str, Any]: Return metrics
        """
        # Ensure inputs are correctly formatted
        portfolio_weights = np.asarray(portfolio_weights).flatten()
        
        # Normalize weights to sum to 1
        if np.sum(portfolio_weights) != 0:
            portfolio_weights = portfolio_weights / np.sum(portfolio_weights)
        
        logger.info("Calculating portfolio return metrics")
        
        results = {}
        
        # Store weights
        results["weights"] = portfolio_weights
        
        # Handle different types of asset returns input
        if asset_returns.ndim == 1:
            # If asset_returns is a vector of expected returns
            expected_returns = asset_returns
            
            # Calculate expected portfolio return
            portfolio_return = np.sum(portfolio_weights * expected_returns)
            results["expected_return"] = portfolio_return
            
        elif asset_returns.ndim == 2:
            # If asset_returns is a time series (rows=time, columns=assets)
            # Calculate portfolio returns for each time period
            portfolio_returns = asset_returns @ portfolio_weights
            
            # Calculate return metrics
            results["portfolio_returns"] = portfolio_returns
            results["arithmetic_mean_return"] = np.mean(portfolio_returns)
            results["geometric_mean_return"] = np.prod(1 + portfolio_returns) ** (1 / len(portfolio_returns)) - 1
            results["median_return"] = np.median(portfolio_returns)
            results["min_return"] = np.min(portfolio_returns)
            results["max_return"] = np.max(portfolio_returns)
        
        else:
            logger.error(f"Invalid asset_returns shape: {asset_returns.shape}")
            return {"error": "Invalid asset_returns shape"}
        
        logger.info("Portfolio return metrics calculated successfully")
        return results
    
    def calculate_risk_metrics(self, 
                           portfolio_weights: np.ndarray, 
                           asset_returns: np.ndarray, 
                           covariance_matrix: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Calculate risk metrics.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_returns (np.ndarray): Asset returns time series (can be omitted if covariance_matrix is provided)
            covariance_matrix (np.ndarray, optional): Covariance matrix of asset returns
            
        Returns:
            Dict[str, Any]: Risk metrics
        """
        # Ensure weights are correctly formatted
        portfolio_weights = np.asarray(portfolio_weights).flatten()
        
        # Normalize weights to sum to 1
        if np.sum(portfolio_weights) != 0:
            portfolio_weights = portfolio_weights / np.sum(portfolio_weights)
        
        logger.info("Calculating portfolio risk metrics")
        
        results = {}
        
        # Calculate covariance matrix if not provided
        if covariance_matrix is None:
            if asset_returns.ndim != 2:
                logger.error("Either covariance_matrix or asset_returns time series must be provided")
                return {"error": "Missing required input data"}
            
            covariance_matrix = np.cov(asset_returns, rowvar=False)
        
        # Calculate portfolio variance
        portfolio_variance = portfolio_weights.T @ covariance_matrix @ portfolio_weights
        portfolio_std_dev = np.sqrt(portfolio_variance)
        
        results["variance"] = portfolio_variance
        results["standard_deviation"] = portfolio_std_dev
        
        # Calculate additional risk metrics if asset_returns is a time series
        if asset_returns.ndim == 2:
            # Calculate portfolio returns time series
            portfolio_returns = asset_returns @ portfolio_weights
            
            # Calculate downside risk (semi-standard deviation)
            downside_returns = portfolio_returns[portfolio_returns < 0]
            results["downside_risk"] = np.sqrt(np.mean(downside_returns ** 2)) if len(downside_returns) > 0 else 0
            
            # Calculate Value at Risk (VaR)
            var_95 = -np.percentile(portfolio_returns, 5)  # 95% confidence level
            var_99 = -np.percentile(portfolio_returns, 1)  # 99% confidence level
            
            results["var_95"] = var_95
            results["var_99"] = var_99
            
            # Calculate Conditional Value at Risk (CVaR) / Expected Shortfall
            cvar_95_returns = portfolio_returns[portfolio_returns <= -var_95]
            cvar_99_returns = portfolio_returns[portfolio_returns <= -var_99]
            
            results["cvar_95"] = -np.mean(cvar_95_returns) if len(cvar_95_returns) > 0 else var_95
            results["cvar_99"] = -np.mean(cvar_99_returns) if len(cvar_99_returns) > 0 else var_99
            
            # Calculate maximum drawdown
            cumulative_returns = np.cumprod(1 + portfolio_returns)
            running_max = np.maximum.accumulate(cumulative_returns)
            drawdowns = (cumulative_returns / running_max) - 1
            max_drawdown = np.min(drawdowns)
            
            results["max_drawdown"] = max_drawdown
            
            # Calculate drawdown duration
            drawdown_start = np.where(drawdowns == max_drawdown)[0][0]
            
            # Find the previous point where drawdown was 0
            prev_peak = drawdown_start
            while prev_peak > 0 and drawdowns[prev_peak - 1] < 0:
                prev_peak -= 1
            
            # Find the next point where drawdown returned to 0
            next_recovery = drawdown_start
            while next_recovery < len(drawdowns) - 1 and drawdowns[next_recovery + 1] < 0:
                next_recovery += 1
            
            # If we never recovered, the drawdown duration is until the end
            drawdown_duration = next_recovery - prev_peak + 1
            results["max_drawdown_duration"] = drawdown_duration
            
            # Calculate other drawdown statistics
            all_drawdowns = []
            in_drawdown = False
            current_drawdown = {}
            
            for i, dd in enumerate(drawdowns):
                if dd < 0 and not in_drawdown:
                    # Start of a new drawdown
                    in_drawdown = True
                    current_drawdown = {"start": i, "depth": dd}
                elif dd < 0 and in_drawdown:
                    # Continuing drawdown, update depth if deeper
                    if dd < current_drawdown["depth"]:
                        current_drawdown["depth"] = dd
                        current_drawdown["bottom"] = i
                elif dd == 0 and in_drawdown:
                    # End of drawdown
                    in_drawdown = False
                    current_drawdown["end"] = i
                    current_drawdown["duration"] = current_drawdown["end"] - current_drawdown["start"]
                    all_drawdowns.append(current_drawdown)
                    current_drawdown = {}
            
            # Add the last drawdown if still in one at the end
            if in_drawdown:
                current_drawdown["end"] = len(drawdowns) - 1
                current_drawdown["duration"] = current_drawdown["end"] - current_drawdown["start"]
                all_drawdowns.append(current_drawdown)
            
            # Calculate drawdown statistics
            if all_drawdowns:
                drawdown_depths = [d["depth"] for d in all_drawdowns]
                drawdown_durations = [d["duration"] for d in all_drawdowns]
                
                results["avg_drawdown"] = np.mean(drawdown_depths)
                results["median_drawdown"] = np.median(drawdown_depths)
                results["avg_drawdown_duration"] = np.mean(drawdown_durations)
                results["median_drawdown_duration"] = np.median(drawdown_durations)
                results["num_drawdowns"] = len(all_drawdowns)
        
        logger.info("Portfolio risk metrics calculated successfully")
        return results
    
    def calculate_risk_adjusted_returns(self, 
                                     portfolio_weights: np.ndarray, 
                                     asset_returns: np.ndarray, 
                                     covariance_matrix: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Calculate risk-adjusted return metrics.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_returns (np.ndarray): Asset returns (can be time series or expected returns)
            covariance_matrix (np.ndarray, optional): Covariance matrix of asset returns
            
        Returns:
            Dict[str, Any]: Risk-adjusted return metrics
        """
        logger.info("Calculating risk-adjusted return metrics")
        
        results = {}
        
        # Get return metrics
        return_metrics = self.calculate_returns(portfolio_weights, asset_returns)
        
        # Get risk metrics
        risk_metrics = self.calculate_risk_metrics(portfolio_weights, asset_returns, covariance_matrix)
        
        # Handle potential errors in previous calculations
        if "error" in return_metrics or "error" in risk_metrics:
            errors = []
            if "error" in return_metrics:
                errors.append(return_metrics["error"])
            if "error" in risk_metrics:
                errors.append(risk_metrics["error"])
                
            logger.error(f"Errors in prerequisite calculations: {', '.join(errors)}")
            return {"error": "Errors in prerequisite calculations"}
        
        # Calculate Sharpe ratio
        if asset_returns.ndim == 1:
            # Using expected returns
            expected_return = return_metrics["expected_return"]
            std_dev = risk_metrics["standard_deviation"]
            
            # Annualize based on assumptions (252 trading days)
            annual_return = (1 + expected_return) ** 252 - 1
            annual_std_dev = std_dev * np.sqrt(252)
            
            sharpe_ratio = (annual_return - self.risk_free_rate) / annual_std_dev if annual_std_dev != 0 else 0
            results["sharpe_ratio"] = sharpe_ratio
        
        elif asset_returns.ndim == 2:
            # Using return time series
            portfolio_returns = return_metrics["portfolio_returns"]
            std_dev = risk_metrics["standard_deviation"]
            
            # Calculate excess returns
            excess_returns = portfolio_returns - self.risk_free_rate / 252  # Daily risk-free rate
            
            # Calculate Sharpe ratio
            sharpe_ratio = np.mean(excess_returns) / std_dev if std_dev != 0 else 0
            
            # Annualize Sharpe ratio
            annualized_sharpe = sharpe_ratio * np.sqrt(252)
            
            results["sharpe_ratio"] = sharpe_ratio
            results["annualized_sharpe_ratio"] = annualized_sharpe
            
            # Calculate Sortino ratio
            downside_risk = risk_metrics["downside_risk"]
            sortino_ratio = np.mean(excess_returns) / downside_risk if downside_risk != 0 else 0
            
            # Annualize Sortino ratio
            annualized_sortino = sortino_ratio * np.sqrt(252)
            
            results["sortino_ratio"] = sortino_ratio
            results["annualized_sortino_ratio"] = annualized_sortino
            
            # Calculate Calmar ratio
            max_drawdown = abs(risk_metrics["max_drawdown"])
            ann_return = (1 + np.mean(portfolio_returns)) ** 252 - 1
            calmar_ratio = ann_return / max_drawdown if max_drawdown != 0 else np.inf
            
            results["calmar_ratio"] = calmar_ratio
            
            # Calculate Information Ratio
            # Note: This requires a benchmark, which is not provided in the inputs
            # We'll assume a simple benchmark like equally weighted portfolio
            
            # Calculate Treynor Ratio
            # Note: This requires beta, which requires a benchmark
            
            # Calculate Omega Ratio
            threshold = 0  # Can be customized
            returns_above = portfolio_returns[portfolio_returns > threshold]
            returns_below = portfolio_returns[portfolio_returns <= threshold]
            
            positive_area = np.sum(returns_above - threshold) if len(returns_above) > 0 else 0
            negative_area = np.sum(threshold - returns_below) if len(returns_below) > 0 else 0
            
            omega_ratio = positive_area / negative_area if negative_area != 0 else np.inf
            results["omega_ratio"] = omega_ratio
        
        logger.info("Risk-adjusted return metrics calculated successfully")
        return results
    
    def calculate_portfolio_characteristics(self, 
                                         portfolio_weights: np.ndarray, 
                                         asset_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate portfolio characteristics.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_data (pd.DataFrame): Asset data (including metadata like sector, market cap, etc.)
            
        Returns:
            Dict[str, Any]: Portfolio characteristics
        """
        logger.info("Calculating portfolio characteristics")
        
        results = {}
        
        # Ensure weights are correctly formatted
        portfolio_weights = np.asarray(portfolio_weights).flatten()
        
        # Normalize weights to sum to 1
        if np.sum(portfolio_weights) != 0:
            portfolio_weights = portfolio_weights / np.sum(portfolio_weights)
        
        # Store weights
        results["weights"] = portfolio_weights
        
        # Calculate diversification metrics
        
        # Number of assets with non-zero weights
        non_zero_weights = portfolio_weights[portfolio_weights > 0]
        results["num_assets"] = len(non_zero_weights)
        
        # Herfindahl-Hirschman Index (HHI) - measure of concentration
        # Lower HHI means better diversification
        hhi = np.sum(portfolio_weights ** 2)
        results["hhi"] = hhi
        
        # Effective number of assets (inverse of HHI)
        # Higher means better diversification
        effective_n = 1 / hhi if hhi > 0 else 0
        results["effective_num_assets"] = effective_n
        
        # Calculate diversification ratio if covariance matrix is available
        if "covariance" in asset_data.columns:
            try:
                cov_matrix = np.array(asset_data["covariance"].tolist())
                portfolio_vol = np.sqrt(portfolio_weights.T @ cov_matrix @ portfolio_weights)
                weighted_vols = portfolio_weights * np.sqrt(np.diag(cov_matrix))
                sum_weighted_vols = np.sum(weighted_vols)
                
                div_ratio = sum_weighted_vols / portfolio_vol if portfolio_vol > 0 else 0
                results["diversification_ratio"] = div_ratio
            except Exception as e:
                logger.warning(f"Could not calculate diversification ratio: {e}")
        
        # Calculate sector/industry exposures if available
        if "sector" in asset_data.columns:
            try:
                # Get sector allocations
                sector_allocations = {}
                
                for i, weight in enumerate(portfolio_weights):
                    if i < len(asset_data):
                        sector = asset_data.iloc[i]["sector"]
                        if sector in sector_allocations:
                            sector_allocations[sector] += weight
                        else:
                            sector_allocations[sector] = weight
                
                results["sector_allocations"] = sector_allocations
                
                # Calculate sector concentration
                sector_hhi = np.sum([alloc ** 2 for alloc in sector_allocations.values()])
                results["sector_hhi"] = sector_hhi
                
                # Calculate effective number of sectors
                effective_n_sectors = 1 / sector_hhi if sector_hhi > 0 else 0
                results["effective_num_sectors"] = effective_n_sectors
            except Exception as e:
                logger.warning(f"Could not calculate sector exposures: {e}")
        
        # Calculate market cap exposure if available
        if "market_cap" in asset_data.columns:
            try:
                # Get weighted average market cap
                weighted_market_caps = []
                
                for i, weight in enumerate(portfolio_weights):
                    if i < len(asset_data):
                        market_cap = asset_data.iloc[i]["market_cap"]
                        weighted_market_caps.append(weight * market_cap)
                
                weighted_avg_market_cap = np.sum(weighted_market_caps)
                results["weighted_avg_market_cap"] = weighted_avg_market_cap
                
                # Categorize market cap exposure
                large_cap_threshold = 10e9  # $10 billion
                mid_cap_threshold = 2e9     # $2 billion
                
                large_cap_exposure = 0
                mid_cap_exposure = 0
                small_cap_exposure = 0
                
                for i, weight in enumerate(portfolio_weights):
                    if i < len(asset_data):
                        market_cap = asset_data.iloc[i]["market_cap"]
                        if market_cap >= large_cap_threshold:
                            large_cap_exposure += weight
                        elif market_cap >= mid_cap_threshold:
                            mid_cap_exposure += weight
                        else:
                            small_cap_exposure += weight
                
                results["large_cap_exposure"] = large_cap_exposure
                results["mid_cap_exposure"] = mid_cap_exposure
                results["small_cap_exposure"] = small_cap_exposure
            except Exception as e:
                logger.warning(f"Could not calculate market cap exposures: {e}")
        
        # Calculate geographic exposure if available
        if "country" in asset_data.columns:
            try:
                # Get country allocations
                country_allocations = {}
                
                for i, weight in enumerate(portfolio_weights):
                    if i < len(asset_data):
                        country = asset_data.iloc[i]["country"]
                        if country in country_allocations:
                            country_allocations[country] += weight
                        else:
                            country_allocations[country] = weight
                
                results["country_allocations"] = country_allocations
                
                # Calculate country concentration
                country_hhi = np.sum([alloc ** 2 for alloc in country_allocations.values()])
                results["country_hhi"] = country_hhi
                
                # Calculate effective number of countries
                effective_n_countries = 1 / country_hhi if country_hhi > 0 else 0
                results["effective_num_countries"] = effective_n_countries
            except Exception as e:
                logger.warning(f"Could not calculate geographic exposures: {e}")
        
        logger.info("Portfolio characteristics calculated successfully")
        return results
    
    def run_stress_test(self, 
                      portfolio_weights: np.ndarray, 
                      asset_returns: np.ndarray, 
                      scenarios: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """
        Run stress test on portfolio.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_returns (np.ndarray): Asset returns time series
            scenarios (Dict[str, Dict[str, float]]): Scenarios to test
                e.g., {"2008_crisis": {"stocks": -0.4, "bonds": 0.1, ...}}
            
        Returns:
            Dict[str, Any]: Stress test results
        """
        logger.info("Running portfolio stress test")
        
        results = {}
        
        # Ensure weights are correctly formatted
        portfolio_weights = np.asarray(portfolio_weights).flatten()
        
        # Normalize weights to sum to 1
        if np.sum(portfolio_weights) != 0:
            portfolio_weights = portfolio_weights / np.sum(portfolio_weights)
        
        # Store weights
        results["weights"] = portfolio_weights
        
        # Initialize scenario results
        scenario_results = {}
        
        # Process each scenario
        for scenario_name, asset_shocks in scenarios.items():
            logger.info(f"Processing scenario: {scenario_name}")
            
            # Apply shocks to get scenario returns
            scenario_returns = np.zeros(len(portfolio_weights))
            
            # Map asset shocks to portfolio assets
            # This requires asset_returns to have appropriate metadata
            # For simplicity, we'll assume asset_shocks keys match indices in portfolio_weights
            
            for asset_key, shock_value in asset_shocks.items():
                try:
                    asset_index = int(asset_key)
                    if asset_index < len(portfolio_weights):
                        scenario_returns[asset_index] = shock_value
                except ValueError:
                    # If asset_key is not an integer, we need more metadata to map
                    logger.warning(f"Could not map asset key: {asset_key}")
            
            # Calculate portfolio return under this scenario
            portfolio_scenario_return = np.sum(portfolio_weights * scenario_returns)
            
            # Calculate impact on portfolio value
            original_value = 1.0
            new_value = original_value * (1 + portfolio_scenario_return)
            
            # Store results for this scenario
            scenario_results[scenario_name] = {
                "portfolio_return": portfolio_scenario_return,
                "new_value": new_value,
                "change": new_value - original_value,
                "percent_change": portfolio_scenario_return * 100
            }
        
        # Store all scenario results
        results["scenarios"] = scenario_results
        
        # Calculate summary statistics
        worst_case = min([s["portfolio_return"] for s in scenario_results.values()])
        best_case = max([s["portfolio_return"] for s in scenario_results.values()])
        avg_case = np.mean([s["portfolio_return"] for s in scenario_results.values()])
        
        results["worst_case_return"] = worst_case
        results["best_case_return"] = best_case
        results["average_case_return"] = avg_case
        
        logger.info("Portfolio stress test completed successfully")
        return results
    
    def create_portfolio_dashboard(self, 
                                portfolio_weights: np.ndarray, 
                                asset_returns: np.ndarray, 
                                asset_names: List[str], 
                                covariance_matrix: Optional[np.ndarray] = None) -> plt.Figure:
        """
        Create a comprehensive portfolio dashboard visualization.
        
        Args:
            portfolio_weights (np.ndarray): Portfolio weights for each asset
            asset_returns (np.ndarray): Asset returns time series
            asset_names (List[str]): Names of the assets
            covariance_matrix (np.ndarray, optional): Covariance matrix of asset returns
            
        Returns:
            plt.Figure: Matplotlib figure with portfolio dashboard
        """
        # Ensure weights are correctly formatted
        portfolio_weights = np.asarray(portfolio_weights).flatten()
        
        # Normalize weights to sum to 1
        if np.sum(portfolio_weights) != 0:
            portfolio_weights = portfolio_weights / np.sum(portfolio_weights)
        
        # Make sure asset_names is the right length
        if len(asset_names) != len(portfolio_weights):
            logger.warning(f"Length of asset_names ({len(asset_names)}) does not match number of weights ({len(portfolio_weights)})")
            asset_names = [f"Asset {i+1}" for i in range(len(portfolio_weights))]
        
        # Create a large figure with multiple subplots
        fig = plt.figure(figsize=(15, 12))
        gs = fig.add_gridspec(3, 3)
        
        # Calculate metrics
        return_metrics = self.calculate_returns(portfolio_weights, asset_returns)
        risk_metrics = self.calculate_risk_metrics(portfolio_weights, asset_returns, covariance_matrix)
        risk_adj_metrics = self.calculate_risk_adjusted_returns(portfolio_weights, asset_returns, covariance_matrix)
        
        # If covariance_matrix is not provided, calculate it
        if covariance_matrix is None and asset_returns.ndim == 2:
            covariance_matrix = np.cov(asset_returns, rowvar=False)
        
        # 1. Portfolio Weights Pie Chart
        ax1 = fig.add_subplot(gs[0, 0])
        # Only include weights above a certain threshold to keep the chart clean
        threshold = 0.01  # 1%
        significant_weights = [w for w in portfolio_weights if w >= threshold]
        significant_names = [asset_names[i] for i, w in enumerate(portfolio_weights) if w >= threshold]
        
        if len(significant_weights) < len(portfolio_weights):
            significant_weights.append(sum(w for w in portfolio_weights if w < threshold))
            significant_names.append("Other")
        
        ax1.pie(significant_weights, labels=significant_names, autopct='%1.1f%%')
        ax1.set_title('Portfolio Allocation')
        
        # 2. Risk/Return Profile
        if asset_returns.ndim == 2:
            ax2 = fig.add_subplot(gs[0, 1])
            
            # Calculate individual asset metrics
            asset_returns_mean = np.mean(asset_returns, axis=0)
            asset_returns_std = np.std(asset_returns, axis=0)
            
            # Plot individual assets
            ax2.scatter(asset_returns_std, asset_returns_mean, s=50, alpha=0.5, label='Individual Assets')
            
            # Plot the portfolio
            portfolio_std = risk_metrics["standard_deviation"]
            portfolio_return = return_metrics["arithmetic_mean_return"]
            ax2.scatter(portfolio_std, portfolio_return, s=200, c='red', marker='*', label='Portfolio')
            
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.set_xlabel('Standard Deviation (Risk)')
            ax2.set_ylabel('Expected Return')
            ax2.set_title('Risk/Return Profile')
            ax2.legend()
            
            # Add annotations for key assets
            top_5_weights_idx = np.argsort(portfolio_weights)[-5:]
            for idx in top_5_weights_idx:
                ax2.annotate(asset_names[idx], 
                          (asset_returns_std[idx], asset_returns_mean[idx]),
                          xytext=(5, 5), textcoords='offset points')
        
        # 3. Correlation Heatmap
        ax3 = fig.add_subplot(gs[0, 2])
        
        if covariance_matrix is not None:
            # Convert covariance to correlation
            std_devs = np.sqrt(np.diag(covariance_matrix))
            corr_matrix = covariance_matrix / np.outer(std_devs, std_devs)
            
            # Create correlation heatmap
            sns.heatmap(corr_matrix, ax=ax3, cmap='coolwarm', annot=False, 
                     xticklabels=False, yticklabels=False)
            ax3.set_title('Asset Correlation Matrix')
        else:
            ax3.text(0.5, 0.5, "Correlation matrix not available", 
                  ha='center', va='center', fontsize=12)
            ax3.set_title('Asset Correlation Matrix')
        
        # 4. Performance Metrics Table
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.axis('tight')
        ax4.axis('off')
        
        metrics_data = []
        
        if asset_returns.ndim == 2:
            metrics_data.extend([
                ['Arithmetic Return', f"{return_metrics['arithmetic_mean_return']:.2%}"],
                ['Geometric Return', f"{return_metrics['geometric_mean_return']:.2%}"],
                ['Volatility', f"{risk_metrics['standard_deviation']:.2%}"],
                ['Sharpe Ratio', f"{risk_adj_metrics['sharpe_ratio']:.2f}"],
                ['Sortino Ratio', f"{risk_adj_metrics['sortino_ratio']:.2f}"],
                ['Max Drawdown', f"{risk_metrics['max_drawdown']:.2%}"]
            ])
        else:
            metrics_data.extend([
                ['Expected Return', f"{return_metrics['expected_return']:.2%}"],
                ['Volatility', f"{risk_metrics['standard_deviation']:.2%}"],
                ['Sharpe Ratio', f"{risk_adj_metrics['sharpe_ratio']:.2f}"]
            ])
        
        table = ax4.table(cellText=metrics_data, colLabels=['Metric', 'Value'], 
                      loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax4.set_title('Key Performance Metrics')
        
        # 5. Diversification Metrics
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.axis('tight')
        ax5.axis('off')
        
        # Calculate diversification metrics
        num_assets = sum(portfolio_weights > 0)
        hhi = np.sum(portfolio_weights ** 2)
        effective_n = 1 / hhi if hhi > 0 else 0
        
        div_metrics = [
            ['Number of Assets', f"{num_assets}"],
            ['HHI', f"{hhi:.4f}"],
            ['Effective N', f"{effective_n:.2f}"],
            ['Top Holding', f"{asset_names[np.argmax(portfolio_weights)]} ({np.max(portfolio_weights):.2%})"],
            ['Top 3 Holdings', f"{np.sum(np.sort(portfolio_weights)[-3:]):.2%}"]
        ]
        
        table = ax5.table(cellText=div_metrics, colLabels=['Metric', 'Value'], 
                      loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax5.set_title('Diversification Metrics')
        
        # 6. Historical Performance (if time series provided)
        ax6 = fig.add_subplot(gs[1, 2])
        
        if asset_returns.ndim == 2:
            # Calculate portfolio returns
            portfolio_returns = asset_returns @ portfolio_weights
            
            # Calculate cumulative returns
            cumulative_returns = np.cumprod(1 + portfolio_returns) - 1
            
            # Plot cumulative returns
            ax6.plot(cumulative_returns)
            ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax6.set_title('Cumulative Portfolio Returns')
            ax6.set_xlabel('Time')
            ax6.set_ylabel('Cumulative Return')
            
            # Add grid
            ax6.grid(True, alpha=0.3)
        else:
            ax6.text(0.5, 0.5, "Time series data not available", 
                  ha='center', va='center', fontsize=12)
            ax6.set_title('Cumulative Portfolio Returns')
        
        # 7. Return Distribution (if time series provided)
        ax7 = fig.add_subplot(gs[2, 0])
        
        if asset_returns.ndim == 2:
            # Calculate portfolio returns
            portfolio_returns = asset_returns @ portfolio_weights
            
            # Create histogram
            sns.histplot(portfolio_returns, kde=True, ax=ax7)
            ax7.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax7.set_title('Return Distribution')
            ax7.set_xlabel('Return')
            ax7.set_ylabel('Frequency')
        else:
            ax7.text(0.5, 0.5, "Time series data not available", 
                  ha='center', va='center', fontsize=12)
            ax7.set_title('Return Distribution')
        
        # 8. Drawdown Chart (if time series provided)
        ax8 = fig.add_subplot(gs[2, 1])
        
        if asset_returns.ndim == 2:
            # Calculate portfolio returns
            portfolio_returns = asset_returns @ portfolio_weights
            
            # Calculate cumulative returns
            cumulative_returns = np.cumprod(1 + portfolio_returns)
            
            # Calculate drawdowns
            running_max = np.maximum.accumulate(cumulative_returns)
            drawdowns = (cumulative_returns / running_max) - 1
            
            # Plot drawdowns
            ax8.fill_between(range(len(drawdowns)), 0, drawdowns, color='red', alpha=0.3)
            ax8.plot(drawdowns, color='red', alpha=0.5)
            ax8.set_title('Portfolio Drawdowns')
            ax8.set_xlabel('Time')
            ax8.set_ylabel('Drawdown')
            
            # Add grid
            ax8.grid(True, alpha=0.3)
        else:
            ax8.text(0.5, 0.5, "Time series data not available", 
                  ha='center', va='center', fontsize=12)
            ax8.set_title('Portfolio Drawdowns')
        
        # 9. Risk Contribution (if covariance matrix provided)
        ax9 = fig.add_subplot(gs[2, 2])
        
        if covariance_matrix is not None:
            # Calculate risk contribution
            portfolio_risk = np.sqrt(portfolio_weights.T @ covariance_matrix @ portfolio_weights)
            marginal_risk_contribution = covariance_matrix @ portfolio_weights / portfolio_risk
            risk_contribution = portfolio_weights * marginal_risk_contribution
            
            # Normalize to percentage
            risk_contribution_pct = risk_contribution / np.sum(risk_contribution)
            
            # Only include significant contributions
            threshold = 0.01  # 1%
            significant_risks = [r for r in risk_contribution_pct if r >= threshold]
            significant_names = [asset_names[i] for i, r in enumerate(risk_contribution_pct) if r >= threshold]
            
            if len(significant_risks) < len(risk_contribution_pct):
                significant_risks.append(sum(r for r in risk_contribution_pct if r < threshold))
                significant_names.append("Other")
            
            # Create pie chart
            ax9.pie(significant_risks, labels=significant_names, autopct='%1.1f%%')
            ax9.set_title('Risk Contribution')
        else:
            ax9.text(0.5, 0.5, "Covariance matrix not available", 
                  ha='center', va='center', fontsize=12)
            ax9.set_title('Risk Contribution')
        
        # Add title to the figure
        fig.suptitle('Portfolio Dashboard', fontsize=16)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.97])  # Adjust for the suptitle
        
        return fig


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create an instance of the analyzer
    analyzer = PortfolioAnalyzer(risk_free_rate=0.02)
    
    # Generate sample data
    np.random.seed(42)
    
    # Create 5 assets with returns over 252 days (1 year)
    num_assets = 5
    num_days = 252
    
    # Generate correlated returns
    correlation = np.array([
        [1.0, 0.5, 0.3, 0.2, 0.1],
        [0.5, 1.0, 0.7, 0.3, 0.2],
        [0.3, 0.7, 1.0, 0.4, 0.3],
        [0.2, 0.3, 0.4, 1.0, 0.5],
        [0.1, 0.2, 0.3, 0.5, 1.0]
    ])
    
    # Create covariance matrix (assuming some volatilities)
    vols = np.array([0.15, 0.18, 0.22, 0.25, 0.30])
    cov_matrix = np.outer(vols, vols) * correlation
    
    # Generate returns using multivariate normal distribution
    asset_returns = np.random.multivariate_normal(
        mean=[0.05, 0.07, 0.10, 0.12, 0.15],  # Annualized expected returns
        cov=cov_matrix / 252,  # Daily covariance
        size=num_days
    )
    
    # Create sample portfolio weights
    portfolio_weights = np.array([0.25, 0.20, 0.20, 0.15, 0.20])
    
    # Asset names
    asset_names = ["Asset A", "Asset B", "Asset C", "Asset D", "Asset E"]
    
    # Calculate return metrics
    return_metrics = analyzer.calculate_returns(portfolio_weights, asset_returns)
    print("Return metrics:")
    for key, value in return_metrics.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: Array of shape {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    # Calculate risk metrics
    risk_metrics = analyzer.calculate_risk_metrics(portfolio_weights, asset_returns, cov_matrix)
    print("\nRisk metrics:")
    for key, value in risk_metrics.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: Array of shape {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    # Calculate risk-adjusted return metrics
    risk_adj_metrics = analyzer.calculate_risk_adjusted_returns(portfolio_weights, asset_returns, cov_matrix)
    print("\nRisk-adjusted return metrics:")
    for key, value in risk_adj_metrics.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: Array of shape {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    # Create a sample asset_data DataFrame for portfolio characteristics
    asset_data = pd.DataFrame({
        "name": asset_names,
        "sector": ["Technology", "Healthcare", "Finance", "Energy", "Consumer"],
        "market_cap": [50e9, 30e9, 80e9, 15e9, 5e9],
        "country": ["USA", "USA", "Europe", "Asia", "USA"]
    })
    
    # Calculate portfolio characteristics
    characteristics = analyzer.calculate_portfolio_characteristics(portfolio_weights, asset_data)
    print("\nPortfolio characteristics:")
    for key, value in characteristics.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")
    
    # Run stress test with sample scenarios
    scenarios = {
        "market_crash": {
            "0": -0.40,  # Asset A (Technology)
            "1": -0.30,  # Asset B (Healthcare)
            "2": -0.50,  # Asset C (Finance)
            "3": -0.45,  # Asset D (Energy)
            "4": -0.35   # Asset E (Consumer)
        },
        "inflation_spike": {
            "0": -0.10,  # Asset A (Technology)
            "1": 0.05,   # Asset B (Healthcare)
            "2": 0.10,   # Asset C (Finance)
            "3": 0.20,   # Asset D (Energy)
            "4": -0.15   # Asset E (Consumer)
        },
        "tech_boom": {
            "0": 0.40,   # Asset A (Technology)
            "1": 0.15,   # Asset B (Healthcare)
            "2": 0.10,   # Asset C (Finance)
            "3": -0.05,  # Asset D (Energy)
            "4": 0.20    # Asset E (Consumer)
        }
    }
    
    stress_test_results = analyzer.run_stress_test(portfolio_weights, asset_returns, scenarios)
    print("\nStress test results:")
    for scenario, results in stress_test_results["scenarios"].items():
        print(f"  {scenario}:")
        for key, value in results.items():
            print(f"    {key}: {value}")
    
    # Create portfolio dashboard
    dashboard = analyzer.create_portfolio_dashboard(
        portfolio_weights, asset_returns, asset_names, cov_matrix
    )
    
    plt.show()