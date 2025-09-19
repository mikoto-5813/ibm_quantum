import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Union, Optional, Any, Callable
import logging
from functools import partial
import time
import datetime
from copy import deepcopy

logger = logging.getLogger(__name__)

class BacktestEngine:
    """
    Run backtest simulations for portfolio strategies.
    
    This class implements a framework for backtesting portfolio optimization
    strategies, calculating performance metrics, and visualizing results.
    """
    
    def __init__(self, 
               price_data: pd.DataFrame, 
               initial_capital: float = 1000000.0, 
               transaction_cost_model: Dict = {"type": "percentage", "value": 0.001}):
        """
        Initialize backtest engine.
        
        Args:
            price_data (pd.DataFrame): Historical price data (can be OHLCV format)
            initial_capital (float): Initial capital for the portfolio
            transaction_cost_model (Dict): Transaction cost model configuration
                e.g., {"type": "percentage", "value": 0.001} for 0.1% fee
        """
        self.price_data = price_data
        self.initial_capital = initial_capital
        self.transaction_cost_model = transaction_cost_model
        
        logger.info(f"Initialized BacktestEngine with initial capital {initial_capital:.2f}")
        
        # Get close prices
        if isinstance(price_data.columns, pd.MultiIndex):
            # Handle MultiIndex columns (e.g., from yfinance)
            tickers = price_data.columns.levels[1].unique()
            self.close_prices = pd.DataFrame(index=price_data.index)
            
            for ticker in tickers:
                if ('Close', ticker) in price_data.columns:
                    self.close_prices[ticker] = price_data[('Close', ticker)]
                elif ('Adj Close', ticker) in price_data.columns:
                    self.close_prices[ticker] = price_data[('Adj Close', ticker)]
        else:
            # Handle standard columns
            if 'Close' in price_data.columns:
                self.close_prices = price_data[['Close']]
            elif 'Adj Close' in price_data.columns:
                self.close_prices = price_data[['Adj Close']]
            else:
                # Assume price_data is already close prices
                self.close_prices = price_data
        
        # Calculate daily returns
        self.returns = self.close_prices.pct_change().fillna(0)
        
        # Validate transaction cost model
        self._validate_transaction_cost_model()
    
    def _validate_transaction_cost_model(self):
        """
        Validate the transaction cost model configuration.
        """
        valid_types = ["percentage", "fixed", "slippage", "combined"]
        
        if "type" not in self.transaction_cost_model:
            logger.warning("Transaction cost model missing 'type'. Defaulting to percentage.")
            self.transaction_cost_model["type"] = "percentage"
        
        if self.transaction_cost_model["type"] not in valid_types:
            logger.warning(f"Invalid transaction cost type: {self.transaction_cost_model['type']}. Defaulting to percentage.")
            self.transaction_cost_model["type"] = "percentage"
        
        if "value" not in self.transaction_cost_model:
            logger.warning("Transaction cost model missing 'value'. Defaulting to 0.001 (0.1%).")
            self.transaction_cost_model["value"] = 0.001
        
        if self.transaction_cost_model["type"] == "combined":
            if "percentage" not in self.transaction_cost_model:
                logger.warning("Combined transaction cost model missing 'percentage'. Defaulting to 0.001 (0.1%).")
                self.transaction_cost_model["percentage"] = 0.001
            
            if "fixed" not in self.transaction_cost_model:
                logger.warning("Combined transaction cost model missing 'fixed'. Defaulting to 5.0.")
                self.transaction_cost_model["fixed"] = 5.0
    
    def _calculate_transaction_costs(self, 
                                  old_weights: np.ndarray, 
                                  new_weights: np.ndarray, 
                                  portfolio_value: float) -> float:
        """
        Calculate transaction costs.
        
        Args:
            old_weights (np.ndarray): Previous portfolio weights
            new_weights (np.ndarray): New portfolio weights
            portfolio_value (float): Current portfolio value
            
        Returns:
            float: Transaction costs
        """
        # Calculate turnover (sum of absolute weight changes)
        turnover = np.sum(np.abs(new_weights - old_weights))
        
        # Calculate costs based on the model
        cost_type = self.transaction_cost_model["type"]
        
        if cost_type == "percentage":
            cost = turnover * portfolio_value * self.transaction_cost_model["value"]
        
        elif cost_type == "fixed":
            # Number of trades (non-zero weight changes)
            num_trades = np.sum(np.abs(new_weights - old_weights) > 1e-6)
            cost = num_trades * self.transaction_cost_model["value"]
        
        elif cost_type == "slippage":
            # Simple slippage model based on turnover
            slippage_factor = self.transaction_cost_model["value"]
            cost = turnover * portfolio_value * slippage_factor
        
        elif cost_type == "combined":
            # Percentage component
            pct_cost = turnover * portfolio_value * self.transaction_cost_model["percentage"]
            
            # Fixed component
            num_trades = np.sum(np.abs(new_weights - old_weights) > 1e-6)
            fixed_cost = num_trades * self.transaction_cost_model["fixed"]
            
            cost = pct_cost + fixed_cost
        
        else:
            logger.warning(f"Unknown transaction cost type: {cost_type}. Using zero cost.")
            cost = 0.0
        
        return cost
    
    def run_backtest(self, 
                   strategy: Callable, 
                   start_date: Optional[str] = None, 
                   end_date: Optional[str] = None, 
                   rebalance_frequency: str = "month") -> pd.DataFrame:
        """
        Run backtest simulation.
        
        Args:
            strategy (Callable): Strategy function that takes price history and returns weights
            start_date (str, optional): Start date for the backtest
            end_date (str, optional): End date for the backtest
            rebalance_frequency (str): Frequency to rebalance the portfolio
                Options: "day", "week", "month", "quarter", "year", or number of days
            
        Returns:
            pd.DataFrame: Backtest results
        """
        logger.info(f"Running backtest with rebalance frequency: {rebalance_frequency}")
        
        # Filter date range
        prices = self.close_prices.copy()
        
        if start_date:
            prices = prices[prices.index >= start_date]
        
        if end_date:
            prices = prices[prices.index <= end_date]
        
        if len(prices) == 0:
            logger.error("No data available for the specified date range")
            return pd.DataFrame()
        
        # Convert rebalance_frequency to pandas offset string
        rebalance_offset = self._get_rebalance_offset(rebalance_frequency)
        
        # Define rebalance dates
        if isinstance(rebalance_offset, int):
            # If rebalance_offset is an integer, rebalance every N days
            rebalance_dates = prices.index[::rebalance_offset]
        else:
            # Use pandas offset for other frequencies
            rebalance_dates = pd.date_range(
                start=prices.index[0], 
                end=prices.index[-1], 
                freq=rebalance_offset
            )
            # Ensure rebalance dates exist in our price index
            rebalance_dates = [date for date in rebalance_dates if date in prices.index]
            
            # Add the first date if not already included
            if prices.index[0] not in rebalance_dates:
                rebalance_dates = [prices.index[0]] + rebalance_dates
        
        logger.info(f"Backtest period: {prices.index[0]} to {prices.index[-1]}")
        logger.info(f"Number of rebalance dates: {len(rebalance_dates)}")
        
        # Initialize results
        columns = [
            'portfolio_value', 
            'cash', 
            'positions_value',
            'transaction_costs',
            'turnover',
            'weights',
            'returns'
        ]
        
        results = pd.DataFrame(index=prices.index, columns=columns)
        
        # Initialize portfolio state
        portfolio_value = self.initial_capital
        cash = portfolio_value  # Start with all cash
        positions = np.zeros(len(prices.columns))
        weights = np.zeros(len(prices.columns))
        
        # Store initial state
        results.loc[prices.index[0], 'portfolio_value'] = portfolio_value
        results.loc[prices.index[0], 'cash'] = cash
        results.loc[prices.index[0], 'positions_value'] = 0.0
        results.loc[prices.index[0], 'transaction_costs'] = 0.0
        results.loc[prices.index[0], 'turnover'] = 0.0
        results.loc[prices.index[0], 'weights'] = [weights]
        results.loc[prices.index[0], 'returns'] = 0.0
        
        # Run backtest
        previous_date = prices.index[0]
        
        try:
            for i, current_date in enumerate(prices.index[1:], 1):
                current_prices = prices.loc[current_date].values
                
                # Update positions value based on price changes
                positions_value = np.sum(positions * current_prices)
                
                # Update portfolio value
                portfolio_value = cash + positions_value
                
                # Calculate return for this period
                prev_portfolio_value = results.loc[previous_date, 'portfolio_value']
                period_return = (portfolio_value / prev_portfolio_value) - 1 if prev_portfolio_value > 0 else 0
                
                # Check if we need to rebalance
                if current_date in rebalance_dates:
                    logger.info(f"Rebalancing on {current_date}")
                    
                    # Calculate current weights
                    if portfolio_value > 0:
                        current_weights = (positions * current_prices) / portfolio_value
                    else:
                        current_weights = np.zeros(len(positions))
                    
                    # Get historical prices up to current date
                    history = prices.loc[:current_date]
                    
                    # Call strategy function to get new target weights
                    try:
                        target_weights = strategy(history)
                        
                        # Validate and normalize weights
                        target_weights = np.asarray(target_weights).flatten()
                        
                        if len(target_weights) != len(positions):
                            logger.warning(f"Strategy returned {len(target_weights)} weights, but {len(positions)} expected")
                            # Pad or truncate weights
                            if len(target_weights) < len(positions):
                                target_weights = np.pad(target_weights, (0, len(positions) - len(target_weights)))
                            else:
                                target_weights = target_weights[:len(positions)]
                        
                        # Normalize weights to sum to 1
                        if np.sum(target_weights) > 0:
                            target_weights = target_weights / np.sum(target_weights)
                        
                    except Exception as e:
                        logger.error(f"Error in strategy function: {e}")
                        # Default to current weights
                        target_weights = current_weights
                    
                    # Calculate transaction costs
                    transaction_costs = self._calculate_transaction_costs(
                        current_weights, target_weights, portfolio_value)
                    
                    # Calculate turnover
                    turnover = np.sum(np.abs(target_weights - current_weights))
                    
                    # Update cash (deduct transaction costs)
                    cash -= transaction_costs
                    
                    # Update portfolio value
                    portfolio_value -= transaction_costs
                    
                    # Calculate new positions
                    positions = (portfolio_value * target_weights) / current_prices
                    
                    # Update cash (account for rounding)
                    positions_value = np.sum(positions * current_prices)
                    cash = portfolio_value - positions_value
                    
                else:
                    # Not a rebalance date
                    transaction_costs = 0.0
                    turnover = 0.0
                
                # Update results
                results.loc[current_date, 'portfolio_value'] = portfolio_value
                results.loc[current_date, 'cash'] = cash
                results.loc[current_date, 'positions_value'] = positions_value
                results.loc[current_date, 'transaction_costs'] = transaction_costs
                results.loc[current_date, 'turnover'] = turnover
                
                # Calculate and store weights
                if portfolio_value > 0:
                    weights = (positions * current_prices) / portfolio_value
                else:
                    weights = np.zeros(len(positions))
                
                results.loc[current_date, 'weights'] = [weights]
                results.loc[current_date, 'returns'] = period_return
                
                # Update previous date
                previous_date = current_date
            
            logger.info("Backtest completed successfully")
            
        except Exception as e:
            logger.error(f"Error during backtest: {e}")
            # Return partial results
            logger.info("Returning partial results")
        
        # Calculate cumulative returns
        results['cumulative_returns'] = (1 + results['returns']).cumprod() - 1
        
        return results
    
    def _get_rebalance_offset(self, frequency: Union[str, int]) -> Union[str, int]:
        """
        Convert rebalance frequency to pandas offset.
        
        Args:
            frequency (str or int): Rebalance frequency
            
        Returns:
            str or int: Pandas offset string or number of days
        """
        if isinstance(frequency, int):
            return frequency
        
        frequency = frequency.lower()
        
        if frequency == "day":
            return "B"  # Business day
        elif frequency == "week":
            return "W-FRI"  # Weekly on Friday
        elif frequency == "month":
            return "BM"  # Business month end
        elif frequency == "quarter":
            return "BQ"  # Business quarter end
        elif frequency == "year":
            return "BY"  # Business year end
        else:
            try:
                # Try to parse as pandas frequency string
                pd.date_range(start='2020-01-01', periods=2, freq=frequency)
                return frequency
            except:
                logger.warning(f"Unknown frequency: {frequency}. Defaulting to month.")
                return "BM"
    
    def run_monte_carlo_simulation(self, 
                                strategy: Callable, 
                                num_simulations: int = 1000, 
                                simulation_params: Dict = None) -> Dict[str, Any]:
        """
        Run Monte Carlo simulation.
        
        Args:
            strategy (Callable): Strategy function that takes price history and returns weights
            num_simulations (int): Number of simulations to run
            simulation_params (Dict): Parameters for the simulation
                
        Returns:
            Dict[str, Any]: Monte Carlo simulation results
        """
        logger.info(f"Running Monte Carlo simulation with {num_simulations} iterations")
        
        # Default simulation parameters
        default_params = {
            "start_date": None,
            "end_date": None,
            "rebalance_frequency": "month",
            "return_model": "bootstrap",  # "bootstrap", "normal", "t", "garch"
            "bootstrap_block_size": 20,  # For block bootstrap
            "return_drift": 0.0,  # For adding drift to returns
            "volatility_scale": 1.0,  # For scaling volatility
            "seed": 42  # Random seed
        }
        
        # Update with provided parameters
        if simulation_params:
            params = {**default_params, **simulation_params}
        else:
            params = default_params
        
        # Set random seed
        np.random.seed(params["seed"])
        
        # Get historical returns for simulation
        returns = self.returns.copy()
        
        if params["start_date"]:
            returns = returns[returns.index >= params["start_date"]]
        
        if params["end_date"]:
            returns = returns[returns.index <= params["end_date"]]
        
        # Simulation results
        simulations = []
        
        # Pre-calculate return data for each simulation
        simulated_returns_list = []
        
        for i in range(num_simulations):
            # Generate simulated returns based on the model
            simulated_returns = self._generate_simulated_returns(
                returns, 
                model=params["return_model"],
                block_size=params["bootstrap_block_size"],
                drift=params["return_drift"],
                vol_scale=params["volatility_scale"]
            )
            simulated_returns_list.append(simulated_returns)
        
        # Run simulations
        for i, simulated_returns in enumerate(simulated_returns_list):
            logger.info(f"Running simulation {i+1}/{num_simulations}")
            
            # Create price series from returns
            prices = (1 + simulated_returns).cumprod()
            prices.iloc[0] = 1.0  # Set initial prices
            
            # Scale to match original price levels
            if hasattr(self, 'initial_prices'):
                for col in prices.columns:
                    prices[col] *= self.initial_prices.get(col, 1.0)
            
            # Create a new backtest engine for this simulation
            sim_engine = BacktestEngine(
                price_data=prices,
                initial_capital=self.initial_capital,
                transaction_cost_model=self.transaction_cost_model
            )
            
            # Run backtest
            sim_results = sim_engine.run_backtest(
                strategy=strategy,
                rebalance_frequency=params["rebalance_frequency"]
            )
            
            # Store results
            simulations.append(sim_results)
        
        # Extract portfolio values from each simulation
        portfolio_values = pd.DataFrame({
            f"sim_{i}": sim['portfolio_value'] for i, sim in enumerate(simulations)
        })
        
        # Calculate statistics across simulations
        stats = self._calculate_monte_carlo_statistics(portfolio_values)
        
        logger.info("Monte Carlo simulation completed successfully")
        
        # Return combined results
        return {
            "simulations": simulations,
            "portfolio_values": portfolio_values,
            "statistics": stats,
            "parameters": params
        }
    
    def _generate_simulated_returns(self, 
                                 returns: pd.DataFrame, 
                                 model: str = "bootstrap",
                                 block_size: int = 20,
                                 drift: float = 0.0,
                                 vol_scale: float = 1.0) -> pd.DataFrame:
        """
        Generate simulated returns based on a model.
        
        Args:
            returns (pd.DataFrame): Historical returns
            model (str): Return model type
            block_size (int): Block size for block bootstrap
            drift (float): Additional drift to add to returns
            vol_scale (float): Volatility scaling factor
            
        Returns:
            pd.DataFrame: Simulated returns
        """
        n_periods = len(returns)
        n_assets = len(returns.columns)
        
        # Create dataframe for simulated returns
        simulated_returns = pd.DataFrame(
            index=returns.index, 
            columns=returns.columns
        )
        
        if model == "bootstrap":
            # Simple bootstrap (random sampling with replacement)
            indices = np.random.choice(n_periods, size=n_periods, replace=True)
            simulated_returns = returns.iloc[indices].reset_index(drop=True)
            simulated_returns.index = returns.index
            
        elif model == "block_bootstrap":
            # Block bootstrap
            blocks = []
            # Number of blocks needed
            n_blocks = int(np.ceil(n_periods / block_size))
            
            # Generate random starting points for blocks
            for _ in range(n_blocks):
                start_idx = np.random.randint(0, n_periods - block_size + 1)
                block = returns.iloc[start_idx:start_idx + block_size]
                blocks.append(block)
            
            # Combine blocks
            simulated_returns = pd.concat(blocks, ignore_index=True)
            # Trim to original length
            simulated_returns = simulated_returns.iloc[:n_periods]
            # Set index
            simulated_returns.index = returns.index
            
        elif model == "normal":
            # Fit normal distribution to each asset's returns
            for col in returns.columns:
                mean = returns[col].mean()
                std = returns[col].std()
                # Generate random returns
                sim_returns = np.random.normal(
                    loc=mean + drift,
                    scale=std * vol_scale,
                    size=n_periods
                )
                simulated_returns[col] = sim_returns
                
        elif model == "t":
            # Fit t-distribution to each asset's returns
            for col in returns.columns:
                # Estimate t-distribution parameters
                params = stats.t.fit(returns[col].dropna())
                df, loc, scale = params
                # Generate random returns
                sim_returns = stats.t.rvs(
                    df=df,
                    loc=loc + drift,
                    scale=scale * vol_scale,
                    size=n_periods
                )
                simulated_returns[col] = sim_returns
                
        elif model == "garch":
            # Use GARCH model for each asset
            try:
                from arch import arch_model
                
                for col in returns.columns:
                    # Fit GARCH model
                    model = arch_model(returns[col].dropna(), vol='Garch', p=1, q=1)
                    result = model.fit(disp='off')
                    
                    # Forecast volatility
                    forecasts = result.forecast(horizon=n_periods)
                    forecast_vol = np.sqrt(forecasts.variance.values[-1])
                    
                    # Generate returns with time-varying volatility
                    sim_returns = np.random.normal(
                        loc=result.params['mu'] + drift,
                        scale=forecast_vol * vol_scale
                    )
                    simulated_returns[col] = sim_returns
            except ImportError:
                logger.warning("GARCH model requires 'arch' package. Falling back to normal model.")
                # Fall back to normal model
                return self._generate_simulated_returns(returns, model="normal", drift=drift, vol_scale=vol_scale)
                
        elif model == "empirical":
            # Use empirical distribution (random sampling from actual returns)
            for col in returns.columns:
                # Sample from the empirical distribution
                values = returns[col].dropna().values
                sim_returns = np.random.choice(values, size=n_periods, replace=True)
                # Add drift and scale volatility
                sim_returns = sim_returns + drift
                sim_returns = (sim_returns - np.mean(sim_returns)) * vol_scale + np.mean(sim_returns)
                simulated_returns[col] = sim_returns
                
        else:
            logger.warning(f"Unknown return model: {model}. Falling back to bootstrap.")
            return self._generate_simulated_returns(returns, model="bootstrap")
        
        return simulated_returns
    
    def _calculate_monte_carlo_statistics(self, portfolio_values: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate statistics from Monte Carlo simulation.
        
        Args:
            portfolio_values (pd.DataFrame): Portfolio values from simulations
            
        Returns:
            Dict[str, Any]: Statistics
        """
        # Convert to returns
        returns = portfolio_values.pct_change().fillna(0)
        
        # Calculate cumulative returns
        cum_returns = (1 + returns).cumprod() - 1
        
        # Calculate final values
        final_values = portfolio_values.iloc[-1]
        
        # Final returns
        initial_value = portfolio_values.iloc[0].mean()
        final_returns = (final_values / initial_value) - 1
        
        # Calculate statistics
        stats = {
            "mean_final_value": final_values.mean(),
            "median_final_value": final_values.median(),
            "std_final_value": final_values.std(),
            "min_final_value": final_values.min(),
            "max_final_value": final_values.max(),
            
            "mean_final_return": final_returns.mean(),
            "median_final_return": final_returns.median(),
            "std_final_return": final_returns.std(),
            "min_final_return": final_returns.min(),
            "max_final_return": final_returns.max(),
            
            "percentiles": {
                "5%": final_values.quantile(0.05),
                "10%": final_values.quantile(0.10),
                "25%": final_values.quantile(0.25),
                "50%": final_values.quantile(0.50),
                "75%": final_values.quantile(0.75),
                "90%": final_values.quantile(0.90),
                "95%": final_values.quantile(0.95),
            }
        }
        
        # Calculate probability of loss
        prob_loss = (final_returns < 0).mean()
        stats["probability_of_loss"] = prob_loss
        
        # Calculate Value at Risk (VaR)
        var_95 = final_returns.quantile(0.05)  # 95% confidence level
        var_99 = final_returns.quantile(0.01)  # 99% confidence level
        
        stats["value_at_risk_95"] = var_95
        stats["value_at_risk_99"] = var_99
        
        # Calculate maximum drawdowns for each simulation
        max_drawdowns = []
        
        for col in portfolio_values.columns:
            values = portfolio_values[col]
            # Calculate drawdowns
            running_max = np.maximum.accumulate(values)
            drawdowns = (values / running_max) - 1
            max_drawdown = drawdowns.min()
            max_drawdowns.append(max_drawdown)
        
        stats["mean_max_drawdown"] = np.mean(max_drawdowns)
        stats["median_max_drawdown"] = np.median(max_drawdowns)
        stats["min_max_drawdown"] = np.min(max_drawdowns)
        stats["max_max_drawdown"] = np.max(max_drawdowns)
        
        return stats
    
    def evaluate_performance(self, backtest_results: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate strategy performance.
        
        Args:
            backtest_results (pd.DataFrame): Backtest results
            
        Returns:
            Dict[str, Any]: Performance metrics
        """
        logger.info("Evaluating backtest performance")
        
        # Extract portfolio values and returns
        portfolio_values = backtest_results['portfolio_value']
        returns = backtest_results['returns']
        
        # Basic performance metrics
        metrics = {}
        
        # Date range
        metrics["start_date"] = backtest_results.index[0]
        metrics["end_date"] = backtest_results.index[-1]
        metrics["days"] = len(backtest_results)
        
        # Calculate annual factor based on frequency of returns
        if isinstance(backtest_results.index, pd.DatetimeIndex):
            # Get average days between observations
            if len(backtest_results) > 1:
                avg_days = (backtest_results.index[-1] - backtest_results.index[0]).days / (len(backtest_results) - 1)
                annual_factor = 365 / avg_days
            else:
                annual_factor = 252  # Default to daily
        else:
            annual_factor = 252  # Default to daily
        
        # Return metrics
        metrics["total_return"] = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
        metrics["cagr"] = (1 + metrics["total_return"]) ** (annual_factor / len(returns)) - 1
        
        # Calculate returns at different frequencies
        if isinstance(backtest_results.index, pd.DatetimeIndex):
            # Monthly returns
            monthly_returns = pd.Series(dtype=float)
            if len(backtest_results) > 20:  # Need enough data for monthly
                monthly_returns = backtest_results['portfolio_value'].resample('M').last().pct_change().dropna()
            
            # Quarterly returns
            quarterly_returns = pd.Series(dtype=float)
            if len(backtest_results) > 60:  # Need enough data for quarterly
                quarterly_returns = backtest_results['portfolio_value'].resample('Q').last().pct_change().dropna()
            
            # Yearly returns
            yearly_returns = pd.Series(dtype=float)
            if len(backtest_results) > 250:  # Need enough data for yearly
                yearly_returns = backtest_results['portfolio_value'].resample('Y').last().pct_change().dropna()
            
            metrics["monthly_returns"] = {
                "mean": monthly_returns.mean() if len(monthly_returns) > 0 else None,
                "median": monthly_returns.median() if len(monthly_returns) > 0 else None,
                "min": monthly_returns.min() if len(monthly_returns) > 0 else None,
                "max": monthly_returns.max() if len(monthly_returns) > 0 else None,
                "positive_months": (monthly_returns > 0).mean() if len(monthly_returns) > 0 else None
            }
            
            metrics["quarterly_returns"] = {
                "mean": quarterly_returns.mean() if len(quarterly_returns) > 0 else None,
                "median": quarterly_returns.median() if len(quarterly_returns) > 0 else None,
                "min": quarterly_returns.min() if len(quarterly_returns) > 0 else None,
                "max": quarterly_returns.max() if len(quarterly_returns) > 0 else None,
                "positive_quarters": (quarterly_returns > 0).mean() if len(quarterly_returns) > 0 else None
            }
            
            metrics["yearly_returns"] = {
                "mean": yearly_returns.mean() if len(yearly_returns) > 0 else None,
                "median": yearly_returns.median() if len(yearly_returns) > 0 else None,
                "min": yearly_returns.min() if len(yearly_returns) > 0 else None,
                "max": yearly_returns.max() if len(yearly_returns) > 0 else None,
                "positive_years": (yearly_returns > 0).mean() if len(yearly_returns) > 0 else None
            }
        
        # Risk metrics
        metrics["volatility"] = returns.std() * np.sqrt(annual_factor)
        
        # Downside risk (semi-standard deviation)
        downside_returns = returns[returns < 0]
        metrics["downside_risk"] = downside_returns.std() * np.sqrt(annual_factor)
        
        # Sharpe ratio (assuming risk-free rate of 0 for simplicity)
        risk_free_rate = 0.0  # Could be customized
        excess_returns = returns - (risk_free_rate / annual_factor)
        metrics["sharpe_ratio"] = (excess_returns.mean() / returns.std()) * np.sqrt(annual_factor)
        
        # Sortino ratio
        metrics["sortino_ratio"] = (excess_returns.mean() / downside_returns.std()) * np.sqrt(annual_factor) if len(downside_returns) > 0 else np.inf
        
        # Maximum drawdown
        drawdowns = self.calculate_drawdowns(backtest_results['portfolio_value'])
        metrics["max_drawdown"] = drawdowns['drawdown'].min()
        metrics["avg_drawdown"] = drawdowns['drawdown'].mean()
        
        # Find longest drawdown period
        longest_drawdown = 0
        current_drawdown = 0
        
        for dd in drawdowns['drawdown']:
            if dd < 0:
                current_drawdown += 1
            else:
                longest_drawdown = max(longest_drawdown, current_drawdown)
                current_drawdown = 0
        
        # Check if we're still in a drawdown at the end
        longest_drawdown = max(longest_drawdown, current_drawdown)
        metrics["longest_drawdown"] = longest_drawdown
        
        # Calmar ratio
        metrics["calmar_ratio"] = metrics["cagr"] / abs(metrics["max_drawdown"]) if metrics["max_drawdown"] != 0 else np.inf
        
        # Value at Risk (VaR)
        metrics["var_95"] = np.percentile(returns, 5)
        metrics["var_99"] = np.percentile(returns, 1)
        
        # Conditional Value at Risk (CVaR) / Expected Shortfall
        metrics["cvar_95"] = returns[returns <= metrics["var_95"]].mean()
        metrics["cvar_99"] = returns[returns <= metrics["var_99"]].mean()
        
        # Average turnover
        if 'turnover' in backtest_results.columns:
            metrics["avg_turnover"] = backtest_results['turnover'].mean()
            metrics["total_turnover"] = backtest_results['turnover'].sum()
        
        # Transaction costs
        if 'transaction_costs' in backtest_results.columns:
            metrics["total_transaction_costs"] = backtest_results['transaction_costs'].sum()
            metrics["avg_transaction_costs"] = backtest_results['transaction_costs'].mean()
            metrics["transaction_costs_pct"] = metrics["total_transaction_costs"] / portfolio_values.iloc[0]
        
        logger.info("Performance evaluation completed")
        return metrics
    
    def calculate_drawdowns(self, equity_curve: pd.Series) -> pd.DataFrame:
        """
        Calculate drawdowns.
        
        Args:
            equity_curve (pd.Series): Portfolio equity curve
            
        Returns:
            pd.DataFrame: Drawdown information
        """
        # Calculate running maximum
        running_max = np.maximum.accumulate(equity_curve)
        
        # Calculate drawdowns
        drawdowns = (equity_curve / running_max) - 1
        
        # Calculate underwater periods
        underwater = drawdowns < 0
        
        # Create drawdown dataframe
        drawdown_info = pd.DataFrame({
            'equity': equity_curve,
            'running_max': running_max,
            'drawdown': drawdowns,
            'underwater': underwater
        })
        
        return drawdown_info
    
    def create_performance_tearsheet(self, backtest_results: pd.DataFrame) -> plt.Figure:
        """
        Create a comprehensive performance tearsheet.
        
        Args:
            backtest_results (pd.DataFrame): Backtest results
            
        Returns:
            plt.Figure: Matplotlib figure with performance tearsheet
        """
        # Calculate performance metrics
        metrics = self.evaluate_performance(backtest_results)
        
        # Extract data
        portfolio_values = backtest_results['portfolio_value']
        returns = backtest_results['returns']
        
        # Create figure
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(4, 2)
        
        # 1. Portfolio Value (Equity Curve)
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(portfolio_values, label='Portfolio Value')
        ax1.set_title('Portfolio Value')
        ax1.grid(True)
        
        # Add metrics as text
        total_return_pct = f"{metrics['total_return'] * 100:.2f}%"
        cagr_pct = f"{metrics['cagr'] * 100:.2f}%"
        ax1.text(0.01, 0.95, f"Total Return: {total_return_pct}", transform=ax1.transAxes)
        ax1.text(0.01, 0.90, f"CAGR: {cagr_pct}", transform=ax1.transAxes)
        
        # 2. Drawdowns
        ax2 = fig.add_subplot(gs[1, :])
        
        # Calculate drawdowns
        drawdowns = self.calculate_drawdowns(portfolio_values)
        
        # Plot drawdowns
        ax2.fill_between(drawdowns.index, 0, drawdowns['drawdown'], color='red', alpha=0.3)
        ax2.set_title('Drawdowns')
        ax2.set_ylim(metrics['max_drawdown'] * 1.1, 0.05)  # Leave some space above 0
        ax2.grid(True)
        
        # Add metrics as text
        max_dd_pct = f"{metrics['max_drawdown'] * 100:.2f}%"
        ax2.text(0.01, 0.95, f"Max Drawdown: {max_dd_pct}", transform=ax2.transAxes)
        ax2.text(0.01, 0.90, f"Longest Drawdown: {metrics['longest_drawdown']} days", transform=ax2.transAxes)
        
        # 3. Monthly Returns Heatmap
        ax3 = fig.add_subplot(gs[2, 0])
        
        # Calculate monthly returns for heatmap
        if isinstance(backtest_results.index, pd.DatetimeIndex) and len(backtest_results) > 20:
            monthly_returns = portfolio_values.resample('M').last().pct_change().dropna()
            
            # Convert to DataFrame with year and month as indices
            monthly_df = monthly_returns.to_frame('returns')
            monthly_df['year'] = monthly_df.index.year
            monthly_df['month'] = monthly_df.index.month
            
            # Pivot for heatmap
            pivot_monthly = monthly_df.pivot_table(index='year', columns='month', values='returns')
            
            # Plot heatmap
            sns.heatmap(pivot_monthly, annot=True, fmt=".2%", cmap='RdYlGn',
                      ax=ax3, center=0, cbar=False)
            ax3.set_title('Monthly Returns')
            
            # Month labels
            month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            ax3.set_xticklabels(month_labels, rotation=45)
        else:
            ax3.text(0.5, 0.5, "Insufficient data for monthly returns heatmap",
                   ha='center', va='center', fontsize=12)
            ax3.set_title('Monthly Returns')
        
        # 4. Return Distribution
        ax4 = fig.add_subplot(gs[2, 1])
        
        # Plot return distribution
        sns.histplot(returns, kde=True, ax=ax4)
        ax4.axvline(0, color='red', linestyle='--', alpha=0.5)
        ax4.set_title('Return Distribution')
        
        # Add metrics as text
        vol_pct = f"{metrics['volatility'] * 100:.2f}%"
        var_pct = f"{metrics['var_95'] * 100:.2f}%"
        positive_days = (returns > 0).mean() * 100
        ax4.text(0.01, 0.95, f"Volatility: {vol_pct}", transform=ax4.transAxes)
        ax4.text(0.01, 0.90, f"VaR (95%): {var_pct}", transform=ax4.transAxes)
        ax4.text(0.01, 0.85, f"Positive Days: {positive_days:.1f}%", transform=ax4.transAxes)
        
        # 5. Metrics Tables
        ax5 = fig.add_subplot(gs[3, 0])
        ax5.axis('tight')
        ax5.axis('off')
        
        # Create metrics table
        metrics_table = [
            ['Metric', 'Value'],
            ['Total Return', f"{metrics['total_return']:.2%}"],
            ['CAGR', f"{metrics['cagr']:.2%}"],
            ['Volatility', f"{metrics['volatility']:.2%}"],
            ['Sharpe Ratio', f"{metrics['sharpe_ratio']:.2f}"],
            ['Sortino Ratio', f"{metrics['sortino_ratio']:.2f}"],
            ['Max Drawdown', f"{metrics['max_drawdown']:.2%}"],
            ['Calmar Ratio', f"{metrics['calmar_ratio']:.2f}"],
            ['VaR (95%)', f"{metrics['var_95']:.2%}"],
            ['CVaR (95%)', f"{metrics['cvar_95']:.2%}"]
        ]
        
        # Add transaction cost metrics if available
        if 'total_transaction_costs' in metrics:
            metrics_table.append(['Transaction Costs', f"{metrics['transaction_costs_pct']:.2%}"])
        
        if 'avg_turnover' in metrics:
            metrics_table.append(['Avg Turnover', f"{metrics['avg_turnover']:.2%}"])
        
        table = ax5.table(cellText=metrics_table[1:], colLabels=metrics_table[0],
                        loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax5.set_title('Performance Metrics')
        
        # 6. Yearly Returns Table
        ax6 = fig.add_subplot(gs[3, 1])
        ax6.axis('tight')
        ax6.axis('off')
        
        # Create yearly returns table if available
        if 'yearly_returns' in metrics and metrics['yearly_returns']['mean'] is not None:
            # Calculate yearly returns
            yearly_returns = portfolio_values.resample('Y').last().pct_change().dropna()
            
            # Create table data
            yearly_table = [['Year', 'Return']]
            
            for year, ret in yearly_returns.items():
                yearly_table.append([year.year, f"{ret:.2%}"])
            
            table = ax6.table(cellText=yearly_table[1:], colLabels=yearly_table[0],
                            loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)
        else:
            ax6.text(0.5, 0.5, "Insufficient data for yearly returns",
                   ha='center', va='center', fontsize=12)
        
        ax6.set_title('Yearly Returns')
        
        # Add title to the figure
        fig.suptitle('Strategy Performance Tearsheet', fontsize=16)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.97])  # Adjust for the suptitle
        
        return fig


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample price data
    np.random.seed(42)
    
    # Generate dates
    start_date = '2020-01-01'
    end_date = '2022-12-31'
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    
    # Generate price data for 5 assets
    num_assets = 5
    assets = [f'Asset_{i+1}' for i in range(num_assets)]
    
    # Initial prices
    initial_prices = np.random.uniform(50, 200, num_assets)
    
    # Generate random returns with some correlation
    rho = 0.3  # Correlation
    cov_matrix = np.ones((num_assets, num_assets)) * rho
    np.fill_diagonal(cov_matrix, 1)
    
    # Generate returns
    returns = np.random.multivariate_normal(
        mean=np.array([0.0001] * num_assets),  # Small daily drift
        cov=cov_matrix * 0.0004,  # Daily volatility
        size=len(dates)
    )
    
    # Convert to prices
    prices = pd.DataFrame(
        np.cumprod(1 + returns, axis=0),
        index=dates,
        columns=assets
    )
    
    # Scale by initial prices
    for i, asset in enumerate(assets):
        prices[asset] *= initial_prices[i]
    
    # Create a simple strategy function
    def equal_weight_strategy(price_history):
        num_assets = len(price_history.columns)
        return np.ones(num_assets) / num_assets
    
    # Initialize backtest engine
    backtest_engine = BacktestEngine(
        price_data=prices,
        initial_capital=100000.0,
        transaction_cost_model={"type": "percentage", "value": 0.001}
    )
    
    # Run backtest
    results = backtest_engine.run_backtest(
        strategy=equal_weight_strategy,
        rebalance_frequency="month"
    )
    
    # Print backtest results
    print("Backtest Results:")
    print(f"Initial Portfolio Value: {results['portfolio_value'].iloc[0]:.2f}")
    print(f"Final Portfolio Value: {results['portfolio_value'].iloc[-1]:.2f}")
    print(f"Total Return: {(results['portfolio_value'].iloc[-1] / results['portfolio_value'].iloc[0] - 1):.2%}")
    
    # Evaluate performance
    metrics = backtest_engine.evaluate_performance(results)
    print("\nPerformance Metrics:")
    for key, value in metrics.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {value}")
    
    # Create performance tearsheet
    tearsheet = backtest_engine.create_performance_tearsheet(results)
    plt.show()
    
    # Run Monte Carlo simulation
    mc_results = backtest_engine.run_monte_carlo_simulation(
        strategy=equal_weight_strategy,
        num_simulations=100,  # Reduced for example
        simulation_params={
            "return_model": "bootstrap",
            "rebalance_frequency": "month"
        }
    )
    
    # Print Monte Carlo statistics
    print("\nMonte Carlo Simulation Results:")
    for key, value in mc_results["statistics"].items():
        if isinstance(value, dict):
            print(f"{key}:")
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {value}")