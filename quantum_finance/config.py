import os
import yaml
from pathlib import Path

def load_config(config_path=None):
    """
    Load configuration from YAML file.
    
    Parameters:
        config_path (str, optional): Path to config file. If None, uses default location.
        
    Returns:
        dict: Configuration dictionary
    """
    if config_path is None:
        # Try default locations
        possible_paths = [
            "./config.yaml",
            "./config.yml",
            os.path.expanduser("~/.quantum_finance/config.yaml"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                config_path = path
                break
    
    if config_path is None or not os.path.exists(config_path):
        # Return default configuration
        return get_default_config()
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables if available
    if 'api' in config:
        for service, service_config in config['api'].items():
            for key in service_config:
                env_var = f"{service.upper()}_{key.upper()}"
                if env_var in os.environ:
                    config['api'][service][key] = os.environ[env_var]
    
    return config

def get_default_config():
    """
    Return default configuration.
    
    Returns:
        dict: Default configuration dictionary
    """
    return {
        "project": {
            "name": "quantum_finance",
            "version": "0.1.0",
            "log_level": "INFO",
            "random_seed": 42,
            "output_dir": "./output",
        },
        "api": {
            "ibm_quantum": {
                "token": "",
                "hub": "ibm-q",
                "group": "open",
                "project": "main",
            },
            "dwave": {
                "token": "",
                "solver": "Advantage_system4.1",
            },
        },
        "data": {
            "cache_dir": "./data/cache",
            "default_tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"],
            "default_start_date": "2018-01-01",
            "default_end_date": "2023-01-01",
            "default_interval": "1d",
        },
    }

def save_config(config, config_path="./config.yaml"):
    """
    Save configuration to YAML file.
    
    Parameters:
        config (dict): Configuration dictionary
        config_path (str): Path to save config file
        
    Returns:
        bool: Success status
    """
    # Ensure directory exists
    config_dir = os.path.dirname(config_path)
    if config_dir and not os.path.exists(config_dir):
        os.makedirs(config_dir)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    return True