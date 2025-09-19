import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Union, Optional, Any
import logging
import json
from datetime import datetime
import io
from pathlib import Path

# Set up logging
logger = logging.getLogger(__name__)

class ReportGenerator:
    """
    Create analysis reports.
    
    This class provides methods to generate various types of analysis reports,
    including summary reports, comparative analysis, and specialized reports
    for quantum vs. classical optimization comparisons.
    """
    
    def __init__(self, output_dir: str = "./reports"):
        """
        Initialize report generator.
        
        Args:
            output_dir (str): Directory for saving reports
        """
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Set up supported formats
        self.supported_formats = ["pdf", "html", "png", "csv", "json", "md"]
        
        logger.info(f"Initialized ReportGenerator with output directory {output_dir}")
    
    def create_summary_report(self, 
                            results: Dict, 
                            title: str, 
                            format: str = "pdf") -> str:
        """
        Create summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            format (str): Output format (pdf, html, etc.)
            
        Returns:
            str: Path to the generated report
        """
        logger.info(f"Creating summary report '{title}' in {format} format")
        
        # Validate format
        if format.lower() not in self.supported_formats:
            logger.warning(f"Unsupported format: {format}. Defaulting to pdf.")
            format = "pdf"
        
        # Create timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = title.replace(" ", "_").replace("/", "_").lower()
        filename = f"{safe_title}_summary_{timestamp}.{format.lower()}"
        output_path = os.path.join(self.output_dir, filename)
        
        try:
            # Create summary based on format
            if format.lower() == "pdf":
                self._create_pdf_summary(results, title, output_path)
            elif format.lower() == "html":
                self._create_html_summary(results, title, output_path)
            elif format.lower() == "png":
                self._create_png_summary(results, title, output_path)
            elif format.lower() == "csv":
                self._create_csv_summary(results, title, output_path)
            elif format.lower() == "json":
                self._create_json_summary(results, title, output_path)
            elif format.lower() == "md":
                self._create_markdown_summary(results, title, output_path)
            else:
                logger.warning(f"Format {format} handling not implemented. Defaulting to json.")
                self._create_json_summary(results, title, output_path)
                
            logger.info(f"Summary report created at {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating summary report: {e}")
            # Fallback to simple JSON output
            try:
                fallback_path = os.path.join(self.output_dir, f"{safe_title}_summary_{timestamp}_fallback.json")
                with open(fallback_path, 'w') as f:
                    json.dump(self._convert_to_serializable(results), f, indent=2)
                logger.info(f"Fallback summary report created at {fallback_path}")
                return fallback_path
            except Exception as e2:
                logger.error(f"Error creating fallback report: {e2}")
                return ""
    
    def create_comparison_report(self, 
                              results_dict: Dict[str, Dict], 
                              title: str, 
                              format: str = "pdf") -> str:
        """
        Create comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            format (str): Output format (pdf, html, etc.)
            
        Returns:
            str: Path to the generated report
        """
        logger.info(f"Creating comparison report '{title}' in {format} format with {len(results_dict)} strategies")
        
        # Validate format
        if format.lower() not in self.supported_formats:
            logger.warning(f"Unsupported format: {format}. Defaulting to pdf.")
            format = "pdf"
        
        # Create timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = title.replace(" ", "_").replace("/", "_").lower()
        filename = f"{safe_title}_comparison_{timestamp}.{format.lower()}"
        output_path = os.path.join(self.output_dir, filename)
        
        try:
            # Create comparison report based on format
            if format.lower() == "pdf":
                self._create_pdf_comparison(results_dict, title, output_path)
            elif format.lower() == "html":
                self._create_html_comparison(results_dict, title, output_path)
            elif format.lower() == "png":
                self._create_png_comparison(results_dict, title, output_path)
            elif format.lower() == "csv":
                self._create_csv_comparison(results_dict, title, output_path)
            elif format.lower() == "json":
                self._create_json_comparison(results_dict, title, output_path)
            elif format.lower() == "md":
                self._create_markdown_comparison(results_dict, title, output_path)
            else:
                logger.warning(f"Format {format} handling not implemented. Defaulting to json.")
                self._create_json_comparison(results_dict, title, output_path)
                
            logger.info(f"Comparison report created at {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating comparison report: {e}")
            # Fallback to simple JSON output
            try:
                fallback_path = os.path.join(self.output_dir, f"{safe_title}_comparison_{timestamp}_fallback.json")
                with open(fallback_path, 'w') as f:
                    json.dump(self._convert_to_serializable(results_dict), f, indent=2)
                logger.info(f"Fallback comparison report created at {fallback_path}")
                return fallback_path
            except Exception as e2:
                logger.error(f"Error creating fallback report: {e2}")
                return ""
    
    def create_quantum_vs_classical_report(self, 
                                        quantum_results: Dict, 
                                        classical_results: Dict, 
                                        title: str, 
                                        format: str = "pdf") -> str:
        """
        Create quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            format (str): Output format (pdf, html, etc.)
            
        Returns:
            str: Path to the generated report
        """
        logger.info(f"Creating quantum vs classical report '{title}' in {format} format")
        
        # Validate format
        if format.lower() not in self.supported_formats:
            logger.warning(f"Unsupported format: {format}. Defaulting to pdf.")
            format = "pdf"
        
        # Create timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = title.replace(" ", "_").replace("/", "_").lower()
        filename = f"{safe_title}_quantum_vs_classical_{timestamp}.{format.lower()}"
        output_path = os.path.join(self.output_dir, filename)
        
        try:
            # Create comparison report based on format
            if format.lower() == "pdf":
                self._create_pdf_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            elif format.lower() == "html":
                self._create_html_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            elif format.lower() == "png":
                self._create_png_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            elif format.lower() == "csv":
                self._create_csv_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            elif format.lower() == "json":
                self._create_json_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            elif format.lower() == "md":
                self._create_markdown_quantum_vs_classical(quantum_results, classical_results, title, output_path)
            else:
                logger.warning(f"Format {format} handling not implemented. Defaulting to json.")
                self._create_json_quantum_vs_classical(quantum_results, classical_results, title, output_path)
                
            logger.info(f"Quantum vs classical report created at {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating quantum vs classical report: {e}")
            # Fallback to simple JSON output
            try:
                fallback_path = os.path.join(self.output_dir, f"{safe_title}_quantum_vs_classical_{timestamp}_fallback.json")
                results_dict = {
                    "quantum": quantum_results,
                    "classical": classical_results
                }
                with open(fallback_path, 'w') as f:
                    json.dump(self._convert_to_serializable(results_dict), f, indent=2)
                logger.info(f"Fallback quantum vs classical report created at {fallback_path}")
                return fallback_path
            except Exception as e2:
                logger.error(f"Error creating fallback report: {e2}")
                return ""
    
    def _create_pdf_summary(self, results: Dict, title: str, output_path: str):
        """
        Create PDF summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Check if we can import required packages
            import matplotlib.backends.backend_pdf
            
            # Create figure for the report
            fig = plt.figure(figsize=(11, 8.5))  # US Letter size
            fig.suptitle(title, fontsize=16, y=0.98)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            fig.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            # Add portfolio metrics if available
            if 'portfolio_value' in results:
                self._add_portfolio_summary(fig, results)
            elif 'metrics' in results:
                self._add_metrics_summary(fig, results)
            elif 'performance_metrics' in results:
                self._add_metrics_summary(fig, results['performance_metrics'])
            else:
                self._add_generic_summary(fig, results)
            
            # Save the figure to PDF
            with matplotlib.backends.backend_pdf.PdfPages(output_path) as pdf:
                pdf.savefig(fig)
                plt.close(fig)
                
        except ImportError:
            logger.warning("Required packages for PDF generation not available. Using PNG instead.")
            # Fall back to PNG
            png_path = output_path.replace('.pdf', '.png')
            self._create_png_summary(results, title, png_path)
            
            # Create a simple note that we used PNG instead
            with open(output_path, 'w') as f:
                f.write(f"PDF generation not available. Please see {os.path.basename(png_path)} instead.")
    
    def _create_html_summary(self, results: Dict, title: str, output_path: str):
        """
        Create HTML summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Create HTML content
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #333366; }}
        .metric {{ margin-bottom: 5px; }}
        .metric-name {{ font-weight: bold; }}
        .section {{ margin-bottom: 20px; }}
        .timestamp {{ color: #999; font-size: 0.8em; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .chart {{ margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="section">
"""
            
            # Add appropriate content based on results type
            if 'portfolio_value' in results:
                html_content += self._generate_portfolio_html(results)
            elif 'metrics' in results:
                html_content += self._generate_metrics_html(results)
            elif 'performance_metrics' in results:
                html_content += self._generate_metrics_html(results['performance_metrics'])
            else:
                html_content += self._generate_generic_html(results)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            html_content += f"""    </div>
    <div class="timestamp">Generated: {timestamp}</div>
</body>
</html>
"""
            
            # Save HTML content to file
            with open(output_path, 'w') as f:
                f.write(html_content)
                
        except Exception as e:
            logger.error(f"Error creating HTML summary: {e}")
            raise
    
    def _create_png_summary(self, results: Dict, title: str, output_path: str):
        """
        Create PNG summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Create figure for the report
            fig = plt.figure(figsize=(11, 8.5))  # US Letter size
            fig.suptitle(title, fontsize=16, y=0.98)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            fig.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            # Add portfolio metrics if available
            if 'portfolio_value' in results:
                self._add_portfolio_summary(fig, results)
            elif 'metrics' in results:
                self._add_metrics_summary(fig, results)
            elif 'performance_metrics' in results:
                self._add_metrics_summary(fig, results['performance_metrics'])
            else:
                self._add_generic_summary(fig, results)
            
            # Save the figure to PNG
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
                
        except Exception as e:
            logger.error(f"Error creating PNG summary: {e}")
            raise
    
    def _create_csv_summary(self, results: Dict, title: str, output_path: str):
        """
        Create CSV summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Convert results to DataFrame
            if isinstance(results, dict):
                # Try to convert nested dict to flat dict
                flat_dict = self._flatten_dict(results)
                
                # Create DataFrame
                df = pd.DataFrame(list(flat_dict.items()), columns=['Metric', 'Value'])
            elif isinstance(results, pd.DataFrame):
                # Already a DataFrame
                df = results
            else:
                # Try to convert to DataFrame
                df = pd.DataFrame(results)
            
            # Save to CSV
            df.to_csv(output_path, index=False)
            
        except Exception as e:
            logger.error(f"Error creating CSV summary: {e}")
            raise
    
    def _create_json_summary(self, results: Dict, title: str, output_path: str):
        """
        Create JSON summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Convert results to serializable format
            serializable_results = self._convert_to_serializable(results)
            
            # Add metadata
            output_data = {
                "title": title,
                "timestamp": datetime.now().isoformat(),
                "data": serializable_results
            }
            
            # Save to JSON
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error creating JSON summary: {e}")
            raise
    
    def _create_markdown_summary(self, results: Dict, title: str, output_path: str):
        """
        Create Markdown summary report.
        
        Args:
            results (Dict): Results data
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Start with title and timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            md_content = f"# {title}\n\n"
            md_content += f"*Generated: {timestamp}*\n\n"
            
            # Add appropriate content based on results type
            if 'portfolio_value' in results:
                md_content += self._generate_portfolio_markdown(results)
            elif 'metrics' in results:
                md_content += self._generate_metrics_markdown(results)
            elif 'performance_metrics' in results:
                md_content += self._generate_metrics_markdown(results['performance_metrics'])
            else:
                md_content += self._generate_generic_markdown(results)
            
            # Save markdown content to file
            with open(output_path, 'w') as f:
                f.write(md_content)
                
        except Exception as e:
            logger.error(f"Error creating Markdown summary: {e}")
            raise
    
    def _create_pdf_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create PDF comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Check if we can import required packages
            import matplotlib.backends.backend_pdf
            
            # Create PDF with multiple pages
            with matplotlib.backends.backend_pdf.PdfPages(output_path) as pdf:
                # Summary page
                fig_summary = plt.figure(figsize=(11, 8.5))  # US Letter size
                fig_summary.suptitle(f"{title} - Summary Comparison", fontsize=16, y=0.98)
                
                # Add timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                fig_summary.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                
                # Add comparison summary
                self._add_comparison_summary(fig_summary, results_dict)
                
                # Save summary page
                pdf.savefig(fig_summary)
                plt.close(fig_summary)
                
                # Detailed pages for each strategy
                for strategy_name, strategy_results in results_dict.items():
                    fig_detail = plt.figure(figsize=(11, 8.5))
                    fig_detail.suptitle(f"{title} - {strategy_name} Details", fontsize=16, y=0.98)
                    fig_detail.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                    
                    # Add strategy details
                    if 'portfolio_value' in strategy_results:
                        self._add_portfolio_summary(fig_detail, strategy_results)
                    elif 'metrics' in strategy_results:
                        self._add_metrics_summary(fig_detail, strategy_results)
                    elif 'performance_metrics' in strategy_results:
                        self._add_metrics_summary(fig_detail, strategy_results['performance_metrics'])
                    else:
                        self._add_generic_summary(fig_detail, strategy_results)
                    
                    # Save detail page
                    pdf.savefig(fig_detail)
                    plt.close(fig_detail)
                
        except ImportError:
            logger.warning("Required packages for PDF generation not available. Using PNG instead.")
            # Fall back to PNG
            png_path = output_path.replace('.pdf', '.png')
            self._create_png_comparison(results_dict, title, png_path)
            
            # Create a simple note that we used PNG instead
            with open(output_path, 'w') as f:
                f.write(f"PDF generation not available. Please see {os.path.basename(png_path)} instead.")
    
    def _create_html_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create HTML comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Start HTML content
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1, h2 {{ color: #333366; }}
        .metric {{ margin-bottom: 5px; }}
        .metric-name {{ font-weight: bold; }}
        .section {{ margin-bottom: 30px; }}
        .timestamp {{ color: #999; font-size: 0.8em; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .highlight {{ background-color: #e6f7ff; }}
        .chart {{ margin: 20px 0; }}
        .nav {{ position: fixed; top: 0; left: 0; background: white; width: 100%; border-bottom: 1px solid #ddd; padding: 10px; }}
        .content {{ margin-top: 50px; }}
        .strategy-section {{ margin-top: 30px; border-top: 1px solid #ddd; padding-top: 20px; }}
    </style>
</head>
<body>
    <div class="nav">
        <a href="#summary">Summary</a> | 
"""

            # Add navigation links for each strategy
            for strategy_name in results_dict.keys():
                safe_id = strategy_name.replace(" ", "_").lower()
                html_content += f'<a href="#{safe_id}">{strategy_name}</a> | '

            html_content = html_content.rstrip(" | ")
            html_content += """
    </div>
    <div class="content">
        <h1>{title}</h1>
        <div id="summary" class="section">
            <h2>Comparison Summary</h2>
"""
            
            # Add comparison summary
            html_content += self._generate_comparison_html(results_dict)
            
            # Add sections for each strategy
            for strategy_name, strategy_results in results_dict.items():
                safe_id = strategy_name.replace(" ", "_").lower()
                html_content += f"""
        <div id="{safe_id}" class="strategy-section">
            <h2>{strategy_name} Details</h2>
"""
                
                # Add strategy details
                if 'portfolio_value' in strategy_results:
                    html_content += self._generate_portfolio_html(strategy_results)
                elif 'metrics' in strategy_results:
                    html_content += self._generate_metrics_html(strategy_results)
                elif 'performance_metrics' in strategy_results:
                    html_content += self._generate_metrics_html(strategy_results['performance_metrics'])
                else:
                    html_content += self._generate_generic_html(strategy_results)
                
                html_content += """
        </div>
"""
            
            # Finish HTML content
            html_content += f"""
        <div class="timestamp">Generated: {timestamp}</div>
    </div>
</body>
</html>
"""
            
            # Save HTML content to file
            with open(output_path, 'w') as f:
                f.write(html_content)
                
        except Exception as e:
            logger.error(f"Error creating HTML comparison: {e}")
            raise
    
    def _create_png_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create PNG comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Create figure for the report
            fig = plt.figure(figsize=(15, 10))  # Larger size for comparison
            fig.suptitle(title, fontsize=16, y=0.98)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            fig.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            # Add comparison summary
            self._add_comparison_summary(fig, results_dict)
            
            # Save the figure to PNG
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Create additional PNGs for each strategy
            output_dir = os.path.dirname(output_path)
            base_name = os.path.splitext(os.path.basename(output_path))[0]
            
            for strategy_name, strategy_results in results_dict.items():
                safe_name = strategy_name.replace(" ", "_").lower()
                strategy_path = os.path.join(output_dir, f"{base_name}_{safe_name}.png")
                
                # Create figure for the strategy
                fig = plt.figure(figsize=(11, 8.5))
                fig.suptitle(f"{title} - {strategy_name} Details", fontsize=16, y=0.98)
                fig.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                
                # Add strategy details
                if 'portfolio_value' in strategy_results:
                    self._add_portfolio_summary(fig, strategy_results)
                elif 'metrics' in strategy_results:
                    self._add_metrics_summary(fig, strategy_results)
                elif 'performance_metrics' in strategy_results:
                    self._add_metrics_summary(fig, strategy_results['performance_metrics'])
                else:
                    self._add_generic_summary(fig, strategy_results)
                
                # Save the figure to PNG
                plt.savefig(strategy_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
        except Exception as e:
            logger.error(f"Error creating PNG comparison: {e}")
            raise
    
    def _create_csv_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create CSV comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Prepare data for comparison
            comparison_data = {}
            
            # Extract metrics from each strategy
            for strategy_name, strategy_results in results_dict.items():
                # Get metrics based on results type
                if 'metrics' in strategy_results:
                    metrics = strategy_results['metrics']
                elif 'performance_metrics' in strategy_results:
                    metrics = strategy_results['performance_metrics']
                else:
                    # Try to flatten the strategy results
                    metrics = self._flatten_dict(strategy_results)
                
                # Add to comparison data
                for metric_name, metric_value in metrics.items():
                    if metric_name not in comparison_data:
                        comparison_data[metric_name] = {}
                    
                    comparison_data[metric_name][strategy_name] = metric_value
            
            # Convert to DataFrame
            comparison_df = pd.DataFrame(comparison_data).T
            
            # Save to CSV
            comparison_df.to_csv(output_path)
            
        except Exception as e:
            logger.error(f"Error creating CSV comparison: {e}")
            raise
    
    def _create_json_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create JSON comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Convert results to serializable format
            serializable_results = self._convert_to_serializable(results_dict)
            
            # Add metadata
            output_data = {
                "title": title,
                "timestamp": datetime.now().isoformat(),
                "data": serializable_results
            }
            
            # Save to JSON
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error creating JSON comparison: {e}")
            raise
    
    def _create_markdown_comparison(self, results_dict: Dict[str, Dict], title: str, output_path: str):
        """
        Create Markdown comparison report.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Start with title and timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            md_content = f"# {title}\n\n"
            md_content += f"*Generated: {timestamp}*\n\n"
            
            # Add table of contents
            md_content += "## Table of Contents\n\n"
            md_content += "- [Comparison Summary](#comparison-summary)\n"
            
            for strategy_name in results_dict.keys():
                safe_id = strategy_name.lower().replace(' ', '-')
                md_content += f"- [{strategy_name} Details](#{safe_id}-details)\n"
            
            md_content += "\n"
            
            # Add comparison summary
            md_content += "## Comparison Summary\n\n"
            md_content += self._generate_comparison_markdown(results_dict)
            md_content += "\n"
            
            # Add sections for each strategy
            for strategy_name, strategy_results in results_dict.items():
                safe_id = strategy_name.lower().replace(' ', '-')
                md_content += f"## {strategy_name} Details\n\n"
                
                # Add strategy details
                if 'portfolio_value' in strategy_results:
                    md_content += self._generate_portfolio_markdown(strategy_results)
                elif 'metrics' in strategy_results:
                    md_content += self._generate_metrics_markdown(strategy_results)
                elif 'performance_metrics' in strategy_results:
                    md_content += self._generate_metrics_markdown(strategy_results['performance_metrics'])
                else:
                    md_content += self._generate_generic_markdown(strategy_results)
                
                md_content += "\n"
            
            # Save markdown content to file
            with open(output_path, 'w') as f:
                f.write(md_content)
                
        except Exception as e:
            logger.error(f"Error creating Markdown comparison: {e}")
            raise
    
    def _create_pdf_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create PDF quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Check if we can import required packages
            import matplotlib.backends.backend_pdf
            
            # Create PDF with multiple pages
            with matplotlib.backends.backend_pdf.PdfPages(output_path) as pdf:
                # Summary page
                fig_summary = plt.figure(figsize=(11, 8.5))  # US Letter size
                fig_summary.suptitle(f"{title} - Quantum vs Classical Comparison", fontsize=16, y=0.98)
                
                # Add timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                fig_summary.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                
                # Add comparison summary
                results_dict = {"Quantum": quantum_results, "Classical": classical_results}
                self._add_quantum_vs_classical_summary(fig_summary, quantum_results, classical_results)
                
                # Save summary page
                pdf.savefig(fig_summary)
                plt.close(fig_summary)
                
                # Detailed pages
                # Quantum details page
                fig_quantum = plt.figure(figsize=(11, 8.5))
                fig_quantum.suptitle(f"{title} - Quantum Optimization Details", fontsize=16, y=0.98)
                fig_quantum.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                
                # Add quantum details
                if 'portfolio_value' in quantum_results:
                    self._add_portfolio_summary(fig_quantum, quantum_results)
                elif 'metrics' in quantum_results:
                    self._add_metrics_summary(fig_quantum, quantum_results)
                elif 'performance_metrics' in quantum_results:
                    self._add_metrics_summary(fig_quantum, quantum_results['performance_metrics'])
                else:
                    self._add_generic_summary(fig_quantum, quantum_results)
                
                # Save quantum details page
                pdf.savefig(fig_quantum)
                plt.close(fig_quantum)
                
                # Classical details page
                fig_classical = plt.figure(figsize=(11, 8.5))
                fig_classical.suptitle(f"{title} - Classical Optimization Details", fontsize=16, y=0.98)
                fig_classical.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
                
                # Add classical details
                if 'portfolio_value' in classical_results:
                    self._add_portfolio_summary(fig_classical, classical_results)
                elif 'metrics' in classical_results:
                    self._add_metrics_summary(fig_classical, classical_results)
                elif 'performance_metrics' in classical_results:
                    self._add_metrics_summary(fig_classical, classical_results['performance_metrics'])
                else:
                    self._add_generic_summary(fig_classical, classical_results)
                
                # Save classical details page
                pdf.savefig(fig_classical)
                plt.close(fig_classical)
                
        except ImportError:
            logger.warning("Required packages for PDF generation not available. Using PNG instead.")
            # Fall back to PNG
            png_path = output_path.replace('.pdf', '.png')
            self._create_png_quantum_vs_classical(quantum_results, classical_results, title, png_path)
            
            # Create a simple note that we used PNG instead
            with open(output_path, 'w') as f:
                f.write(f"PDF generation not available. Please see {os.path.basename(png_path)} instead.")
    
    def _create_html_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create HTML quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Start HTML content
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1, h2 {{ color: #333366; }}
        .metric {{ margin-bottom: 5px; }}
        .metric-name {{ font-weight: bold; }}
        .section {{ margin-bottom: 30px; }}
        .timestamp {{ color: #999; font-size: 0.8em; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        .quantum {{ background-color: #e6f7ff; }}
        .classical {{ background-color: #fff0e6; }}
        .better {{ font-weight: bold; color: #007700; }}
        .chart {{ margin: 20px 0; }}
        .nav {{ position: fixed; top: 0; left: 0; background: white; width: 100%; border-bottom: 1px solid #ddd; padding: 10px; }}
        .content {{ margin-top: 50px; }}
        .comparison-section {{ margin-top: 30px; border-top: 1px solid #ddd; padding-top: 20px; }}
    </style>
</head>
<body>
    <div class="nav">
        <a href="#summary">Summary</a> | 
        <a href="#quantum">Quantum Details</a> | 
        <a href="#classical">Classical Details</a>
    </div>
    <div class="content">
        <h1>{title}</h1>
        <div id="summary" class="section">
            <h2>Quantum vs Classical Comparison</h2>
"""
            
            # Add comparison summary
            html_content += self._generate_quantum_vs_classical_html(quantum_results, classical_results)
            
            # Add sections for quantum and classical
            html_content += """
        <div id="quantum" class="comparison-section">
            <h2>Quantum Optimization Details</h2>
"""
            
            # Add quantum details
            if 'portfolio_value' in quantum_results:
                html_content += self._generate_portfolio_html(quantum_results)
            elif 'metrics' in quantum_results:
                html_content += self._generate_metrics_html(quantum_results)
            elif 'performance_metrics' in quantum_results:
                html_content += self._generate_metrics_html(quantum_results['performance_metrics'])
            else:
                html_content += self._generate_generic_html(quantum_results)
            
            html_content += """
        </div>
        <div id="classical" class="comparison-section">
            <h2>Classical Optimization Details</h2>
"""
            
            # Add classical details
            if 'portfolio_value' in classical_results:
                html_content += self._generate_portfolio_html(classical_results)
            elif 'metrics' in classical_results:
                html_content += self._generate_metrics_html(classical_results)
            elif 'performance_metrics' in classical_results:
                html_content += self._generate_metrics_html(classical_results['performance_metrics'])
            else:
                html_content += self._generate_generic_html(classical_results)
            
            # Finish HTML content
            html_content += f"""
        </div>
        <div class="timestamp">Generated: {timestamp}</div>
    </div>
</body>
</html>
"""
            
            # Save HTML content to file
            with open(output_path, 'w') as f:
                f.write(html_content)
                
        except Exception as e:
            logger.error(f"Error creating HTML quantum vs classical comparison: {e}")
            raise
    
    def _create_png_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create PNG quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Create figure for the report
            fig = plt.figure(figsize=(16, 10))  # Larger size for comparison
            fig.suptitle(title, fontsize=16, y=0.98)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            fig.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            # Add comparison summary
            self._add_quantum_vs_classical_summary(fig, quantum_results, classical_results)
            
            # Save the figure to PNG
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Create additional PNGs for quantum and classical
            output_dir = os.path.dirname(output_path)
            base_name = os.path.splitext(os.path.basename(output_path))[0]
            
            # Quantum details
            quantum_path = os.path.join(output_dir, f"{base_name}_quantum.png")
            fig_quantum = plt.figure(figsize=(11, 8.5))
            fig_quantum.suptitle(f"{title} - Quantum Optimization Details", fontsize=16, y=0.98)
            fig_quantum.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            if 'portfolio_value' in quantum_results:
                self._add_portfolio_summary(fig_quantum, quantum_results)
            elif 'metrics' in quantum_results:
                self._add_metrics_summary(fig_quantum, quantum_results)
            elif 'performance_metrics' in quantum_results:
                self._add_metrics_summary(fig_quantum, quantum_results['performance_metrics'])
            else:
                self._add_generic_summary(fig_quantum, quantum_results)
            
            plt.savefig(quantum_path, dpi=150, bbox_inches='tight')
            plt.close(fig_quantum)
            
            # Classical details
            classical_path = os.path.join(output_dir, f"{base_name}_classical.png")
            fig_classical = plt.figure(figsize=(11, 8.5))
            fig_classical.suptitle(f"{title} - Classical Optimization Details", fontsize=16, y=0.98)
            fig_classical.text(0.95, 0.01, f"Generated: {timestamp}", ha='right', fontsize=8)
            
            if 'portfolio_value' in classical_results:
                self._add_portfolio_summary(fig_classical, classical_results)
            elif 'metrics' in classical_results:
                self._add_metrics_summary(fig_classical, classical_results)
            elif 'performance_metrics' in classical_results:
                self._add_metrics_summary(fig_classical, classical_results['performance_metrics'])
            else:
                self._add_generic_summary(fig_classical, classical_results)
            
            plt.savefig(classical_path, dpi=150, bbox_inches='tight')
            plt.close(fig_classical)
                
        except Exception as e:
            logger.error(f"Error creating PNG quantum vs classical comparison: {e}")
            raise
    
    def _create_csv_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create CSV quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Prepare data for comparison
            comparison_data = {'Metric': [], 'Quantum': [], 'Classical': [], 'Difference': [], 'Better': []}
            
            # Extract metrics from results
            quantum_metrics = self._extract_metrics(quantum_results)
            classical_metrics = self._extract_metrics(classical_results)
            
            # Combine metrics
            all_metrics = set(list(quantum_metrics.keys()) + list(classical_metrics.keys()))
            
            for metric in all_metrics:
                quantum_value = quantum_metrics.get(metric, None)
                classical_value = classical_metrics.get(metric, None)
                
                # Skip if both are None
                if quantum_value is None and classical_value is None:
                    continue
                
                # Calculate difference if both are numeric
                difference = None
                better = None
                
                if quantum_value is not None and classical_value is not None:
                    if isinstance(quantum_value, (int, float)) and isinstance(classical_value, (int, float)):
                        difference = quantum_value - classical_value
                        
                        # Determine which is better (higher is better for returns, lower is better for risk)
                        if 'risk' in metric.lower() or 'drawdown' in metric.lower() or 'volatility' in metric.lower():
                            better = 'Quantum' if difference < 0 else 'Classical' if difference > 0 else 'Equal'
                        else:
                            better = 'Quantum' if difference > 0 else 'Classical' if difference < 0 else 'Equal'
                
                # Add to comparison data
                comparison_data['Metric'].append(metric)
                comparison_data['Quantum'].append(quantum_value)
                comparison_data['Classical'].append(classical_value)
                comparison_data['Difference'].append(difference)
                comparison_data['Better'].append(better)
            
            # Convert to DataFrame
            comparison_df = pd.DataFrame(comparison_data)
            
            # Save to CSV
            comparison_df.to_csv(output_path, index=False)
            
        except Exception as e:
            logger.error(f"Error creating CSV quantum vs classical comparison: {e}")
            raise
    
    def _create_json_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create JSON quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Convert results to serializable format
            serializable_quantum = self._convert_to_serializable(quantum_results)
            serializable_classical = self._convert_to_serializable(classical_results)
            
            # Extract metrics for comparison
            quantum_metrics = self._extract_metrics(quantum_results)
            classical_metrics = self._extract_metrics(classical_results)
            
            # Create comparison data
            comparison = self._create_comparison_data(quantum_metrics, classical_metrics)
            
            # Add metadata
            output_data = {
                "title": title,
                "timestamp": datetime.now().isoformat(),
                "quantum": serializable_quantum,
                "classical": serializable_classical,
                "comparison": comparison
            }
            
            # Save to JSON
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error creating JSON quantum vs classical comparison: {e}")
            raise
    
    def _create_markdown_quantum_vs_classical(self, quantum_results: Dict, classical_results: Dict, title: str, output_path: str):
        """
        Create Markdown quantum vs classical comparison report.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            title (str): Report title
            output_path (str): Output file path
        """
        try:
            # Start with title and timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            md_content = f"# {title}\n\n"
            md_content += f"*Generated: {timestamp}*\n\n"
            
            # Add table of contents
            md_content += "## Table of Contents\n\n"
            md_content += "- [Quantum vs Classical Comparison](#quantum-vs-classical-comparison)\n"
            md_content += "- [Quantum Optimization Details](#quantum-optimization-details)\n"
            md_content += "- [Classical Optimization Details](#classical-optimization-details)\n\n"
            
            # Add comparison section
            md_content += "## Quantum vs Classical Comparison\n\n"
            md_content += self._generate_quantum_vs_classical_markdown(quantum_results, classical_results)
            md_content += "\n"
            
            # Add quantum details
            md_content += "## Quantum Optimization Details\n\n"
            
            if 'portfolio_value' in quantum_results:
                md_content += self._generate_portfolio_markdown(quantum_results)
            elif 'metrics' in quantum_results:
                md_content += self._generate_metrics_markdown(quantum_results)
            elif 'performance_metrics' in quantum_results:
                md_content += self._generate_metrics_markdown(quantum_results['performance_metrics'])
            else:
                md_content += self._generate_generic_markdown(quantum_results)
            
            md_content += "\n"
            
            # Add classical details
            md_content += "## Classical Optimization Details\n\n"
            
            if 'portfolio_value' in classical_results:
                md_content += self._generate_portfolio_markdown(classical_results)
            elif 'metrics' in classical_results:
                md_content += self._generate_metrics_markdown(classical_results)
            elif 'performance_metrics' in classical_results:
                md_content += self._generate_metrics_markdown(classical_results['performance_metrics'])
            else:
                md_content += self._generate_generic_markdown(classical_results)
            
            # Save markdown content to file
            with open(output_path, 'w') as f:
                f.write(md_content)
                
        except Exception as e:
            logger.error(f"Error creating Markdown quantum vs classical comparison: {e}")
            raise
    
    def _add_portfolio_summary(self, fig: plt.Figure, results: Dict):
        """
        Add portfolio summary to figure.
        
        Args:
            fig (plt.Figure): Matplotlib figure
            results (Dict): Portfolio results
        """
        # Extract portfolio values
        portfolio_values = results.get('portfolio_value', None)
        
        if portfolio_values is None or not isinstance(portfolio_values, (pd.Series, np.ndarray, list)):
            logger.warning("Portfolio values not found or invalid. Adding generic summary instead.")
            self._add_generic_summary(fig, results)
            return
        
        # Convert to Series if necessary
        if not isinstance(portfolio_values, pd.Series):
            if isinstance(results.get('index'), (pd.DatetimeIndex, list)):
                portfolio_values = pd.Series(portfolio_values, index=results.get('index'))
            else:
                portfolio_values = pd.Series(portfolio_values)
        
        # Calculate returns if not provided
        if 'returns' not in results:
            returns = portfolio_values.pct_change().fillna(0)
        else:
            returns = results['returns']
            if not isinstance(returns, pd.Series):
                if isinstance(results.get('index'), (pd.DatetimeIndex, list)):
                    returns = pd.Series(returns, index=results.get('index'))
                else:
                    returns = pd.Series(returns)
        
        # Create grid for plots
        grid = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Portfolio value over time
        ax1 = fig.add_subplot(grid[0, 0])
        ax1.plot(portfolio_values.index, portfolio_values, 'b-')
        ax1.set_title('Portfolio Value')
        ax1.set_xlabel('Date' if isinstance(portfolio_values.index, pd.DatetimeIndex) else 'Time')
        ax1.set_ylabel('Value')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative returns
        ax2 = fig.add_subplot(grid[0, 1])
        cumulative_returns = (1 + returns).cumprod() - 1
        ax2.plot(cumulative_returns.index, cumulative_returns, 'g-')
        ax2.set_title('Cumulative Returns')
        ax2.set_xlabel('Date' if isinstance(cumulative_returns.index, pd.DatetimeIndex) else 'Time')
        ax2.set_ylabel('Return')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Return distribution
        ax3 = fig.add_subplot(grid[1, 0])
        ax3.hist(returns, bins=30, alpha=0.7, color='blue')
        ax3.axvline(0, color='r', linestyle='--', alpha=0.5)
        ax3.set_title('Return Distribution')
        ax3.set_xlabel('Return')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Drawdowns
        ax4 = fig.add_subplot(grid[1, 1])
        
        # Calculate drawdowns
        peak = portfolio_values.cummax()
        drawdown = (portfolio_values / peak) - 1
        
        ax4.fill_between(drawdown.index, 0, drawdown, color='r', alpha=0.3)
        ax4.set_title('Drawdowns')
        ax4.set_xlabel('Date' if isinstance(drawdown.index, pd.DatetimeIndex) else 'Time')
        ax4.set_ylabel('Drawdown')
        ax4.grid(True, alpha=0.3)
        
        # Calculate and add performance metrics as text
        performance_metrics = {}
        
        # Return metrics
        performance_metrics['Total Return'] = f"{(portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1):.2%}"
        
        # Risk metrics
        performance_metrics['Volatility'] = f"{returns.std() * np.sqrt(252):.2%}"
        performance_metrics['Max Drawdown'] = f"{drawdown.min():.2%}"
        
        # Risk-adjusted metrics
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)
        performance_metrics['Sharpe Ratio'] = f"{sharpe_ratio:.2f}"
        
        # Add metrics to figure
        metrics_text = "\n".join([f"{k}: {v}" for k, v in performance_metrics.items()])
        fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10, bbox=dict(facecolor='white', alpha=0.8))
    
    def _add_metrics_summary(self, fig: plt.Figure, metrics: Dict):
        """
        Add metrics summary to figure.
        
        Args:
            fig (plt.Figure): Matplotlib figure
            metrics (Dict): Performance metrics
        """
        # Create grid for table and plots
        grid = fig.add_gridspec(2, 1, height_ratios=[1, 2], hspace=0.3)
        
        # Create table of metrics
        ax_table = fig.add_subplot(grid[0])
        ax_table.axis('tight')
        ax_table.axis('off')
        
        # Categorize metrics
        return_metrics = {}
        risk_metrics = {}
        other_metrics = {}
        
        for key, value in metrics.items():
            # Skip non-scalar values
            if isinstance(value, (dict, list, np.ndarray, pd.Series, pd.DataFrame)):
                continue
            
            # Format value if numeric
            if isinstance(value, (int, float)):
                if 'return' in key.lower() or 'cagr' in key.lower() or 'performance' in key.lower():
                    formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    return_metrics[key] = formatted_value
                elif 'risk' in key.lower() or 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                    formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    risk_metrics[key] = formatted_value
                else:
                    formatted_value = f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
                    other_metrics[key] = formatted_value
            else:
                other_metrics[key] = str(value)
        
        # Combine metrics for table
        table_data = []
        
        # Add return metrics
        if return_metrics:
            table_data.append(["Return Metrics", ""])
            for key, value in return_metrics.items():
                table_data.append([key, value])
        
        # Add risk metrics
        if risk_metrics:
            table_data.append(["Risk Metrics", ""])
            for key, value in risk_metrics.items():
                table_data.append([key, value])
        
        # Add other metrics (limited to top 5)
        if other_metrics:
            table_data.append(["Other Metrics", ""])
            for key, value in list(other_metrics.items())[:5]:
                table_data.append([key, value])
        
        # Create table
        table = ax_table.table(cellText=table_data, colWidths=[0.3, 0.2], loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Create grid for plots
        plot_grid = grid[1].subgridspec(1, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Returns comparison or distribution
        ax1 = fig.add_subplot(plot_grid[0])
        
        # Try to find suitable data for plotting
        if 'returns' in metrics:
            returns = metrics['returns']
            if isinstance(returns, (list, np.ndarray, pd.Series)):
                if isinstance(returns, (list, np.ndarray)):
                    returns = pd.Series(returns)
                ax1.hist(returns, bins=30, alpha=0.7, color='blue')
                ax1.axvline(0, color='r', linestyle='--', alpha=0.5)
                ax1.set_title('Return Distribution')
                ax1.set_xlabel('Return')
                ax1.set_ylabel('Frequency')
            else:
                ax1.text(0.5, 0.5, "Return distribution not available", 
                        ha='center', va='center', transform=ax1.transAxes)
        else:
            # Create bar chart of return metrics
            if return_metrics:
                metrics_to_plot = {k: float(v.strip('%')) / 100 if isinstance(v, str) and '%' in v else float(v) 
                                for k, v in return_metrics.items() if k != 'Total Return'}
                if metrics_to_plot:
                    ax1.bar(metrics_to_plot.keys(), metrics_to_plot.values())
                    ax1.set_title('Return Metrics')
                    ax1.set_ylabel('Value')
                    plt.xticks(rotation=45, ha='right')
                else:
                    ax1.text(0.5, 0.5, "Return metrics not available", 
                            ha='center', va='center', transform=ax1.transAxes)
            else:
                ax1.text(0.5, 0.5, "Return metrics not available", 
                        ha='center', va='center', transform=ax1.transAxes)
        
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Risk metrics
        ax2 = fig.add_subplot(plot_grid[1])
        
        # Create bar chart of risk metrics
        if risk_metrics:
            metrics_to_plot = {k: float(v.strip('%')) / 100 if isinstance(v, str) and '%' in v else float(v) 
                            for k, v in risk_metrics.items() if k != 'Max Drawdown'}
            if metrics_to_plot:
                ax2.bar(metrics_to_plot.keys(), metrics_to_plot.values())
                ax2.set_title('Risk Metrics')
                ax2.set_ylabel('Value')
                plt.xticks(rotation=45, ha='right')
            else:
                ax2.text(0.5, 0.5, "Risk metrics not available", 
                        ha='center', va='center', transform=ax2.transAxes)
        else:
            ax2.text(0.5, 0.5, "Risk metrics not available", 
                    ha='center', va='center', transform=ax2.transAxes)
        
        ax2.grid(True, alpha=0.3)
    
    def _add_generic_summary(self, fig: plt.Figure, data: Dict):
        """
        Add generic summary to figure.
        
        Args:
            fig (plt.Figure): Matplotlib figure
            data (Dict): Generic data
        """
        # Create grid for table
        grid = fig.add_gridspec(1, 1)
        
        # Create table of data
        ax_table = fig.add_subplot(grid[0])
        ax_table.axis('tight')
        ax_table.axis('off')
        
        # Flatten dictionary and extract scalar values
        flat_dict = self._flatten_dict(data)
        
        # Keep only scalar values for table
        table_data = []
        for key, value in flat_dict.items():
            if isinstance(value, (int, float, str, bool)):
                # Format value if numeric
                if isinstance(value, (int, float)):
                    if abs(value) < 0.01:
                        formatted_value = f"{value:.6f}"
                    elif abs(value) < 1:
                        formatted_value = f"{value:.4f}"
                    elif abs(value) < 10000:
                        formatted_value = f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.0f}"
                else:
                    formatted_value = str(value)
                
                # Limit key and value length for display
                key_display = key[:50] + '...' if len(key) > 50 else key
                value_display = formatted_value[:50] + '...' if len(formatted_value) > 50 else formatted_value
                
                table_data.append([key_display, value_display])
        
        # Limit to top 20 items
        if len(table_data) > 20:
            table_data = table_data[:19]
            table_data.append(["...", "..."])
        
        # Create table
        table = ax_table.table(cellText=table_data, colWidths=[0.7, 0.3], 
                             loc='center', cellLoc='left')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.2)
        
        # Add note about limited display
        if len(flat_dict) > 20:
            fig.text(0.5, 0.02, f"Showing 20 of {len(flat_dict)} items", 
                    ha='center', fontsize=8, style='italic')
    
    def _add_comparison_summary(self, fig: plt.Figure, results_dict: Dict[str, Dict]):
        """
        Add comparison summary to figure.
        
        Args:
            fig (plt.Figure): Matplotlib figure
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
        """
        # Create grid for plots and table
        grid = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
        
        # Extract metrics from each strategy
        strategy_metrics = {}
        
        for strategy_name, strategy_results in results_dict.items():
            # Get metrics based on results type
            if 'metrics' in strategy_results:
                metrics = strategy_results['metrics']
            elif 'performance_metrics' in strategy_results:
                metrics = strategy_results['performance_metrics']
            else:
                # Try to extract metrics from strategy results
                metrics = self._extract_metrics(strategy_results)
            
            strategy_metrics[strategy_name] = metrics
        
        # Plot 1: Performance comparison
        ax1 = fig.add_subplot(grid[0, 0])
        
        # Look for portfolio values or returns in each strategy
        portfolio_values = {}
        
        for strategy_name, strategy_results in results_dict.items():
            if 'portfolio_value' in strategy_results:
                values = strategy_results['portfolio_value']
                if not isinstance(values, pd.Series):
                    if 'index' in strategy_results:
                        values = pd.Series(values, index=strategy_results['index'])
                    else:
                        values = pd.Series(values)
                
                # Normalize to initial value
                portfolio_values[strategy_name] = values / values.iloc[0]
        
        if portfolio_values:
            # Plot normalized portfolio values
            for strategy_name, values in portfolio_values.items():
                ax1.plot(values.index, values, label=strategy_name)
            
            ax1.set_title('Normalized Performance')
            ax1.set_xlabel('Date' if isinstance(list(portfolio_values.values())[0].index, pd.DatetimeIndex) else 'Time')
            ax1.set_ylabel('Value')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, "Portfolio values not available", 
                    ha='center', va='center', transform=ax1.transAxes)
        
        # Plot 2: Return metrics comparison
        ax2 = fig.add_subplot(grid[0, 1])
        
        # Extract common return metrics
        return_metrics = ['total_return', 'cagr', 'annualized_return', 'sharpe_ratio']
        return_data = {}
        
        for strategy_name, metrics in strategy_metrics.items():
            for key, value in metrics.items():
                if any(rm in key.lower() for rm in return_metrics) and isinstance(value, (int, float)):
                    if key not in return_data:
                        return_data[key] = {}
                    return_data[key][strategy_name] = value
        
        if return_data:
            # Find the most common metrics (available for most strategies)
            common_metrics = sorted(return_data.keys(), 
                                  key=lambda k: len(return_data[k]), 
                                  reverse=True)[:4]  # Top 4 metrics
            
            # Prepare data for grouped bar chart
            metric_labels = []
            strategy_names = list(strategy_metrics.keys())
            data = np.zeros((len(common_metrics), len(strategy_names)))
            
            for i, metric in enumerate(common_metrics):
                metric_labels.append(metric)
                for j, strategy in enumerate(strategy_names):
                    data[i, j] = return_data.get(metric, {}).get(strategy, 0)
            
            # Create grouped bar chart
            x = np.arange(len(metric_labels))
            width = 0.8 / len(strategy_names)
            
            for i, strategy in enumerate(strategy_names):
                ax2.bar(x + i * width - 0.4 + width/2, data[:, i], width, label=strategy)
            
            ax2.set_title('Return Metrics')
            ax2.set_xticks(x)
            ax2.set_xticklabels(metric_labels, rotation=45, ha='right')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "Return metrics not available", 
                    ha='center', va='center', transform=ax2.transAxes)
        
        # Plot 3: Risk metrics comparison
        ax3 = fig.add_subplot(grid[1, 0])
        
        # Extract common risk metrics
        risk_metrics = ['volatility', 'drawdown', 'var', 'risk']
        risk_data = {}
        
        for strategy_name, metrics in strategy_metrics.items():
            for key, value in metrics.items():
                if any(rm in key.lower() for rm in risk_metrics) and isinstance(value, (int, float)):
                    if key not in risk_data:
                        risk_data[key] = {}
                    risk_data[key][strategy_name] = value
        
        if risk_data:
            # Find the most common metrics (available for most strategies)
            common_metrics = sorted(risk_data.keys(), 
                                  key=lambda k: len(risk_data[k]), 
                                  reverse=True)[:4]  # Top 4 metrics
            
            # Prepare data for grouped bar chart
            metric_labels = []
            strategy_names = list(strategy_metrics.keys())
            data = np.zeros((len(common_metrics), len(strategy_names)))
            
            for i, metric in enumerate(common_metrics):
                metric_labels.append(metric)
                for j, strategy in enumerate(strategy_names):
                    data[i, j] = risk_data.get(metric, {}).get(strategy, 0)
            
            # Create grouped bar chart
            x = np.arange(len(metric_labels))
            width = 0.8 / len(strategy_names)
            
            for i, strategy in enumerate(strategy_names):
                ax3.bar(x + i * width - 0.4 + width/2, data[:, i], width, label=strategy)
            
            ax3.set_title('Risk Metrics')
            ax3.set_xticks(x)
            ax3.set_xticklabels(metric_labels, rotation=45, ha='right')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, "Risk metrics not available", 
                    ha='center', va='center', transform=ax3.transAxes)
        
        # Plot 4: Summary table
        ax4 = fig.add_subplot(grid[1, 1])
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create table with key metrics
        table_data = [["Metric"] + list(strategy_metrics.keys())]
        
        # Select most important metrics
        key_metrics = ['total_return', 'cagr', 'sharpe_ratio', 'volatility', 'max_drawdown']
        
        for metric in key_metrics:
            row = [metric.replace('_', ' ').title()]
            
            for strategy in strategy_metrics.keys():
                # Look for matching metric
                value = None
                
                for key, val in strategy_metrics[strategy].items():
                    if key.lower() == metric.lower() and isinstance(val, (int, float)):
                        value = val
                        break
                
                # Format value
                if value is not None:
                    if 'return' in metric.lower() or 'drawdown' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    elif 'ratio' in metric.lower():
                        formatted_value = f"{value:.2f}"
                    elif 'volatility' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    else:
                        formatted_value = f"{value:.4f}"
                else:
                    formatted_value = "N/A"
                
                row.append(formatted_value)
            
            table_data.append(row)
        
        # Create table
        table = ax4.table(cellText=table_data[1:], colLabels=table_data[0], 
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Add note with timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fig.text(0.5, 0.02, f"Comparison generated: {timestamp}", 
                ha='center', fontsize=8, style='italic')
    
    def _add_quantum_vs_classical_summary(self, fig: plt.Figure, quantum_results: Dict, classical_results: Dict):
        """
        Add quantum vs classical comparison summary to figure.
        
        Args:
            fig (plt.Figure): Matplotlib figure
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
        """
        # Create grid for plots and table
        grid = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
        
        # Extract metrics from results
        quantum_metrics = self._extract_metrics(quantum_results)
        classical_metrics = self._extract_metrics(classical_results)
        
        # Plot 1: Performance comparison
        ax1 = fig.add_subplot(grid[0, 0])
        
        # Look for portfolio values
        q_portfolio = None
        c_portfolio = None
        
        if 'portfolio_value' in quantum_results:
            q_portfolio = quantum_results['portfolio_value']
            if not isinstance(q_portfolio, pd.Series):
                if 'index' in quantum_results:
                    q_portfolio = pd.Series(q_portfolio, index=quantum_results['index'])
                else:
                    q_portfolio = pd.Series(q_portfolio)
        
        if 'portfolio_value' in classical_results:
            c_portfolio = classical_results['portfolio_value']
            if not isinstance(c_portfolio, pd.Series):
                if 'index' in classical_results:
                    c_portfolio = pd.Series(c_portfolio, index=classical_results['index'])
                else:
                    c_portfolio = pd.Series(c_portfolio)
        
        if q_portfolio is not None and c_portfolio is not None:
            # Normalize to initial values
            q_norm = q_portfolio / q_portfolio.iloc[0]
            c_norm = c_portfolio / c_portfolio.iloc[0]
            
            # Plot normalized portfolio values
            ax1.plot(q_norm.index, q_norm, 'b-', label='Quantum')
            ax1.plot(c_norm.index, c_norm, 'r-', label='Classical')
            
            ax1.set_title('Normalized Performance')
            ax1.set_xlabel('Date' if isinstance(q_norm.index, pd.DatetimeIndex) else 'Time')
            ax1.set_ylabel('Value')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, "Portfolio values not available", 
                    ha='center', va='center', transform=ax1.transAxes)
        
        # Plot 2: Return metrics comparison
        ax2 = fig.add_subplot(grid[0, 1])
        
        # Find common metrics between both approaches
        common_return_metrics = {}
        
        for qkey, qval in quantum_metrics.items():
            if 'return' in qkey.lower() or 'sharpe' in qkey.lower() or 'alpha' in qkey.lower():
                if isinstance(qval, (int, float)):
                    # Look for matching metric in classical results
                    for ckey, cval in classical_metrics.items():
                        if (qkey.lower() == ckey.lower() or 
                            qkey.replace('_', '').lower() == ckey.replace('_', '').lower()):
                            if isinstance(cval, (int, float)):
                                common_return_metrics[qkey] = (qval, cval)
                                break
        
        # Keep top 5 metrics
        if common_return_metrics:
            # Sort by absolute difference (most significant difference first)
            sorted_metrics = sorted(common_return_metrics.items(), 
                                 key=lambda x: abs(x[1][0] - x[1][1]), 
                                 reverse=True)[:5]
            
            labels = [k.replace('_', ' ').title() for k, _ in sorted_metrics]
            quantum_values = [v[0] for _, v in sorted_metrics]
            classical_values = [v[1] for _, v in sorted_metrics]
            
            x = np.arange(len(labels))
            width = 0.35
            
            ax2.bar(x - width/2, quantum_values, width, label='Quantum')
            ax2.bar(x + width/2, classical_values, width, label='Classical')
            
            ax2.set_title('Return Metrics Comparison')
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels, rotation=45, ha='right')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "Common return metrics not available", 
                    ha='center', va='center', transform=ax2.transAxes)
        
        # Plot 3: Risk metrics comparison
        ax3 = fig.add_subplot(grid[1, 0])
        
        # Find common risk metrics
        common_risk_metrics = {}
        
        for qkey, qval in quantum_metrics.items():
            if ('risk' in qkey.lower() or 'volatility' in qkey.lower() or 
                'drawdown' in qkey.lower() or 'var' in qkey.lower()):
                if isinstance(qval, (int, float)):
                    # Look for matching metric in classical results
                    for ckey, cval in classical_metrics.items():
                        if (qkey.lower() == ckey.lower() or 
                            qkey.replace('_', '').lower() == ckey.replace('_', '').lower()):
                            if isinstance(cval, (int, float)):
                                common_risk_metrics[qkey] = (qval, cval)
                                break
        
        # Keep top 5 metrics
        if common_risk_metrics:
            # Sort by absolute difference (most significant difference first)
            sorted_metrics = sorted(common_risk_metrics.items(), 
                                 key=lambda x: abs(x[1][0] - x[1][1]), 
                                 reverse=True)[:5]
            
            labels = [k.replace('_', ' ').title() for k, _ in sorted_metrics]
            quantum_values = [v[0] for _, v in sorted_metrics]
            classical_values = [v[1] for _, v in sorted_metrics]
            
            x = np.arange(len(labels))
            width = 0.35
            
            ax3.bar(x - width/2, quantum_values, width, label='Quantum')
            ax3.bar(x + width/2, classical_values, width, label='Classical')
            
            ax3.set_title('Risk Metrics Comparison')
            ax3.set_xticks(x)
            ax3.set_xticklabels(labels, rotation=45, ha='right')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, "Common risk metrics not available", 
                    ha='center', va='center', transform=ax3.transAxes)
        
        # Plot 4: Summary table
        ax4 = fig.add_subplot(grid[1, 1])
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create table with key metrics and their differences
        table_data = [["Metric", "Quantum", "Classical", "Difference", "Better"]]
        
        # Combine all common metrics
        all_common_metrics = {**common_return_metrics, **common_risk_metrics}
        
        # Sort by absolute difference (most significant difference first)
        sorted_metrics = sorted(all_common_metrics.items(), 
                             key=lambda x: abs(x[1][0] - x[1][1]), 
                             reverse=True)[:10]  # Top 10 metrics
        
        for key, (qval, cval) in sorted_metrics:
            # Calculate difference
            diff = qval - cval
            
            # Determine which is better
            if 'risk' in key.lower() or 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                # For risk metrics, lower is better
                better = "Quantum" if diff < 0 else "Classical" if diff > 0 else "Equal"
            else:
                # For return metrics, higher is better
                better = "Quantum" if diff > 0 else "Classical" if diff < 0 else "Equal"
            
            # Format values
            if 'return' in key.lower() or 'drawdown' in key.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            elif 'volatility' in key.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            else:
                q_formatted = f"{qval:.4f}"
                c_formatted = f"{cval:.4f}"
                diff_formatted = f"{diff:.4f}"
            
            table_data.append([
                key.replace('_', ' ').title(),
                q_formatted,
                c_formatted,
                diff_formatted,
                better
            ])
        
        # Create table
        table = ax4.table(cellText=table_data[1:], colLabels=table_data[0], 
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Add note with timestamp and computational details if available
        quantum_time = None
        classical_time = None
        
        # Try to find computation time in results
        for key, val in quantum_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                quantum_time = val
                break
        
        for key, val in classical_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                classical_time = val
                break
        
        if quantum_time is not None and classical_time is not None:
            speedup = classical_time / quantum_time if quantum_time > 0 else float('inf')
            time_note = f"Computation time: Quantum={quantum_time:.2f}s, Classical={classical_time:.2f}s, Speedup={speedup:.2f}x"
            fig.text(0.5, 0.02, time_note, ha='center', fontsize=9)
        
        # Add small Quantum vs Classical title at top
        fig.text(0.5, 0.95, "Quantum vs Classical Optimization", ha='center', fontsize=14, weight='bold')
    
    def _flatten_dict(self, d: Dict, parent_key: str = "", sep: str = "_") -> Dict:
        """
        Flatten a nested dictionary.
        
        Args:
            d (Dict): Dictionary to flatten
            parent_key (str): Parent key for recursive calls
            sep (str): Separator between keys
            
        Returns:
            Dict: Flattened dictionary
        """
        items = []
        for k, v in d.items():
            if k == 'index':  # Skip index
                continue
                
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, (list, tuple)) and len(v) > 0 and not isinstance(v[0], (int, float, str, bool)):
                # Skip complex lists
                continue
            elif isinstance(v, (pd.DataFrame, pd.Series)):
                # Skip pandas objects
                continue
            elif isinstance(v, np.ndarray) and v.ndim > 1:
                # Skip multi-dimensional arrays
                continue
            else:
                items.append((new_key, v))
        return dict(items)
    
    def _extract_metrics(self, results: Dict) -> Dict:
        """
        Extract metrics from results.
        
        Args:
            results (Dict): Results data
            
        Returns:
            Dict: Extracted metrics
        """
        metrics = {}
        
        # Check common locations for metrics
        if 'metrics' in results:
            if isinstance(results['metrics'], dict):
                metrics.update(results['metrics'])
        elif 'performance_metrics' in results:
            if isinstance(results['performance_metrics'], dict):
                metrics.update(results['performance_metrics'])
        
        # If no metrics found, try to extract them from results
        if not metrics:
            # Look for common metric names in top level
            metric_keywords = ['return', 'risk', 'sharpe', 'sortino', 'drawdown', 
                             'volatility', 'var', 'cvar', 'alpha', 'beta', 'ratio']
            
            for key, value in results.items():
                if any(keyword in key.lower() for keyword in metric_keywords):
                    if isinstance(value, (int, float)):
                        metrics[key] = value
            
            # If still no metrics, try flattening the dictionary
            if not metrics:
                flat_dict = self._flatten_dict(results)
                for key, value in flat_dict.items():
                    if any(keyword in key.lower() for keyword in metric_keywords):
                        if isinstance(value, (int, float)):
                            metrics[key] = value
        
        return metrics
    
    def _convert_to_serializable(self, obj):
        """
        Convert objects to JSON serializable format.
        
        Args:
            obj: Object to convert
            
        Returns:
            JSON serializable object
        """
        if isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (pd.DataFrame, pd.Series)):
            return obj.to_dict()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        elif hasattr(obj, '__dict__'):
            return self._convert_to_serializable(obj.__dict__)
        else:
            return obj
    
    def _create_comparison_data(self, quantum_metrics: Dict, classical_metrics: Dict) -> Dict:
        """
        Create comparison data between quantum and classical metrics.
        
        Args:
            quantum_metrics (Dict): Quantum metrics
            classical_metrics (Dict): Classical metrics
            
        Returns:
            Dict: Comparison data
        """
        comparison = []
        
        # Find common metrics
        for qkey, qval in quantum_metrics.items():
            if isinstance(qval, (int, float)):
                # Look for matching metric in classical metrics
                for ckey, cval in classical_metrics.items():
                    if (qkey.lower() == ckey.lower() or 
                        qkey.replace('_', '').lower() == ckey.replace('_', '').lower()):
                        if isinstance(cval, (int, float)):
                            # Calculate difference
                            diff = qval - cval
                            
                            # Determine which is better
                            if ('risk' in qkey.lower() or 'volatility' in qkey.lower() or 
                                'drawdown' in qkey.lower() or 'var' in qkey.lower()):
                                # For risk metrics, lower is better
                                better = "quantum" if diff < 0 else "classical" if diff > 0 else "equal"
                            else:
                                # For return metrics, higher is better
                                better = "quantum" if diff > 0 else "classical" if diff < 0 else "equal"
                            
                            comparison.append({
                                "metric": qkey,
                                "quantum": qval,
                                "classical": cval,
                                "difference": diff,
                                "difference_pct": diff / abs(cval) if cval != 0 else float('inf'),
                                "better": better
                            })
                            break
        
        # Sort by absolute difference percentage
        comparison.sort(key=lambda x: abs(x['difference_pct']), reverse=True)
        
        return comparison
    
    def _generate_portfolio_html(self, results: Dict) -> str:
        """
        Generate HTML content for portfolio results.
        
        Args:
            results (Dict): Portfolio results
            
        Returns:
            str: HTML content
        """
        html_content = "<div>"
        
        # Extract key metrics
        portfolio_values = None
        returns = None
        
        if 'portfolio_value' in results:
            portfolio_values = results['portfolio_value']
            if not isinstance(portfolio_values, pd.Series):
                portfolio_values = pd.Series(portfolio_values)
        
        if 'returns' in results:
            returns = results['returns']
            if not isinstance(returns, pd.Series):
                returns = pd.Series(returns)
        elif portfolio_values is not None:
            returns = portfolio_values.pct_change().fillna(0)
        
        # Calculate key metrics
        if portfolio_values is not None and len(portfolio_values) > 1:
            metrics = {}
            
            # Total return
            metrics['Total Return'] = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
            
            if returns is not None and len(returns) > 1:
                # Annualized return (assuming daily data)
                days = len(returns)
                metrics['Annualized Return'] = (1 + metrics['Total Return']) ** (252 / days) - 1
                
                # Volatility
                metrics['Volatility'] = returns.std() * np.sqrt(252)
                
                # Sharpe ratio
                metrics['Sharpe Ratio'] = returns.mean() / returns.std() * np.sqrt(252)
                
                # Maximum drawdown
                cum_returns = (1 + returns).cumprod()
                running_max = cum_returns.cummax()
                drawdown = (cum_returns / running_max) - 1
                metrics['Max Drawdown'] = drawdown.min()
            
            # Create metrics table
            html_content += "<h3>Performance Metrics</h3>"
            html_content += "<table>"
            html_content += "<tr><th>Metric</th><th>Value</th></tr>"
            
            for key, value in metrics.items():
                # Format based on metric type
                if 'return' in key.lower() or 'drawdown' in key.lower():
                    formatted_value = f"{value:.2%}"
                elif 'volatility' in key.lower():
                    formatted_value = f"{value:.2%}"
                elif 'ratio' in key.lower():
                    formatted_value = f"{value:.2f}"
                else:
                    formatted_value = f"{value:.2f}"
                
                html_content += f"<tr><td>{key}</td><td>{formatted_value}</td></tr>"
            
            html_content += "</table>"
        
        html_content += "</div>"
        return html_content
    
    def _generate_metrics_html(self, metrics: Dict) -> str:
        """
        Generate HTML content for metrics.
        
        Args:
            metrics (Dict): Metrics data
            
        Returns:
            str: HTML content
        """
        html_content = "<div>"
        
        # Categorize metrics
        return_metrics = {}
        risk_metrics = {}
        other_metrics = {}
        
        for key, value in metrics.items():
            # Skip non-scalar values
            if isinstance(value, (dict, list, np.ndarray, pd.Series, pd.DataFrame)):
                continue
            
            # Categorize based on name
            if 'return' in key.lower() or 'cagr' in key.lower() or 'sharpe' in key.lower() or 'alpha' in key.lower():
                return_metrics[key] = value
            elif 'risk' in key.lower() or 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                risk_metrics[key] = value
            else:
                other_metrics[key] = value
        
        # Return metrics table
        if return_metrics:
            html_content += "<h3>Return Metrics</h3>"
            html_content += "<table>"
            html_content += "<tr><th>Metric</th><th>Value</th></tr>"
            
            for key, value in return_metrics.items():
                # Format value
                if isinstance(value, (int, float)):
                    if 'return' in key.lower() or 'cagr' in key.lower():
                        formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.2f}" if abs(value) < 10000 else f"{value:.0f}"
                else:
                    formatted_value = str(value)
                
                html_content += f"<tr><td>{key}</td><td>{formatted_value}</td></tr>"
            
            html_content += "</table>"
        
        # Risk metrics table
        if risk_metrics:
            html_content += "<h3>Risk Metrics</h3>"
            html_content += "<table>"
            html_content += "<tr><th>Metric</th><th>Value</th></tr>"
            
            for key, value in risk_metrics.items():
                # Format value
                if isinstance(value, (int, float)):
                    if 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                        formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
                else:
                    formatted_value = str(value)
                
                html_content += f"<tr><td>{key}</td><td>{formatted_value}</td></tr>"
            
            html_content += "</table>"
        
        # Other metrics table (limited to top 10)
        if other_metrics:
            html_content += "<h3>Other Metrics</h3>"
            html_content += "<table>"
            html_content += "<tr><th>Metric</th><th>Value</th></tr>"
            
            for key, value in list(other_metrics.items())[:10]:
                # Format value
                if isinstance(value, (int, float)):
                    formatted_value = f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
                else:
                    formatted_value = str(value)
                
                html_content += f"<tr><td>{key}</td><td>{formatted_value}</td></tr>"
            
            html_content += "</table>"
            
            if len(other_metrics) > 10:
                html_content += f"<p><em>Showing 10 of {len(other_metrics)} other metrics</em></p>"
        
        html_content += "</div>"
        return html_content
    
    def _generate_generic_html(self, data: Dict) -> str:
        """
        Generate HTML content for generic data.
        
        Args:
            data (Dict): Generic data
            
        Returns:
            str: HTML content
        """
        html_content = "<div>"
        
        # Flatten dictionary
        flat_dict = self._flatten_dict(data)
        
        # Create table
        html_content += "<table>"
        html_content += "<tr><th>Key</th><th>Value</th></tr>"
        
        # Add scalar values to table
        scalar_count = 0
        
        for key, value in flat_dict.items():
            if isinstance(value, (int, float, str, bool)):
                # Format value
                if isinstance(value, (int, float)):
                    if abs(value) < 0.01:
                        formatted_value = f"{value:.6f}"
                    elif abs(value) < 1:
                        formatted_value = f"{value:.4f}"
                    elif abs(value) < 10000:
                        formatted_value = f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.0f}"
                else:
                    formatted_value = str(value)
                
                # Truncate long values
                if len(formatted_value) > 100:
                    formatted_value = formatted_value[:100] + "..."
                
                html_content += f"<tr><td>{key}</td><td>{formatted_value}</td></tr>"
                scalar_count += 1
                
                # Limit to 20 items
                if scalar_count >= 20:
                    break
        
        html_content += "</table>"
        
        if scalar_count < len(flat_dict):
            html_content += f"<p><em>Showing {scalar_count} of {len(flat_dict)} items</em></p>"
        
        html_content += "</div>"
        return html_content
    
    def _generate_comparison_html(self, results_dict: Dict[str, Dict]) -> str:
        """
        Generate HTML content for comparison.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            
        Returns:
            str: HTML content
        """
        html_content = "<div>"
        
        # Extract metrics from each strategy
        strategy_metrics = {}
        
        for strategy_name, strategy_results in results_dict.items():
            # Extract metrics
            metrics = self._extract_metrics(strategy_results)
            strategy_metrics[strategy_name] = metrics
        
        # Create comparison table with key metrics
        html_content += "<h3>Strategy Comparison</h3>"
        html_content += "<table>"
        
        # Table header
        html_content += "<tr><th>Metric</th>"
        for strategy in strategy_metrics.keys():
            html_content += f"<th>{strategy}</th>"
        html_content += "</tr>"
        
        # Common metrics
        common_metrics = set()
        for metrics in strategy_metrics.values():
            common_metrics.update(metrics.keys())
        
        # Filter to key metrics
        key_metric_keywords = [
            'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
            'volatility', 'max_drawdown', 'var', 'alpha', 'beta'
        ]
        
        key_metrics = []
        for keyword in key_metric_keywords:
            for metric in common_metrics:
                if keyword in metric.lower():
                    key_metrics.append(metric)
                    break
        
        # Add rows for each key metric
        for metric in key_metrics:
            html_content += f"<tr><td>{metric}</td>"
            
            for strategy, metrics in strategy_metrics.items():
                value = metrics.get(metric, "N/A")
                
                # Format value
                if isinstance(value, (int, float)):
                    if 'return' in metric.lower() or 'drawdown' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    elif 'volatility' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    elif 'ratio' in metric.lower():
                        formatted_value = f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.4f}"
                else:
                    formatted_value = str(value)
                
                html_content += f"<td>{formatted_value}</td>"
            
            html_content += "</tr>"
        
        html_content += "</table>"
        
        # Add summary of portfolio values if available
        portfolio_values = {}
        
        for strategy_name, strategy_results in results_dict.items():
            if 'portfolio_value' in strategy_results:
                values = strategy_results['portfolio_value']
                if not isinstance(values, pd.Series):
                    values = pd.Series(values)
                
                # Calculate key statistics
                if len(values) > 1:
                    portfolio_values[strategy_name] = {
                        'Initial Value': values.iloc[0],
                        'Final Value': values.iloc[-1],
                        'Total Return': (values.iloc[-1] / values.iloc[0]) - 1
                    }
        
        if portfolio_values:
            html_content += "<h3>Portfolio Value Summary</h3>"
            html_content += "<table>"
            
            # Table header
            html_content += "<tr><th>Strategy</th><th>Initial Value</th><th>Final Value</th><th>Total Return</th></tr>"
            
            # Add rows for each strategy
            for strategy, stats in portfolio_values.items():
                html_content += f"<tr><td>{strategy}</td>"
                html_content += f"<td>{stats['Initial Value']:.2f}</td>"
                html_content += f"<td>{stats['Final Value']:.2f}</td>"
                html_content += f"<td>{stats['Total Return']:.2%}</td>"
                html_content += "</tr>"
            
            html_content += "</table>"
        
        html_content += "</div>"
        return html_content
    
    def _generate_quantum_vs_classical_html(self, quantum_results: Dict, classical_results: Dict) -> str:
        """
        Generate HTML content for quantum vs classical comparison.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            
        Returns:
            str: HTML content
        """
        html_content = "<div>"
        
        # Extract metrics
        quantum_metrics = self._extract_metrics(quantum_results)
        classical_metrics = self._extract_metrics(classical_results)
        
        # Create comparison table
        html_content += "<h3>Quantum vs Classical Comparison</h3>"
        html_content += "<table>"
        html_content += "<tr><th>Metric</th><th>Quantum</th><th>Classical</th><th>Difference</th><th>Better</th></tr>"
        
        # Find common metrics
        comparison = []
        
        for qkey, qval in quantum_metrics.items():
            if isinstance(qval, (int, float)):
                # Look for matching metric in classical results
                for ckey, cval in classical_metrics.items():
                    if (qkey.lower() == ckey.lower() or 
                        qkey.replace('_', '').lower() == ckey.replace('_', '').lower()):
                        if isinstance(cval, (int, float)):
                            # Calculate difference
                            diff = qval - cval
                            
                            # Determine which is better
                            if ('risk' in qkey.lower() or 'volatility' in qkey.lower() or 
                                'drawdown' in qkey.lower() or 'var' in qkey.lower()):
                                # For risk metrics, lower is better
                                better = "Quantum" if diff < 0 else "Classical" if diff > 0 else "Equal"
                            else:
                                # For return metrics, higher is better
                                better = "Quantum" if diff > 0 else "Classical" if diff < 0 else "Equal"
                            
                            comparison.append({
                                "metric": qkey,
                                "quantum": qval,
                                "classical": cval,
                                "difference": diff,
                                "difference_pct": diff / abs(cval) if cval != 0 else float('inf'),
                                "better": better
                            })
                            break
        
        # Sort by absolute difference (most significant difference first)
        comparison.sort(key=lambda x: abs(x['difference_pct']), reverse=True)
        
        # Add rows for each metric
        for item in comparison[:10]:  # Show top 10 metrics
            metric = item['metric']
            qval = item['quantum']
            cval = item['classical']
            diff = item['difference']
            better = item['better']
            
            # Format values
            if 'return' in metric.lower() or 'drawdown' in metric.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            elif 'volatility' in metric.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            else:
                q_formatted = f"{qval:.4f}"
                c_formatted = f"{cval:.4f}"
                diff_formatted = f"{diff:.4f}"
            
            html_content += f"<tr><td>{metric}</td>"
            html_content += f"<td>{q_formatted}</td>"
            html_content += f"<td>{c_formatted}</td>"
            html_content += f"<td>{diff_formatted}</td>"
            html_content += f"<td>{better}</td></tr>"
        
        html_content += "</table>"
        
        # Add computation time comparison if available
        quantum_time = None
        classical_time = None
        
        # Try to find computation time in results
        for key, val in quantum_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                quantum_time = val
                break
            
        for key, val in classical_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                classical_time = val
                break
        
        if quantum_time is not None and classical_time is not None:
            speedup = classical_time / quantum_time if quantum_time > 0 else float('inf')
            
            html_content += "<h3>Computation Performance</h3>"
            html_content += "<table>"
            html_content += "<tr><th>Approach</th><th>Computation Time</th></tr>"
            html_content += f"<tr><td>Quantum</td><td>{quantum_time:.2f} seconds</td></tr>"
            html_content += f"<tr><td>Classical</td><td>{classical_time:.2f} seconds</td></tr>"
            html_content += f"<tr><td>Speedup</td><td>{speedup:.2f}x</td></tr>"
            html_content += "</table>"
        
        html_content += "</div>"
        return html_content
    
    def _generate_portfolio_markdown(self, results: Dict) -> str:
        """
        Generate Markdown content for portfolio results.
        
        Args:
            results (Dict): Portfolio results
            
        Returns:
            str: Markdown content
        """
        md_content = ""
        
        # Extract key metrics
        portfolio_values = None
        returns = None
        
        if 'portfolio_value' in results:
            portfolio_values = results['portfolio_value']
            if not isinstance(portfolio_values, pd.Series):
                portfolio_values = pd.Series(portfolio_values)
        
        if 'returns' in results:
            returns = results['returns']
            if not isinstance(returns, pd.Series):
                returns = pd.Series(returns)
        elif portfolio_values is not None:
            returns = portfolio_values.pct_change().fillna(0)
        
        # Calculate key metrics
        if portfolio_values is not None and len(portfolio_values) > 1:
            metrics = {}
            
            # Total return
            metrics['Total Return'] = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
            
            if returns is not None and len(returns) > 1:
                # Annualized return (assuming daily data)
                days = len(returns)
                metrics['Annualized Return'] = (1 + metrics['Total Return']) ** (252 / days) - 1
                
                # Volatility
                metrics['Volatility'] = returns.std() * np.sqrt(252)
                
                # Sharpe ratio
                metrics['Sharpe Ratio'] = returns.mean() / returns.std() * np.sqrt(252)
                
                # Maximum drawdown
                cum_returns = (1 + returns).cumprod()
                running_max = cum_returns.cummax()
                drawdown = (cum_returns / running_max) - 1
                metrics['Max Drawdown'] = drawdown.min()
            
            # Create metrics table
            md_content += "### Performance Metrics\n\n"
            md_content += "| Metric | Value |\n"
            md_content += "|--------|-------|\n"
            
            for key, value in metrics.items():
                # Format based on metric type
                if 'return' in key.lower() or 'drawdown' in key.lower():
                    formatted_value = f"{value:.2%}"
                elif 'volatility' in key.lower():
                    formatted_value = f"{value:.2%}"
                elif 'ratio' in key.lower():
                    formatted_value = f"{value:.2f}"
                else:
                    formatted_value = f"{value:.2f}"
                
                md_content += f"| {key} | {formatted_value} |\n"
            
            md_content += "\n"
        
        return md_content
    
    def _generate_metrics_markdown(self, metrics: Dict) -> str:
        """
        Generate Markdown content for metrics.
        
        Args:
            metrics (Dict): Metrics data
            
        Returns:
            str: Markdown content
        """
        md_content = ""
        
        # Categorize metrics
        return_metrics = {}
        risk_metrics = {}
        other_metrics = {}
        
        for key, value in metrics.items():
            # Skip non-scalar values
            if isinstance(value, (dict, list, np.ndarray, pd.Series, pd.DataFrame)):
                continue
            
            # Categorize based on name
            if 'return' in key.lower() or 'cagr' in key.lower() or 'sharpe' in key.lower() or 'alpha' in key.lower():
                return_metrics[key] = value
            elif 'risk' in key.lower() or 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                risk_metrics[key] = value
            else:
                other_metrics[key] = value
        
        # Return metrics table
        if return_metrics:
            md_content += "### Return Metrics\n\n"
            md_content += "| Metric | Value |\n"
            md_content += "|--------|-------|\n"
            
            for key, value in return_metrics.items():
                # Format value
                if isinstance(value, (int, float)):
                    if 'return' in key.lower() or 'cagr' in key.lower():
                        formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.2f}" if abs(value) < 10000 else f"{value:.0f}"
                else:
                    formatted_value = str(value)
                
                md_content += f"| {key} | {formatted_value} |\n"
            
            md_content += "\n"
        
        # Risk metrics table
        if risk_metrics:
            md_content += "### Risk Metrics\n\n"
            md_content += "| Metric | Value |\n"
            md_content += "|--------|-------|\n"
            
            for key, value in risk_metrics.items():
                # Format value
                if isinstance(value, (int, float)):
                    if 'volatility' in key.lower() or 'drawdown' in key.lower() or 'var' in key.lower():
                        formatted_value = f"{value:.2%}" if abs(value) < 10 else f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
                else:
                    formatted_value = str(value)
                
                md_content += f"| {key} | {formatted_value} |\n"
            
            md_content += "\n"
        
        # Other metrics table (limited to top 10)
        if other_metrics:
            md_content += "### Other Metrics\n\n"
            md_content += "| Metric | Value |\n"
            md_content += "|--------|-------|\n"
            
            for key, value in list(other_metrics.items())[:10]:
                # Format value
                if isinstance(value, (int, float)):
                    formatted_value = f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
                else:
                    formatted_value = str(value)
                
                md_content += f"| {key} | {formatted_value} |\n"
            
            md_content += "\n"
            
            if len(other_metrics) > 10:
                md_content += f"*Showing 10 of {len(other_metrics)} other metrics*\n\n"
        
        return md_content
    
    def _generate_generic_markdown(self, data: Dict) -> str:
        """
        Generate Markdown content for generic data.
        
        Args:
            data (Dict): Generic data
            
        Returns:
            str: Markdown content
        """
        md_content = ""
        
        # Flatten dictionary
        flat_dict = self._flatten_dict(data)
        
        # Create table
        md_content += "### Data Summary\n\n"
        md_content += "| Key | Value |\n"
        md_content += "|-----|-------|\n"
        
        # Add scalar values to table
        scalar_count = 0
        
        for key, value in flat_dict.items():
            if isinstance(value, (int, float, str, bool)):
                # Format value
                if isinstance(value, (int, float)):
                    if abs(value) < 0.01:
                        formatted_value = f"{value:.6f}"
                    elif abs(value) < 1:
                        formatted_value = f"{value:.4f}"
                    elif abs(value) < 10000:
                        formatted_value = f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.0f}"
                else:
                    formatted_value = str(value)
                
                # Truncate long values
                if len(formatted_value) > 100:
                    formatted_value = formatted_value[:100] + "..."
                
                md_content += f"| {key} | {formatted_value} |\n"
                scalar_count += 1
                
                # Limit to 20 items
                if scalar_count >= 20:
                    break
        
        md_content += "\n"
        
        if scalar_count < len(flat_dict):
            md_content += f"*Showing {scalar_count} of {len(flat_dict)} items*\n\n"
        
        return md_content
    
    def _generate_comparison_markdown(self, results_dict: Dict[str, Dict]) -> str:
        """
        Generate Markdown content for comparison.
        
        Args:
            results_dict (Dict[str, Dict]): Dictionary of results for comparison
            
        Returns:
            str: Markdown content
        """
        md_content = ""
        
        # Extract metrics from each strategy
        strategy_metrics = {}
        
        for strategy_name, strategy_results in results_dict.items():
            # Extract metrics
            metrics = self._extract_metrics(strategy_results)
            strategy_metrics[strategy_name] = metrics
        
        # Create comparison table with key metrics
        md_content += "### Strategy Comparison\n\n"
        
        # Table header
        md_content += "| Metric |"
        for strategy in strategy_metrics.keys():
            md_content += f" {strategy} |"
        md_content += "\n"
        
        # Table separator
        md_content += "|--------|"
        for _ in strategy_metrics.keys():
            md_content += "---------|"
        md_content += "\n"
        
        # Common metrics
        common_metrics = set()
        for metrics in strategy_metrics.values():
            common_metrics.update(metrics.keys())
        
        # Filter to key metrics
        key_metric_keywords = [
            'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
            'volatility', 'max_drawdown', 'var', 'alpha', 'beta'
        ]
        
        key_metrics = []
        for keyword in key_metric_keywords:
            for metric in common_metrics:
                if keyword in metric.lower():
                    key_metrics.append(metric)
                    break
        
        # Add rows for each key metric
        for metric in key_metrics:
            md_content += f"| {metric} |"
            
            for strategy, metrics in strategy_metrics.items():
                value = metrics.get(metric, "N/A")
                
                # Format value
                if isinstance(value, (int, float)):
                    if 'return' in metric.lower() or 'drawdown' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    elif 'volatility' in metric.lower():
                        formatted_value = f"{value:.2%}"
                    elif 'ratio' in metric.lower():
                        formatted_value = f"{value:.2f}"
                    else:
                        formatted_value = f"{value:.4f}"
                else:
                    formatted_value = str(value)
                
                md_content += f" {formatted_value} |"
            
            md_content += "\n"
        
        md_content += "\n"
        
        # Add summary of portfolio values if available
        portfolio_values = {}
        
        for strategy_name, strategy_results in results_dict.items():
            if 'portfolio_value' in strategy_results:
                values = strategy_results['portfolio_value']
                if not isinstance(values, pd.Series):
                    values = pd.Series(values)
                
                # Calculate key statistics
                if len(values) > 1:
                    portfolio_values[strategy_name] = {
                        'Initial Value': values.iloc[0],
                        'Final Value': values.iloc[-1],
                        'Total Return': (values.iloc[-1] / values.iloc[0]) - 1
                    }
        
        if portfolio_values:
            md_content += "### Portfolio Value Summary\n\n"
            
            # Table header
            md_content += "| Strategy | Initial Value | Final Value | Total Return |\n"
            md_content += "|----------|---------------|-------------|-------------|\n"
            
            # Add rows for each strategy
            for strategy, stats in portfolio_values.items():
                md_content += f"| {strategy} |"
                md_content += f" {stats['Initial Value']:.2f} |"
                md_content += f" {stats['Final Value']:.2f} |"
                md_content += f" {stats['Total Return']:.2%} |"
                md_content += "\n"
        
        return md_content
    
    def _generate_quantum_vs_classical_markdown(self, quantum_results: Dict, classical_results: Dict) -> str:
        """
        Generate Markdown content for quantum vs classical comparison.
        
        Args:
            quantum_results (Dict): Quantum optimization results
            classical_results (Dict): Classical optimization results
            
        Returns:
            str: Markdown content
        """
        md_content = ""
        
        # Extract metrics
        quantum_metrics = self._extract_metrics(quantum_results)
        classical_metrics = self._extract_metrics(classical_results)
        
        # Create comparison table
        md_content += "### Quantum vs Classical Comparison\n\n"
        md_content += "| Metric | Quantum | Classical | Difference | Better |\n"
        md_content += "|--------|---------|-----------|------------|--------|\n"
        
        # Find common metrics
        comparison = []
        
        for qkey, qval in quantum_metrics.items():
            if isinstance(qval, (int, float)):
                # Look for matching metric in classical results
                for ckey, cval in classical_metrics.items():
                    if (qkey.lower() == ckey.lower() or 
                        qkey.replace('_', '').lower() == ckey.replace('_', '').lower()):
                        if isinstance(cval, (int, float)):
                            # Calculate difference
                            diff = qval - cval
                            
                            # Determine which is better
                            if ('risk' in qkey.lower() or 'volatility' in qkey.lower() or 
                                'drawdown' in qkey.lower() or 'var' in qkey.lower()):
                                # For risk metrics, lower is better
                                better = "Quantum" if diff < 0 else "Classical" if diff > 0 else "Equal"
                            else:
                                # For return metrics, higher is better
                                better = "Quantum" if diff > 0 else "Classical" if diff < 0 else "Equal"
                            
                            comparison.append({
                                "metric": qkey,
                                "quantum": qval,
                                "classical": cval,
                                "difference": diff,
                                "difference_pct": diff / abs(cval) if cval != 0 else float('inf'),
                                "better": better
                            })
                            break
        
        # Sort by absolute difference (most significant difference first)
        comparison.sort(key=lambda x: abs(x['difference_pct']), reverse=True)
        
        # Add rows for each metric
        for item in comparison[:10]:  # Show top 10 metrics
            metric = item['metric']
            qval = item['quantum']
            cval = item['classical']
            diff = item['difference']
            better = item['better']
            
            # Format values
            if 'return' in metric.lower() or 'drawdown' in metric.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            elif 'volatility' in metric.lower():
                q_formatted = f"{qval:.2%}"
                c_formatted = f"{cval:.2%}"
                diff_formatted = f"{diff:.2%}"
            else:
                q_formatted = f"{qval:.4f}"
                c_formatted = f"{cval:.4f}"
                diff_formatted = f"{diff:.4f}"
            
            md_content += f"| {metric} | {q_formatted} | {c_formatted} | {diff_formatted} | {better} |\n"
        
        md_content += "\n"
        
        # Add computation time comparison if available
        quantum_time = None
        classical_time = None
        
        # Try to find computation time in results
        for key, val in quantum_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                quantum_time = val
                break
            
        for key, val in classical_metrics.items():
            if 'time' in key.lower() and 'computation' in key.lower() and isinstance(val, (int, float)):
                classical_time = val
                break
        
        if quantum_time is not None and classical_time is not None:
            speedup = classical_time / quantum_time if quantum_time > 0 else float('inf')
            
            md_content += "### Computation Performance\n\n"
            md_content += "| Approach | Computation Time |\n"
            md_content += "|----------|------------------|\n"
            md_content += f"| Quantum | {quantum_time:.2f} seconds |\n"
            md_content += f"| Classical | {classical_time:.2f} seconds |\n"
            md_content += f"| Speedup | {speedup:.2f}x |\n\n"
        
        return md_content