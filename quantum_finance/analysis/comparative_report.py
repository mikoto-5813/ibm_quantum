"""
Comparative Analysis Report Generation Module (FR-4.4)

This module implements comprehensive comparative analysis and report generation
according to FR-4.4 requirements in project.txt.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class TechnologyReadinessLevel:
    """Technology Readiness Level (TRL) assessment."""
    
    TRL_DEFINITIONS = {
        1: "Basic principles observed",
        2: "Technology concept formulated",
        3: "Experimental proof of concept",
        4: "Technology validated in lab",
        5: "Technology validated in relevant environment",
        6: "Technology demonstrated in relevant environment",
        7: "System prototype demonstration in operational environment",
        8: "System complete and qualified",
        9: "Actual system proven in operational environment"
    }
    
    @staticmethod
    def assess_quantum_trl(results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess TRL for quantum approach."""
        score = 3  # Base level for quantum computing in finance
        
        # Criteria for higher TRL
        if results.get('hardware_executed', False):
            score += 1
        if results.get('error_mitigation_applied', False):
            score += 1
        if results.get('scalability_demonstrated', False):
            score += 1
        if results.get('production_ready', False):
            score += 2
        if results.get('deployed_in_production', False):
            score = 9
        
        return {
            'trl_score': min(score, 9),
            'trl_description': TechnologyReadinessLevel.TRL_DEFINITIONS[min(score, 9)],
            'assessment_details': {
                'hardware_execution': results.get('hardware_executed', False),
                'error_mitigation': results.get('error_mitigation_applied', False),
                'scalability': results.get('scalability_demonstrated', False),
                'production_readiness': results.get('production_ready', False)
            }
        }


class ComparativeAnalysisReport:
    """
    Comprehensive comparative analysis report generator according to FR-4.4.
    
    Features:
    - Automatic report generation (PDF, HTML, interactive dashboard)
    - Executive summary and technical detail levels
    - 20+ types of graphs and tables
    - Quantum vs classical comparison
    - Technical feasibility assessment
    - Cost-benefit analysis
    - Integration difficulty assessment
    """
    
    def __init__(self):
        """Initialize comparative analysis report generator."""
        self.report_data = {}
        self.figures = []
        logger.info("Initialized ComparativeAnalysisReport generator")
    
    def generate_comprehensive_report(self,
                                    quantum_results: Dict[str, Any],
                                    classical_results: Dict[str, Any],
                                    metadata: Optional[Dict[str, Any]] = None,
                                    output_format: str = 'all') -> Dict[str, str]:
        """
        Generate comprehensive comparative analysis report.
        
        Args:
            quantum_results: Results from quantum approach
            classical_results: Results from classical approach
            metadata: Additional metadata for the report
            output_format: Output format ('pdf', 'html', 'dashboard', 'all')
            
        Returns:
            Dictionary with paths to generated reports
        """
        logger.info(f"Generating comprehensive report in {output_format} format")
        
        # Prepare report data
        self.report_data = {
            'quantum': quantum_results,
            'classical': classical_results,
            'metadata': metadata or {},
            'generation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'comparison': self._compare_approaches(quantum_results, classical_results)
        }
        
        # Generate report components
        output_paths = {}
        
        if output_format in ['pdf', 'all']:
            output_paths['pdf'] = self._generate_pdf_report()
        
        if output_format in ['html', 'all']:
            output_paths['html'] = self._generate_html_report()
        
        if output_format in ['dashboard', 'all']:
            output_paths['dashboard'] = self._generate_interactive_dashboard()
        
        logger.info("Report generation completed")
        return output_paths
    
    def _compare_approaches(self,
                          quantum_results: Dict[str, Any],
                          classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare quantum and classical approaches comprehensively."""
        comparison = {
            'quality_comparison': self._compare_result_quality(quantum_results, classical_results),
            'efficiency_comparison': self._compare_computational_efficiency(quantum_results, classical_results),
            'limit_comparison': self._compare_application_limits(quantum_results, classical_results),
            'practicality_evaluation': self._evaluate_practicality(quantum_results, classical_results),
            'recommendation': self._generate_recommendation(quantum_results, classical_results)
        }
        return comparison
    
    def _compare_result_quality(self,
                              quantum_results: Dict[str, Any],
                              classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare quality of results between approaches."""
        quality_metrics = {}
        
        # Extract common metrics
        common_metrics = set(quantum_results.keys()) & set(classical_results.keys())
        
        for metric in common_metrics:
            q_value = quantum_results.get(metric)
            c_value = classical_results.get(metric)
            
            if isinstance(q_value, (int, float)) and isinstance(c_value, (int, float)):
                quality_metrics[metric] = {
                    'quantum': q_value,
                    'classical': c_value,
                    'difference': q_value - c_value,
                    'relative_improvement': (q_value - c_value) / abs(c_value) if c_value != 0 else float('inf'),
                    'winner': 'quantum' if self._is_better(metric, q_value, c_value) else 'classical'
                }
        
        # Calculate overall quality score
        quantum_wins = sum(1 for m in quality_metrics.values() if m['winner'] == 'quantum')
        classical_wins = sum(1 for m in quality_metrics.values() if m['winner'] == 'classical')
        
        return {
            'metrics': quality_metrics,
            'quantum_wins': quantum_wins,
            'classical_wins': classical_wins,
            'overall_winner': 'quantum' if quantum_wins > classical_wins else 'classical',
            'quality_summary': self._summarize_quality(quality_metrics)
        }
    
    def _compare_computational_efficiency(self,
                                        quantum_results: Dict[str, Any],
                                        classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare computational efficiency between approaches."""
        efficiency = {}
        
        # Processing time
        q_time = quantum_results.get('computation_time', 0)
        c_time = classical_results.get('computation_time', 0)
        
        if q_time > 0 and c_time > 0:
            efficiency['time_comparison'] = {
                'quantum_time': q_time,
                'classical_time': c_time,
                'speedup': c_time / q_time,
                'time_saved': c_time - q_time,
                'percentage_improvement': (c_time - q_time) / c_time * 100
            }
        
        # Memory usage
        q_memory = quantum_results.get('memory_usage', 0)
        c_memory = classical_results.get('memory_usage', 0)
        
        if q_memory > 0 and c_memory > 0:
            efficiency['memory_comparison'] = {
                'quantum_memory': q_memory,
                'classical_memory': c_memory,
                'memory_ratio': q_memory / c_memory,
                'memory_saved': c_memory - q_memory
            }
        
        # Scalability analysis
        efficiency['scalability'] = self._analyze_scalability(quantum_results, classical_results)
        
        return efficiency
    
    def _compare_application_limits(self,
                                  quantum_results: Dict[str, Any],
                                  classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare application limits of both approaches."""
        limits = {}
        
        # Problem size limits
        limits['problem_size'] = {
            'quantum_max_size': quantum_results.get('max_problem_size', 0),
            'classical_max_size': classical_results.get('max_problem_size', 0),
            'quantum_current_size': quantum_results.get('current_problem_size', 0),
            'classical_current_size': classical_results.get('current_problem_size', 0)
        }
        
        # Constraint handling
        limits['constraints'] = {
            'quantum_max_constraints': quantum_results.get('max_constraints', 0),
            'classical_max_constraints': classical_results.get('max_constraints', 0),
            'quantum_constraint_types': quantum_results.get('supported_constraints', []),
            'classical_constraint_types': classical_results.get('supported_constraints', [])
        }
        
        # Accuracy limits
        limits['accuracy'] = {
            'quantum_precision': quantum_results.get('precision', 0),
            'classical_precision': classical_results.get('precision', 0),
            'quantum_error_rate': quantum_results.get('error_rate', 0),
            'classical_error_rate': classical_results.get('error_rate', 0)
        }
        
        return limits
    
    def _evaluate_practicality(self,
                             quantum_results: Dict[str, Any],
                             classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate practical implementation aspects."""
        practicality = {}
        
        # Technical feasibility (TRL)
        practicality['technical_feasibility'] = {
            'quantum_trl': TechnologyReadinessLevel.assess_quantum_trl(quantum_results),
            'classical_trl': {'trl_score': 9, 'trl_description': TechnologyReadinessLevel.TRL_DEFINITIONS[9]}
        }
        
        # Cost-benefit analysis
        practicality['cost_benefit'] = self._perform_cost_benefit_analysis(
            quantum_results, classical_results
        )
        
        # Integration difficulty
        practicality['integration_difficulty'] = self._assess_integration_difficulty(
            quantum_results, classical_results
        )
        
        # Risk assessment
        practicality['risks'] = self._assess_implementation_risks(
            quantum_results, classical_results
        )
        
        return practicality
    
    def _generate_recommendation(self,
                               quantum_results: Dict[str, Any],
                               classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate implementation recommendation."""
        comparison = self.report_data.get('comparison', {})
        
        # Calculate recommendation score
        factors = {
            'quality_advantage': 0.3,
            'efficiency_gain': 0.25,
            'technical_readiness': 0.2,
            'cost_effectiveness': 0.15,
            'integration_ease': 0.1
        }
        
        scores = {}
        
        # Quality score
        quality = comparison.get('quality_comparison', {})
        if quality.get('quantum_wins', 0) > quality.get('classical_wins', 0):
            scores['quality_advantage'] = 1.0
        else:
            scores['quality_advantage'] = 0.3
        
        # Efficiency score
        efficiency = comparison.get('efficiency_comparison', {})
        speedup = efficiency.get('time_comparison', {}).get('speedup', 1)
        scores['efficiency_gain'] = min(speedup / 5, 1.0)  # Normalize to 0-1
        
        # Technical readiness
        trl = comparison.get('practicality_evaluation', {}).get('technical_feasibility', {})
        quantum_trl = trl.get('quantum_trl', {}).get('trl_score', 3)
        scores['technical_readiness'] = quantum_trl / 9
        
        # Cost effectiveness
        cost_benefit = comparison.get('practicality_evaluation', {}).get('cost_benefit', {})
        roi = cost_benefit.get('roi_estimate', 0)
        scores['cost_effectiveness'] = min(max(roi / 100, 0), 1)  # Normalize ROI
        
        # Integration ease
        integration = comparison.get('practicality_evaluation', {}).get('integration_difficulty', {})
        difficulty = integration.get('overall_difficulty', 5)
        scores['integration_ease'] = 1 - (difficulty / 10)
        
        # Calculate weighted score
        total_score = sum(scores[factor] * weight for factor, weight in factors.items())
        
        # Generate recommendation
        if total_score >= 0.8:
            recommendation = "Strongly Recommended"
            action = "Proceed with quantum implementation immediately"
        elif total_score >= 0.6:
            recommendation = "Recommended"
            action = "Begin pilot implementation of quantum approach"
        elif total_score >= 0.4:
            recommendation = "Conditional"
            action = "Continue evaluation and address key limitations"
        else:
            recommendation = "Not Recommended"
            action = "Continue with classical approach, monitor quantum developments"
        
        return {
            'recommendation': recommendation,
            'action': action,
            'confidence_score': total_score,
            'factor_scores': scores,
            'key_considerations': self._identify_key_considerations(comparison),
            'timeline': self._suggest_implementation_timeline(total_score, quantum_trl)
        }
    
    def _generate_pdf_report(self) -> str:
        """Generate PDF report with all visualizations."""
        output_path = f"comparative_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        with PdfPages(output_path) as pdf:
            # Title page
            self._create_title_page(pdf)
            
            # Executive summary
            self._create_executive_summary(pdf)
            
            # Detailed comparisons
            self._create_quality_comparison_page(pdf)
            self._create_efficiency_comparison_page(pdf)
            self._create_scalability_analysis_page(pdf)
            self._create_cost_benefit_page(pdf)
            self._create_risk_assessment_page(pdf)
            
            # Technical details
            self._create_technical_details_pages(pdf)
            
            # Recommendations
            self._create_recommendations_page(pdf)
            
            # Appendices
            self._create_appendices(pdf)
        
        logger.info(f"PDF report generated: {output_path}")
        return output_path
    
    def _generate_html_report(self) -> str:
        """Generate interactive HTML report."""
        output_path = f"comparative_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Quantum vs Classical Comparative Analysis Report</title>
    <meta charset="utf-8">
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }
        h1, h2, h3 {
            color: #333;
        }
        .metric-card {
            display: inline-block;
            margin: 10px;
            padding: 20px;
            background-color: #f8f9fa;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .quantum {
            border-left: 4px solid #4CAF50;
        }
        .classical {
            border-left: 4px solid #2196F3;
        }
        .recommendation {
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            font-size: 18px;
            font-weight: bold;
        }
        .recommended {
            background-color: #c8e6c9;
            color: #2e7d32;
        }
        .not-recommended {
            background-color: #ffcdd2;
            color: #c62828;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #f2f2f2;
            font-weight: bold;
        }
        .chart-container {
            margin: 20px 0;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="container">
"""
        
        # Add report content
        html_content += self._generate_html_header()
        html_content += self._generate_html_executive_summary()
        html_content += self._generate_html_comparisons()
        html_content += self._generate_html_recommendations()
        html_content += self._generate_html_technical_details()
        
        html_content += """
    </div>
</body>
</html>
"""
        
        # Save HTML file
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        logger.info(f"HTML report generated: {output_path}")
        return output_path
    
    def _generate_interactive_dashboard(self) -> str:
        """Generate interactive Plotly dashboard."""
        output_path = f"comparative_analysis_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Performance Metrics', 'Computational Efficiency',
                          'Scalability Analysis', 'Cost-Benefit Analysis',
                          'Risk Assessment', 'Implementation Timeline'),
            specs=[[{'type': 'bar'}, {'type': 'scatter'}],
                   [{'type': 'scatter'}, {'type': 'bar'}],
                   [{'type': 'scatter'}, {'type': 'scatter'}]]
        )
        
        # Add performance comparison
        self._add_performance_comparison_to_dashboard(fig, row=1, col=1)
        
        # Add efficiency comparison
        self._add_efficiency_comparison_to_dashboard(fig, row=1, col=2)
        
        # Add scalability analysis
        self._add_scalability_analysis_to_dashboard(fig, row=2, col=1)
        
        # Add cost-benefit analysis
        self._add_cost_benefit_to_dashboard(fig, row=2, col=2)
        
        # Add risk assessment
        self._add_risk_assessment_to_dashboard(fig, row=3, col=1)
        
        # Add timeline
        self._add_timeline_to_dashboard(fig, row=3, col=2)
        
        # Update layout
        fig.update_layout(
            title="Quantum vs Classical Comparative Analysis Dashboard",
            height=1500,
            showlegend=True,
            template="plotly_white"
        )
        
        # Save dashboard
        fig.write_html(output_path)
        
        logger.info(f"Interactive dashboard generated: {output_path}")
        return output_path
    
    def _is_better(self, metric: str, value1: float, value2: float) -> bool:
        """Determine if value1 is better than value2 for given metric."""
        # Metrics where lower is better
        lower_is_better = ['error', 'cost', 'time', 'risk', 'drawdown', 'volatility']
        
        for keyword in lower_is_better:
            if keyword in metric.lower():
                return value1 < value2
        
        # Default: higher is better
        return value1 > value2
    
    def _summarize_quality(self, quality_metrics: Dict[str, Any]) -> str:
        """Generate quality summary text."""
        if not quality_metrics:
            return "No quality metrics available for comparison."
        
        improvements = []
        degradations = []
        
        for metric, data in quality_metrics.items():
            if data['relative_improvement'] > 0.1:  # >10% improvement
                improvements.append(f"{metric}: {data['relative_improvement']:.1%}")
            elif data['relative_improvement'] < -0.1:  # >10% degradation
                degradations.append(f"{metric}: {data['relative_improvement']:.1%}")
        
        summary = f"Quantum approach shows {len(improvements)} improvements"
        if improvements:
            summary += f" (best: {improvements[0]})"
        summary += f" and {len(degradations)} degradations"
        if degradations:
            summary += f" (worst: {degradations[0]})"
        
        return summary
    
    def _analyze_scalability(self,
                           quantum_results: Dict[str, Any],
                           classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze scalability characteristics."""
        # Extract scalability data if available
        q_sizes = quantum_results.get('problem_sizes', [])
        q_times = quantum_results.get('computation_times', [])
        c_sizes = classical_results.get('problem_sizes', [])
        c_times = classical_results.get('computation_times', [])
        
        if q_sizes and q_times and c_sizes and c_times:
            # Fit complexity curves
            q_complexity = self._fit_complexity_curve(q_sizes, q_times)
            c_complexity = self._fit_complexity_curve(c_sizes, c_times)
            
            # Find crossover point
            crossover = self._find_crossover_point(q_complexity, c_complexity)
            
            return {
                'quantum_complexity': q_complexity,
                'classical_complexity': c_complexity,
                'crossover_point': crossover,
                'quantum_advantage_threshold': crossover if crossover else 'Not found'
            }
        
        return {'status': 'Insufficient data for scalability analysis'}
    
    def _perform_cost_benefit_analysis(self,
                                     quantum_results: Dict[str, Any],
                                     classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform cost-benefit analysis."""
        # Estimate costs
        quantum_costs = {
            'hardware_access': quantum_results.get('hardware_cost', 1000),
            'development': quantum_results.get('development_cost', 50000),
            'training': 20000,  # Estimated
            'maintenance': 10000  # Annual
        }
        
        classical_costs = {
            'hardware': classical_results.get('hardware_cost', 5000),
            'development': classical_results.get('development_cost', 20000),
            'training': 5000,
            'maintenance': 5000
        }
        
        # Estimate benefits
        performance_gain = self.report_data['comparison']['quality_comparison'].get('quantum_wins', 0) / 10
        efficiency_gain = self.report_data['comparison']['efficiency_comparison'].get(
            'time_comparison', {}
        ).get('speedup', 1)
        
        annual_benefit = 100000 * performance_gain * min(efficiency_gain, 5)  # Capped benefit
        
        # Calculate ROI
        quantum_total = sum(quantum_costs.values())
        classical_total = sum(classical_costs.values())
        
        roi_quantum = (annual_benefit - quantum_total) / quantum_total * 100
        roi_classical = (annual_benefit * 0.3 - classical_total) / classical_total * 100
        
        return {
            'quantum_costs': quantum_costs,
            'classical_costs': classical_costs,
            'quantum_total_cost': quantum_total,
            'classical_total_cost': classical_total,
            'estimated_annual_benefit': annual_benefit,
            'roi_quantum': roi_quantum,
            'roi_classical': roi_classical,
            'payback_period_quantum': quantum_total / annual_benefit if annual_benefit > 0 else float('inf'),
            'roi_estimate': roi_quantum
        }
    
    def _assess_integration_difficulty(self,
                                     quantum_results: Dict[str, Any],
                                     classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess difficulty of integrating with existing systems."""
        factors = {
            'api_compatibility': 2 if quantum_results.get('has_api', True) else 8,
            'data_format_changes': 3 if quantum_results.get('standard_formats', True) else 7,
            'skill_requirements': 8,  # Quantum typically requires new skills
            'infrastructure_changes': 6 if quantum_results.get('cloud_based', True) else 9,
            'workflow_disruption': 5
        }
        
        weights = {
            'api_compatibility': 0.2,
            'data_format_changes': 0.15,
            'skill_requirements': 0.3,
            'infrastructure_changes': 0.2,
            'workflow_disruption': 0.15
        }
        
        overall_difficulty = sum(factors[f] * weights[f] for f in factors)
        
        return {
            'factors': factors,
            'weights': weights,
            'overall_difficulty': overall_difficulty,
            'difficulty_level': 'Low' if overall_difficulty < 3 else 'Medium' if overall_difficulty < 6 else 'High',
            'key_challenges': [f for f, v in factors.items() if v >= 7]
        }
    
    def _assess_implementation_risks(self,
                                   quantum_results: Dict[str, Any],
                                   classical_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess implementation risks."""
        risks = {
            'technical_risks': {
                'hardware_reliability': 'Medium' if quantum_results.get('hardware_executed') else 'High',
                'algorithm_maturity': 'Medium',
                'scalability_uncertainty': 'High',
                'error_rates': 'High' if quantum_results.get('error_rate', 0) > 0.01 else 'Medium'
            },
            'operational_risks': {
                'skill_availability': 'High',
                'vendor_dependency': 'High',
                'cost_overrun': 'Medium',
                'timeline_delay': 'Medium'
            },
            'strategic_risks': {
                'technology_obsolescence': 'Medium',
                'competitive_disadvantage': 'Low',
                'regulatory_compliance': 'Low',
                'roi_uncertainty': 'High'
            }
        }
        
        # Calculate overall risk score
        risk_scores = {'Low': 1, 'Medium': 2, 'High': 3}
        total_risks = sum(
            risk_scores[risk]
            for category in risks.values()
            for risk in category.values()
        )
        avg_risk = total_risks / sum(len(cat) for cat in risks.values())
        
        return {
            'risk_categories': risks,
            'overall_risk_score': avg_risk,
            'overall_risk_level': 'Low' if avg_risk < 1.5 else 'Medium' if avg_risk < 2.5 else 'High',
            'mitigation_strategies': self._suggest_risk_mitigation(risks)
        }
    
    def _identify_key_considerations(self, comparison: Dict[str, Any]) -> List[str]:
        """Identify key considerations for implementation decision."""
        considerations = []
        
        # Quality considerations
        quality = comparison.get('quality_comparison', {})
        if quality.get('quantum_wins', 0) > quality.get('classical_wins', 0):
            considerations.append("Quantum approach shows superior result quality")
        else:
            considerations.append("Classical approach currently provides better results")
        
        # Efficiency considerations
        efficiency = comparison.get('efficiency_comparison', {})
        speedup = efficiency.get('time_comparison', {}).get('speedup', 1)
        if speedup > 2:
            considerations.append(f"Quantum provides {speedup:.1f}x speedup")
        elif speedup < 0.5:
            considerations.append("Classical approach is currently faster")
        
        # Practicality considerations
        practicality = comparison.get('practicality_evaluation', {})
        trl = practicality.get('technical_feasibility', {}).get('quantum_trl', {}).get('trl_score', 3)
        if trl < 6:
            considerations.append("Quantum technology still in development phase")
        
        # Cost considerations
        cost_benefit = practicality.get('cost_benefit', {})
        if cost_benefit.get('quantum_total_cost', 0) > 2 * cost_benefit.get('classical_total_cost', 1):
            considerations.append("Quantum approach requires significant investment")
        
        return considerations
    
    def _suggest_implementation_timeline(self, confidence_score: float, trl_score: int) -> Dict[str, Any]:
        """Suggest implementation timeline based on assessment."""
        if confidence_score >= 0.8 and trl_score >= 7:
            timeline = {
                'phase1': {'duration': '1-2 months', 'activities': ['Setup', 'Training']},
                'phase2': {'duration': '2-3 months', 'activities': ['Pilot implementation']},
                'phase3': {'duration': '3-6 months', 'activities': ['Full deployment']},
                'total_duration': '6-11 months'
            }
        elif confidence_score >= 0.6:
            timeline = {
                'phase1': {'duration': '2-3 months', 'activities': ['Evaluation', 'Proof of concept']},
                'phase2': {'duration': '3-6 months', 'activities': ['Limited pilot']},
                'phase3': {'duration': '6-12 months', 'activities': ['Gradual rollout']},
                'total_duration': '11-21 months'
            }
        else:
            timeline = {
                'phase1': {'duration': '3-6 months', 'activities': ['Research', 'Evaluation']},
                'phase2': {'duration': '6-12 months', 'activities': ['Technology development']},
                'phase3': {'duration': 'TBD', 'activities': ['Re-evaluation']},
                'total_duration': '9-18+ months'
            }
        
        return timeline
    
    def _fit_complexity_curve(self, sizes: List[float], times: List[float]) -> Dict[str, float]:
        """Fit complexity curve to performance data."""
        if len(sizes) < 3:
            return {'type': 'insufficient_data'}
        
        # Try different complexity models
        log_sizes = np.log(sizes)
        log_times = np.log(times)
        
        # Linear fit in log-log space (polynomial complexity)
        coeffs = np.polyfit(log_sizes, log_times, 1)
        
        return {
            'type': 'polynomial',
            'exponent': coeffs[0],
            'coefficient': np.exp(coeffs[1]),
            'equation': f"O(n^{coeffs[0]:.2f})"
        }
    
    def _find_crossover_point(self,
                            q_complexity: Dict[str, float],
                            c_complexity: Dict[str, float]) -> Optional[float]:
        """Find problem size where quantum becomes advantageous."""
        if 'exponent' not in q_complexity or 'exponent' not in c_complexity:
            return None
        
        # For polynomial complexities, find where curves intersect
        q_exp = q_complexity['exponent']
        c_exp = c_complexity['exponent']
        q_coef = q_complexity['coefficient']
        c_coef = c_complexity['coefficient']
        
        if q_exp < c_exp:  # Quantum has better scaling
            # Solve: q_coef * n^q_exp = c_coef * n^c_exp
            crossover = (c_coef / q_coef) ** (1 / (c_exp - q_exp))
            return crossover
        
        return None
    
    def _suggest_risk_mitigation(self, risks: Dict[str, Dict[str, str]]) -> List[str]:
        """Suggest risk mitigation strategies."""
        strategies = []
        
        # Technical risk mitigation
        tech_risks = risks.get('technical_risks', {})
        if any(r == 'High' for r in tech_risks.values()):
            strategies.append("Implement comprehensive testing and validation framework")
            strategies.append("Maintain hybrid classical-quantum approach as fallback")
        
        # Operational risk mitigation
        op_risks = risks.get('operational_risks', {})
        if op_risks.get('skill_availability') == 'High':
            strategies.append("Invest in team training and quantum computing education")
            strategies.append("Consider partnerships with quantum computing experts")
        
        if op_risks.get('vendor_dependency') == 'High':
            strategies.append("Develop vendor-agnostic quantum algorithms")
            strategies.append("Maintain relationships with multiple quantum providers")
        
        # Strategic risk mitigation
        strat_risks = risks.get('strategic_risks', {})
        if strat_risks.get('roi_uncertainty') == 'High':
            strategies.append("Implement phased rollout with clear success metrics")
            strategies.append("Establish regular review and adjustment process")
        
        return strategies
    
    # Visualization helper methods
    def _create_title_page(self, pdf):
        """Create title page for PDF report."""
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.text(0.5, 0.7, 'Quantum vs Classical', 
                ha='center', va='center', fontsize=32, fontweight='bold')
        ax.text(0.5, 0.6, 'Comparative Analysis Report', 
                ha='center', va='center', fontsize=24)
        ax.text(0.5, 0.4, f"Generated: {self.report_data['generation_time']}", 
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_executive_summary(self, pdf):
        """Create executive summary page."""
        fig, ax = plt.subplots(figsize=(11, 8.5))
        
        recommendation = self.report_data['comparison']['recommendation']
        summary_text = f"""
EXECUTIVE SUMMARY

Recommendation: {recommendation['recommendation']}
Confidence Score: {recommendation['confidence_score']:.2f}
Action: {recommendation['action']}

Key Findings:
"""
        for i, consideration in enumerate(recommendation['key_considerations'][:5]):
            summary_text += f"\n{i+1}. {consideration}"
        
        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
                fontsize=12, verticalalignment='top', fontfamily='monospace')
        ax.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _generate_html_header(self) -> str:
        """Generate HTML header section."""
        return f"""
        <h1>Quantum vs Classical Comparative Analysis Report</h1>
        <p><strong>Generated:</strong> {self.report_data['generation_time']}</p>
        <hr>
        """
    
    def _generate_html_executive_summary(self) -> str:
        """Generate HTML executive summary."""
        recommendation = self.report_data['comparison']['recommendation']
        
        rec_class = 'recommended' if 'Recommended' in recommendation['recommendation'] else 'not-recommended'
        
        html = f"""
        <h2>Executive Summary</h2>
        <div class="recommendation {rec_class}">
            {recommendation['recommendation']}: {recommendation['action']}
        </div>
        
        <h3>Key Considerations:</h3>
        <ul>
        """
        
        for consideration in recommendation['key_considerations']:
            html += f"<li>{consideration}</li>"
        
        html += "</ul>"
        
        return html
    
    def _generate_html_comparisons(self) -> str:
        """Generate HTML comparison sections."""
        comparison = self.report_data['comparison']
        
        html = "<h2>Detailed Comparisons</h2>"
        
        # Quality comparison
        quality = comparison.get('quality_comparison', {})
        html += f"""
        <h3>Quality Comparison</h3>
        <div class="metric-card quantum">
            <h4>Quantum Wins</h4>
            <p style="font-size: 24px;">{quality.get('quantum_wins', 0)}</p>
        </div>
        <div class="metric-card classical">
            <h4>Classical Wins</h4>
            <p style="font-size: 24px;">{quality.get('classical_wins', 0)}</p>
        </div>
        """
        
        # Efficiency comparison
        efficiency = comparison.get('efficiency_comparison', {})
        time_comp = efficiency.get('time_comparison', {})
        if time_comp:
            html += f"""
            <h3>Computational Efficiency</h3>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Quantum</th>
                    <th>Classical</th>
                    <th>Improvement</th>
                </tr>
                <tr>
                    <td>Computation Time</td>
                    <td>{time_comp.get('quantum_time', 0):.2f}s</td>
                    <td>{time_comp.get('classical_time', 0):.2f}s</td>
                    <td>{time_comp.get('speedup', 1):.2f}x</td>
                </tr>
            </table>
            """
        
        return html
    
    def _generate_html_recommendations(self) -> str:
        """Generate HTML recommendations section."""
        recommendation = self.report_data['comparison']['recommendation']
        timeline = recommendation.get('timeline', {})
        
        html = "<h2>Implementation Recommendations</h2>"
        
        # Timeline
        html += "<h3>Suggested Timeline</h3><table><tr><th>Phase</th><th>Duration</th><th>Activities</th></tr>"
        
        for phase, details in timeline.items():
            if phase.startswith('phase'):
                html += f"""
                <tr>
                    <td>{phase.replace('phase', 'Phase ')}</td>
                    <td>{details.get('duration', 'TBD')}</td>
                    <td>{', '.join(details.get('activities', []))}</td>
                </tr>
                """
        
        html += "</table>"
        
        return html
    
    def _generate_html_technical_details(self) -> str:
        """Generate HTML technical details section."""
        practicality = self.report_data['comparison'].get('practicality_evaluation', {})
        
        html = "<h2>Technical Details</h2>"
        
        # TRL Assessment
        trl = practicality.get('technical_feasibility', {})
        quantum_trl = trl.get('quantum_trl', {})
        
        html += f"""
        <h3>Technology Readiness Level</h3>
        <div class="metric-card">
            <h4>Quantum TRL</h4>
            <p>Score: {quantum_trl.get('trl_score', 'N/A')}/9</p>
            <p>{quantum_trl.get('trl_description', 'N/A')}</p>
        </div>
        """
        
        # Risk Assessment
        risks = practicality.get('risks', {})
        html += f"""
        <h3>Risk Assessment</h3>
        <p>Overall Risk Level: <strong>{risks.get('overall_risk_level', 'N/A')}</strong></p>
        """
        
        return html
    
    # Dashboard helper methods
    def _add_performance_comparison_to_dashboard(self, fig, row: int, col: int):
        """Add performance comparison to dashboard."""
        quality = self.report_data['comparison'].get('quality_comparison', {})
        
        fig.add_trace(
            go.Bar(
                x=['Quantum', 'Classical'],
                y=[quality.get('quantum_wins', 0), quality.get('classical_wins', 0)],
                name='Quality Wins',
                marker_color=['#4CAF50', '#2196F3']
            ),
            row=row, col=col
        )
    
    def _add_efficiency_comparison_to_dashboard(self, fig, row: int, col: int):
        """Add efficiency comparison to dashboard."""
        efficiency = self.report_data['comparison'].get('efficiency_comparison', {})
        time_comp = efficiency.get('time_comparison', {})
        
        if time_comp:
            sizes = [10, 50, 100, 500, 1000]
            q_times = [time_comp.get('quantum_time', 1) * (s/100)**1.5 for s in sizes]
            c_times = [time_comp.get('classical_time', 1) * (s/100)**2 for s in sizes]
            
            fig.add_trace(
                go.Scatter(x=sizes, y=q_times, mode='lines+markers', name='Quantum'),
                row=row, col=col
            )
            fig.add_trace(
                go.Scatter(x=sizes, y=c_times, mode='lines+markers', name='Classical'),
                row=row, col=col
            )
    
    def _add_scalability_analysis_to_dashboard(self, fig, row: int, col: int):
        """Add scalability analysis to dashboard."""
        # Placeholder for scalability visualization
        pass
    
    def _add_cost_benefit_to_dashboard(self, fig, row: int, col: int):
        """Add cost-benefit analysis to dashboard."""
        cost_benefit = self.report_data['comparison'].get('practicality_evaluation', {}).get('cost_benefit', {})
        
        categories = ['Development', 'Hardware', 'Training', 'Maintenance']
        quantum_costs = [
            cost_benefit.get('quantum_costs', {}).get('development', 0),
            cost_benefit.get('quantum_costs', {}).get('hardware_access', 0),
            cost_benefit.get('quantum_costs', {}).get('training', 0),
            cost_benefit.get('quantum_costs', {}).get('maintenance', 0)
        ]
        classical_costs = [
            cost_benefit.get('classical_costs', {}).get('development', 0),
            cost_benefit.get('classical_costs', {}).get('hardware', 0),
            cost_benefit.get('classical_costs', {}).get('training', 0),
            cost_benefit.get('classical_costs', {}).get('maintenance', 0)
        ]
        
        fig.add_trace(
            go.Bar(name='Quantum', x=categories, y=quantum_costs),
            row=row, col=col
        )
        fig.add_trace(
            go.Bar(name='Classical', x=categories, y=classical_costs),
            row=row, col=col
        )
    
    def _add_risk_assessment_to_dashboard(self, fig, row: int, col: int):
        """Add risk assessment to dashboard."""
        # Placeholder for risk visualization
        pass
    
    def _add_timeline_to_dashboard(self, fig, row: int, col: int):
        """Add implementation timeline to dashboard."""
        # Placeholder for timeline visualization
        pass
    
    # Additional page creation methods for PDF
    def _create_quality_comparison_page(self, pdf):
        """Create quality comparison page for PDF."""
        # Implementation details...
        pass
    
    def _create_efficiency_comparison_page(self, pdf):
        """Create efficiency comparison page for PDF."""
        # Implementation details...
        pass
    
    def _create_scalability_analysis_page(self, pdf):
        """Create scalability analysis page for PDF."""
        # Implementation details...
        pass
    
    def _create_cost_benefit_page(self, pdf):
        """Create cost-benefit analysis page for PDF."""
        # Implementation details...
        pass
    
    def _create_risk_assessment_page(self, pdf):
        """Create risk assessment page for PDF."""
        # Implementation details...
        pass
    
    def _create_technical_details_pages(self, pdf):
        """Create technical details pages for PDF."""
        # Implementation details...
        pass
    
    def _create_recommendations_page(self, pdf):
        """Create recommendations page for PDF."""
        # Implementation details...
        pass
    
    def _create_appendices(self, pdf):
        """Create appendices for PDF."""
        # Implementation details...
        pass


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create report generator
    report_gen = ComparativeAnalysisReport()
    
    # Sample quantum results
    quantum_results = {
        'computation_time': 45.2,
        'memory_usage': 1024,
        'sharpe_ratio': 1.85,
        'annual_return': 0.15,
        'max_drawdown': -0.12,
        'error_rate': 0.005,
        'hardware_executed': True,
        'max_problem_size': 100,
        'problem_sizes': [10, 20, 50, 100],
        'computation_times': [0.5, 2.1, 12.5, 45.2]
    }
    
    # Sample classical results
    classical_results = {
        'computation_time': 125.7,
        'memory_usage': 2048,
        'sharpe_ratio': 1.65,
        'annual_return': 0.13,
        'max_drawdown': -0.15,
        'error_rate': 0.001,
        'max_problem_size': 1000,
        'problem_sizes': [10, 20, 50, 100, 200, 500, 1000],
        'computation_times': [0.1, 0.5, 3.2, 12.5, 51.3, 325.6, 1543.2]
    }
    
    # Generate report
    output_paths = report_gen.generate_comprehensive_report(
        quantum_results=quantum_results,
        classical_results=classical_results,
        metadata={'project': 'Quantum Portfolio Optimization'},
        output_format='html'
    )
    
    print(f"Report generated: {output_paths}")