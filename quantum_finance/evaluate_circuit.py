# quantum_finance/evaluate_circuit.py

"""
Quantum Circuit Design Evaluation Script

This script evaluates the current quantum circuit design for financial data generation.
It provides comprehensive analysis of circuit performance, expressibility, and suitability
for financial applications.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantum_finance.qgan.generator import QuantumGenerator
from quantum_finance.qgan.circuit_evaluator import CircuitEvaluator

def main():
    generator = QuantumGenerator(
        num_qubits=4,
        circuit_depth=3,
        backend="local",
        shots=512,
        output_dim=21
    )
    
    circuit_info = generator.get_circuit_info()
    for key, value in circuit_info.items():
        print(f"  {key}: {value}")
    
    try:
        circuit_diagram = generator.draw_circuit()
        print(circuit_diagram)
    except Exception as e:
        print(f"  Could not draw circuit: {e}")
    
    evaluator = CircuitEvaluator(generator)
    
    evaluation_results = evaluator.evaluate_circuit_design()
    
    report = evaluator.generate_evaluation_report()
    print(report)
    
    try:
        evaluator.plot_evaluation_results(save_path="circuit_evaluation_results.png")
        print("Evaluation plots saved to 'circuit_evaluation_results.png'")
    except Exception as e:
        print(f"Could not generate plots: {e}")
    
    _detailed_analysis(evaluation_results)
    
    print("\nEvaluation Complete!")

def _detailed_analysis(evaluation_results):
    """Perform detailed analysis of evaluation results."""
    
    basic = evaluation_results['basic']
    print(f"\nBasic Circuit Properties:")
    print(f"  • Parameter Efficiency: {basic['parameter_efficiency']:.3f}")
    print(f"    - Higher is better (more efficient parameter usage)")
    print(f"  • Complexity Score: {basic['complexity_score']:.3f}")
    print(f"    - Moderate complexity is optimal for financial data")
    print(f"  • Connectivity Diversity: {basic['connectivity_diversity']:.3f}")
    print(f"    - Multiple patterns improve expressibility")
    
    expr = evaluation_results['expressibility']
    print(f"\nExpressibility Analysis:")
    print(f"  • Expressibility Score: {expr['expressibility_score']:.3f}")
    print(f"    - Measures ability to represent complex functions")
    print(f"  • Entanglement Capability: {expr['entanglement_capability']:.3f}")
    print(f"    - Higher values indicate better quantum correlations")
    print(f"  • Function Space Coverage: {expr['function_space_coverage']:.3f}")
    print(f"    - Coverage of possible quantum states")
    
    financial = evaluation_results['financial']
    print(f"\nFinancial Data Generation Quality:")
    
    stats_props = financial['statistical_properties']
    print(f"Statistical Properties:")
    print(f"    • Mean: {stats_props['mean']:.4f} (should be close to 0)")
    print(f"    • Std: {stats_props['std']:.4f} (volatility measure)")
    print(f"    • Skewness: {stats_props['skewness']:.4f} (asymmetry)")
    print(f"    • Kurtosis: {stats_props['kurtosis']:.4f} (fat tails if > 3)")
    
    temp_props = financial['temporal_properties']
    print(f"Temporal Properties:")
    print(f"    • Autocorrelation: {temp_props['autocorrelation']:.4f}")
    print(f"      - Low values indicate efficient markets")
    print(f"    • Trend Strength: {temp_props['trend_strength']:.4f}")
    print(f"      - Moderate values are realistic")
    print(f"    • Volatility Clustering: {temp_props['volatility_clustering']:.4f}")
    print(f"      - High values indicate realistic market behavior")
    
    corr_props = financial['correlation_structure']
    print(f"Correlation Structure:")
    print(f"    • Correlation Strength: {corr_props['correlation_strength']:.4f}")
    print(f"      - Moderate correlations are realistic")
    print(f"    • Correlation Diversity: {corr_props['correlation_diversity']:.4f}")
    print(f"      - Higher diversity indicates better asset differentiation")
    
    risk_props = financial['risk_properties']
    print(f"Risk Properties:")
    print(f"    • VaR (95%): {risk_props['var_95']:.4f}")
    print(f"      - Value at Risk at 95% confidence")
    print(f"    • CVaR (95%): {risk_props['cvar_95']:.4f}")
    print(f"      - Conditional Value at Risk")
    print(f"    • Tail Risk: {risk_props['tail_risk']:.4f}")
    print(f"      - Extreme event risk")
    
    market_props = financial['market_efficiency']
    print(f"Market Efficiency:")
    print(f"    • Random Walk Score: {market_props['random_walk_score']:.4f}")
    print(f"      - Higher values indicate more efficient markets")
    print(f"    • Predictability: {market_props['predictability']:.4f}")
    print(f"      - Lower values indicate more efficient markets")
    
    efficiency = evaluation_results['efficiency']
    print(f"\nComputational Efficiency:")
    print(f"  • Execution Time Score: {efficiency['execution_time']:.3f}")
    print(f"    - Higher is better (faster execution)")
    print(f"  • Memory Usage Score: {efficiency['memory_usage']:.3f}")
    print(f"    - Higher is better (less memory usage)")
    print(f"  • Scalability Score: {efficiency['scalability_score']:.3f}")
    print(f"    - Ability to scale to larger problems")
    
    robustness = evaluation_results['robustness']
    print(f"\nNoise Robustness:")
    print(f"  • Noise Tolerance: {robustness['noise_tolerance']:.3f}")
    print(f"    - Higher values indicate better noise resistance")
    print(f"  • Error Mitigation Effectiveness: {robustness['error_mitigation_effectiveness']:.3f}")
    print(f"    - Effectiveness of error mitigation techniques")
    
    overall_score = evaluation_results['overall_score']
    print(f"\nOverall Assessment:")
    print(f"  • Overall Score: {overall_score:.3f}")
    
    if overall_score >= 0.8:
        print(f"    - EXCELLENT: Circuit design is highly suitable for financial applications")
    elif overall_score >= 0.6:
        print(f"    - GOOD: Circuit design shows good performance with room for improvement")
    elif overall_score >= 0.4:
        print(f"    - FAIR: Circuit design needs optimization for better performance")
    else:
        print(f"    - NEEDS IMPROVEMENT: Significant redesign recommended")

def compare_designs():    
    designs = [
        {"name": "Current Design", "qubits": 4, "depth": 3},
        {"name": "Shallow Design", "qubits": 4, "depth": 1},
        {"name": "Deep Design", "qubits": 4, "depth": 5},
        {"name": "Large Design", "qubits": 6, "depth": 3},
    ]
    
    results = {}
    
    for design in designs:
        print(f"\nEvaluating {design['name']}...")
        generator = QuantumGenerator(
            num_qubits=design['qubits'],
            circuit_depth=design['depth'],
            backend="local",
            shots=256,  # Reduced for faster comparison
            output_dim=21
        )
        
        evaluator = CircuitEvaluator(generator)
        evaluation_results = evaluator.evaluate_circuit_design()
        results[design['name']] = evaluation_results['overall_score']
        
        print(f"  Overall Score: {evaluation_results['overall_score']:.3f}")
    
    print(f"\nDesign Comparison Summary:")
    print("-" * 40)
    for design_name, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {design_name}: {score:.3f}")
    
    best_design = max(results.items(), key=lambda x: x[1])
    print(f"\n🏆 Best Design: {best_design[0]} (Score: {best_design[1]:.3f})")

if __name__ == "__main__":
    try:
        main()
        
        compare_choice = input("\nWould you like to compare different designs? (y/n): ")
        if compare_choice.lower() in ['y', 'yes']:
            compare_designs()
            
    except Exception as e:
        print(f"\nEvaluation failed: {e}")
        import traceback
        traceback.print_exc() 