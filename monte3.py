
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import math
import sys
from tabulate import tabulate
from numba import njit, prange

# Numba-optimized truncated generators
@njit(parallel=True)
def generate_truncated_normal(mean, std_dev, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.normal(mean, std_dev)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_uniform(low, high, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.uniform(low, high)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_triangular(left, mode, right, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.triangular(left, mode, right)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_lognormal(mean, std_dev, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.lognormal(mean, std_dev)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_poisson(lam, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.poisson(lam)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_discrete(p_success, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = 1.0 if np.random.random() < p_success else 0.0
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

class RestartException(Exception):
    """Exception raised to restart the program."""
    pass

class TerminateException(Exception):
    """Exception raised to terminate the program."""
    pass

def check_commands(user_input):
    """Check if the user input is a control command."""
    if user_input.strip().lower() == 't':
        raise TerminateException()
    if user_input.strip().lower() == 's':
        raise RestartException()
    return user_input

def get_input(prompt, type_func=str, validator=None):
    """Get input with command checking and error handling."""
    while True:
        try:
            val = check_commands(input(prompt))
            if not val and type_func != str:
                raise ValueError()
            typed_val = type_func(val)
            if validator and not validator(typed_val):
                raise ValueError()
            return typed_val
        except (ValueError, TypeError):
            print("illegal move try again")
        except RestartException:
            raise
        except TerminateException:
            raise

def get_truncation_input():
    """Get truncation limits in 'number,number' format."""
    while True:
        try:
            trunc_input = check_commands(input("Enter truncation limits (lower,upper) or leave blank for none: ")).strip()
            if not trunc_input:
                return -np.inf, np.inf
            parts = trunc_input.split(",")
            if len(parts) != 2:
                print("illegal move try again")
                continue
            lower = float(parts[0].strip())
            upper = float(parts[1].strip())
            if lower >= upper:
                print("illegal move try again")
                continue
            return lower, upper
        except ValueError:
            print("illegal move try again")
        except RestartException:
            raise
        except TerminateException:
            raise

def get_variable_inputs():
    variables = []
    num_variables = get_input("Enter the number of variables: ", int, lambda x: x > 0)

    for i in range(num_variables):
        print(f"\n--- Variable {i+1} ---")
        name = get_input("Enter variable name: ")
        
        while True:
            print("Available distributions: normal, uniform, triangular, lognormal, poisson, discrete")
            dist_type = get_input("Enter distribution type: ").lower()
            if dist_type in ['normal', 'uniform', 'triangular', 'lognormal', 'poisson', 'discrete']:
                break
            print("illegal move try again")

        params = {}
        if dist_type == 'normal':
            params['mean'] = get_input("Enter mean: ", float)
            params['std_dev'] = get_input("Enter standard deviation: ", float, lambda x: x > 0)
        elif dist_type == 'uniform':
            params['min'] = get_input("Enter minimum: ", float)
            params['max'] = get_input("Enter maximum: ", float)
            if params['min'] >= params['max']:
                print("illegal move try again")
                # Simple way to re-ask for this variable's params is to restart the param gathering
                # For simplicity, we restart the whole variable if min/max are swapped
                continue
        elif dist_type == 'triangular':
            params['min'] = get_input("Enter minimum: ", float)
            params['mode'] = get_input("Enter mode: ", float)
            params['max'] = get_input("Enter maximum: ", float)
            if not (params['min'] <= params['mode'] <= params['max']) or params['min'] == params['max']:
                print("illegal move try again")
                continue
        elif dist_type == 'lognormal':
            params['mean'] = get_input("Enter mu: ", float)
            params['std_dev'] = get_input("Enter sigma: ", float, lambda x: x > 0)
        elif dist_type == 'poisson':
            params['lambda'] = get_input("Enter lambda: ", float, lambda x: x >= 0)
        elif dist_type == 'discrete':
            params['p_success'] = get_input("Enter p(success) (0-1): ", float, lambda x: 0 <= x <= 1)

        lower, upper = get_truncation_input()
        params['trunc_lower'] = lower
        params['trunc_upper'] = upper
        variables.append({'name': name, 'type': dist_type, 'params': params})
    return variables

def generate_samples(dist_type, params, size):
    l_bound = params['trunc_lower']
    u_bound = params['trunc_upper']

    if dist_type == 'normal':
        return generate_truncated_normal(params['mean'], params['std_dev'], l_bound, u_bound, size)
    elif dist_type == 'uniform':
        return generate_truncated_uniform(params['min'], params['max'], l_bound, u_bound, size)
    elif dist_type == 'triangular':
        return generate_truncated_triangular(params['min'], params['mode'], params['max'], l_bound, u_bound, size)
    elif dist_type == 'lognormal':
        return generate_truncated_lognormal(params['mean'], params['std_dev'], l_bound, u_bound, size)
    elif dist_type == 'poisson':
        return generate_truncated_poisson(params['lambda'], l_bound, u_bound, size)
    elif dist_type == 'discrete':
        return generate_truncated_discrete(params['p_success'], l_bound, u_bound, size)
    return np.array([])

def run_simulation(variables, formula, num_iterations):
    variable_data = {}
    for var in variables:
        variable_data[var['name']] = generate_samples(var['type'], var['params'], num_iterations)
    
    try:
        eval_env = {"np": np, "math": math}
        eval_env.update(variable_data)
        safe_formula = formula.replace("math.", "np.")
        results = eval(safe_formula, {"__builtins__": None}, eval_env)
        
        if not isinstance(results, np.ndarray):
            results = np.full(num_iterations, float(results))
        return results
    except Exception:
        print("illegal move try again")
        return None

def calculate_statistics(results):
    mean = np.mean(results)
    std_dev = np.std(results)
    try:
        mode_val = stats.mode(results, keepdims=True).mode[0]
    except:
        mode_val = "N/A"
        
    stats_data = [
        ["Mean", f"{mean:.4f}"],
        ["Median", f"{np.median(results):.4f}"],
        ["Mode", f"{mode_val}"],
        ["Standard Deviation", f"{std_dev:.4f}"],
        ["Variance", f"{np.var(results):.4f}"],
        ["Coefficient of Variance", f"{(std_dev / mean if mean != 0 else 0):.4f}"]
    ]
    return stats_data

def visualize_results(results):
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.hist(results, bins=50, density=True, alpha=0.6, color='skyblue', label='Histogram')
    try:
        kde = stats.gaussian_kde(results)
        x = np.linspace(min(results), max(results), 1000)
        plt.plot(x, kde(x), color='red', lw=2, label='PDF (KDE)')
    except:
        pass
    plt.title("Probability Distribution Function (PDF)")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    sorted_results = np.sort(results)
    y = np.arange(1, len(sorted_results) + 1) / len(sorted_results)
    plt.plot(sorted_results, y, color='green', lw=2)
    plt.title("Cumulative Distribution Function (CDF)")
    plt.xlabel("Value")
    plt.ylabel("Cumulative Probability")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("simulation_analysis_final.png")
    plt.close()
    print("\nGraphical representation saved to: simulation_analysis_final.png")

def main():
    while True:
        try:
            print("\n" + "="*40)
            print("--- Final Monte Carlo Simulator ---")
            print("Commands: 'T' to terminate, 'S' to restart")
            print("="*40)

            variables = get_variable_inputs()
            
            while True:
                formula = get_input("\nEnter the mathematical formula (e.g., 'A * B + 10'): ")
                num_iterations = get_input("Enter number of iterations: ", int, lambda x: x > 0)
                
                print(f"\nProcessing {num_iterations} iterations...")
                results = run_simulation(variables, formula, num_iterations)
                
                if results is not None:
                    stats_table = calculate_statistics(results)
                    print("\n--- Statistical Data ---")
                    print(tabulate(stats_table, headers=["Statistic", "Value"], tablefmt="grid"))
                    visualize_results(results)
                    break # Success, break formula loop
            
            # After success, ask if user wants to continue or exit
            choice = get_input("\nRun another simulation? (Any key to continue, 'T' to exit, 'S' to restart): ").lower()
            if choice == 't':
                raise TerminateException()
            elif choice == 's':
                raise RestartException()
                
        except RestartException:
            print("\nRestarting program...")
            continue
        except TerminateException:
            print("\nTerminating program. Goodbye!")
            sys.exit(0)
        except EOFError:
            break

if __name__ == "__main__":
    main()
